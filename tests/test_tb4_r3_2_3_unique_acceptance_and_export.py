"""TB4-R3-2.3 verification suite: unique acceptance authority, in-flight write gate,
read-only review snapshots, revocation, verifier crash reassignment, and byte-for-byte
same-version export across both Git and PF arms.

Covers NOTE-531 §3.2–§3.4, §3.6, §5 (T-10..T-16, T-20, T-21), and §6.2 (DEF-1, DEF-2, DEF-7):
- T-10: 20-round concurrent `board ready` barrier race -> strictly unique verifier & review view.
- T-11: In-flight trunk writes defer `VERIFYING` until drained and reject `finalize` immediately
        without cancelling valid writes (real `GitRpcServer` & real `PFRuntime._LockedDispatcher`).
- T-12: All 3 live revocations (peer publish, `board wake` rework, verifier self-publish fix)
        without waking already-READY peers on self-publish.
- T-13: Atomic freeze vs late publish race (both orderings, Git & PF), proving zero valid write
        cancellation, DEF-1 (PF `[shared]` disabled in free-collab + warning on explicit config),
        DEF-2 (Git exact commit SHA export assertion), and byte-for-byte export parity.
- T-14: Multi-step-SWE Step 1 -> Step 2 `open_next_step` revokes prior epochs, unfreezes trunk,
        locks Step 1 snapshot, and preserves worker `session.sqlite3` & workspace history.
- T-15 & T-16: Crash during `VERIFYING` collects accurate unpublished drafts (PF `Store.drafts()`
        dict paths + Git uncommitted/unpushed paths), isolates failed verifier, reassigns successor
        with ready review view; all-isolated stops safely with `finalized == 0`.
- T-20: Same verifier on same trunk across 2 epochs: missing `--epoch`, stale `--epoch`, cross-step
        epoch rejected without revoking active epoch; duplicate & concurrent finalize idempotent
        with strictly 1 `freeze_trunk` call.
- T-21: Local V5 + private draft vs trunk V6: pre-ready finalize rejected, review snapshot & export
        both match V6 byte-for-byte while private draft stays untouched, missing/corrupted review
        snapshot rejected and rebuilt, export manifest mismatch refuses grading, post-FINALIZED
        crash `--resume` freezes trunk and idempotently completes/reuses export & verification.
- Real Docker container check: `/e2e_workspace/review` mounted read-only in container, PF `[shared]`
  absent in free-collab mode.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import stat
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import pf_runner.orchestrator as orch_mod
from pf_core.cli import PFCliDispatcher
from pf_core.contracts import PF_SHARED_DIR, RpcRequestFrame
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_core.view import View
from pf_plugins.harbor.adapter import HarborAdapter
from pf_plugins.harbor.results import VerificationResult
from pf_plugins.harbor.spec import HarborTaskSpec
from pf_runner.board import FreeCollabBoardService, dispatch_board_cli
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    CONTAINER_REVIEW_DIR,
    PF_STATE_DIRNAME,
    SESSION_DB_FILENAME,
    VERIFIER_DIRNAME,
    WORKERS_DIRNAME,
    Arm,
    BoardGlobalPhase,
    MemberLogicalState,
    PauseReason,
    RunMode,
    RunStatus,
)
from pf_runner.git_runtime import (
    GIT_SHIM_MARKER,
    GitRpcServer,
    GitRuntime,
    _rev_parse_bare_ref,
    _run_host_git,
    _worker_git_env,
)
from pf_runner.host_provider import Provider
from pf_runner.ledger import compute_workspace_manifest_digest
from pf_runner.orchestrator import MultiWorkerOrchestrator, RunConfig
from pf_runner.pf_runtime import PFRuntime, _LockedDispatcher, materialize_pf_trunk
from pf_runner.trunk_gate import InFlightWriteTracker, diff_workspace_manifests
from tests.review_helpers import deliver_review

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[1]
BOARD_BIN = REPO_ROOT / "native" / "build" / "board"
PYTHONLESS_IMAGE = "swe-milestone-preflight/busybox:1.37.0"


def _has_docker_image(image: str) -> bool:
    if shutil.which("docker") is None:
        return False
    proc = subprocess.run(
        ["docker", "image", "inspect", image],
        capture_output=True,
        check=False,
    )
    return proc.returncode == 0


def _make_dummy_spec(tmp_path: Path, slug: str = "tb4-r3-23-fixture") -> Any:
    task_dir = tmp_path / "task-spec"
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "task.toml").write_text('version = "1.0"\n', encoding="utf-8")
    instr = task_dir / "instruction.md"
    instr.write_text("Deliver the shared solution and verify the exact trunk snapshot.\n", encoding="utf-8")
    return SimpleNamespace(
        task_dir=task_dir,
        slug=slug,
        instruction_path=instr,
        instruction_text=instr.read_text(encoding="utf-8"),
        workdir="/app",
        artifacts=(),
    )


def _dummy_provider() -> Provider:
    return Provider(
        provider="mock",
        model="gpt-6.2-sol",
        endpoint="http://127.0.0.1:9/v1/chat/completions",
        api_key_env="MOCK_KEY",
        protocol="chat_completions",
        token_fuse=50_000_000,
        allow_insecure_local=True,
    )


def _tool_call_msg(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(arguments),
                },
            }
        ],
    }


def _text_msg(text: str) -> dict[str, Any]:
    return {"role": "assistant", "content": text, "tool_calls": []}


def _usage(inp: int = 100, out: int = 40) -> dict[str, Any]:
    return {"input_tokens": inp, "output_tokens": out, "total_tokens": inp + out}


def _create_seed_tree(seed_dir: Path) -> None:
    """Create a rich seed tree with regular files, executable scripts, nested dirs, and symlinks."""
    seed_dir.mkdir(parents=True, exist_ok=True)
    (seed_dir / "src").mkdir(parents=True, exist_ok=True)
    (seed_dir / "src" / "app.py").write_text("VERSION = 'V1'\n", encoding="utf-8")
    script = seed_dir / "run.sh"
    script.write_text("#!/bin/sh\necho V1\n", encoding="utf-8")
    os.chmod(script, 0o755)
    link = seed_dir / "latest.py"
    if link.exists() or link.is_symlink():
        link.unlink()
    os.symlink("src/app.py", link)


def _init_host_git_fixture(run_dir: Path, workers: Sequence[str] = ("w1", "w2", "w3")) -> tuple[Path, Path, dict[str, Path], str]:
    """Initialize real host `bare.git`, `worktrees.git`, and worker worktrees without Docker."""
    git_state = run_dir / "git-state"
    bare_dir = git_state / "bare.git"
    wt_repo = git_state / "worktrees.git"
    wt_root = git_state / "worktrees"
    seed_dir = git_state / "seed"
    _create_seed_tree(seed_dir)

    git_state.mkdir(parents=True, exist_ok=True)
    wt_root.mkdir(parents=True, exist_ok=True)
    _run_host_git(["init", "--quiet", "--bare", "--initial-branch=main", str(bare_dir)], cwd=git_state)

    seed_tmp = git_state / "seed-tmp"
    seed_tmp.mkdir(parents=True, exist_ok=True)
    _run_host_git(["init", "--quiet", "--initial-branch=main"], cwd=seed_tmp)
    for item in seed_dir.iterdir():
        dst = seed_tmp / item.name
        if item.is_symlink():
            os.symlink(os.readlink(item), dst)
        elif item.is_dir():
            shutil.copytree(item, dst, symlinks=True)
        else:
            shutil.copy2(item, dst)
    _run_host_git(["add", "-A"], cwd=seed_tmp, env=_worker_git_env("seed"))
    _run_host_git(["commit", "--quiet", "-m", "seed V1"], cwd=seed_tmp, env=_worker_git_env("seed"))
    _run_host_git(["remote", "add", "origin", str(bare_dir)], cwd=seed_tmp)
    _run_host_git(["push", "--quiet", "-u", "origin", "main"], cwd=seed_tmp, env=_worker_git_env("seed"))
    shutil.rmtree(seed_tmp)

    _run_host_git(["clone", "--quiet", "--bare", str(bare_dir), str(wt_repo)], cwd=git_state)
    _run_host_git(["config", "remote.origin.fetch", "+refs/heads/*:refs/remotes/origin/*"], cwd=wt_repo)
    _run_host_git(["fetch", "--quiet", "origin"], cwd=wt_repo)
    _run_host_git(["branch", "-f", "_worktree_base", "origin/main"], cwd=wt_repo)
    _run_host_git(["symbolic-ref", "HEAD", "refs/heads/_worktree_base"], cwd=wt_repo)
    _run_host_git(["branch", "-D", "main"], cwd=wt_repo, check=False)

    worktrees: dict[str, Path] = {}
    for wid in workers:
        wt = wt_root / wid
        branch = f"worker/{wid}"
        _run_host_git(["worktree", "add", "--quiet", "-b", branch, str(wt), "origin/main"], cwd=wt_repo)
        _run_host_git(["config", f"branch.{branch}.remote", "origin"], cwd=wt)
        _run_host_git(["config", f"branch.{branch}.merge", "refs/heads/main"], cwd=wt)
        _run_host_git(["config", "pull.rebase", "false"], cwd=wt)
        _run_host_git(["config", "push.default", "upstream"], cwd=wt)
        worktrees[wid] = wt

    v1_sha = _rev_parse_bare_ref(bare_dir, "refs/heads/main")
    assert v1_sha is not None
    return bare_dir, wt_repo, worktrees, v1_sha


def _init_host_pf_fixture(
    run_dir: Path,
    workers: Sequence[str] = ("w1", "w2", "w3"),
    *,
    policy_path: Path | None = None,
) -> tuple[Path, Path, str]:
    """Initialize a real PF `Store` with rich seed files and worker sessions without Docker."""
    pf_state = run_dir / PF_STATE_DIRNAME
    seed_dir = pf_state / "seed"
    store_db = pf_state / "store.sqlite3"
    _create_seed_tree(seed_dir)
    store = Store.initialize(store_db, seed_dir, origin="tb4:2.3-fixture", host_task_policy=policy_path)
    try:
        for wid in workers:
            store.dispatch(wid, worker_id=wid)
    finally:
        store.close()
    return store_db, seed_dir, "pub:1"


def _git_commit_and_push_via_rpc(
    srv: GitRpcServer,
    worker_id: str,
    wt_dir: Path,
    relpath: str,
    content: str,
    message: str,
) -> Any:
    target = wt_dir / relpath
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    env = _worker_git_env(worker_id)
    _run_host_git(["add", relpath], cwd=wt_dir, env=env)
    _run_host_git(["commit", "--quiet", "-m", message], cwd=wt_dir, env=env)
    return srv._execute_git(
        RpcRequestFrame(
            argv=(GIT_SHIM_MARKER, "push", "origin", "HEAD:main"),
            cwd="/app",
            session_id=worker_id,
            worker_id=worker_id,
        )
    )


def _pf_write_draft(store: Store, session_id: str, relpath: str, content: bytes, *, mode: int = 0o100644) -> None:
    view = View(store, session_id)
    try:
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, pid=100)
    except FileNotFoundError:
        fh = view.create(relpath, mode, pid=100)
    view.write(fh, content, 0, pid=100)
    view.flush(fh, pid=100)
    view.release(fh, pid=100)


def _pf_publish_via_dispatcher(dispatcher: _LockedDispatcher, session_id: str, message: str) -> Any:
    return dispatcher.dispatch_request(
        RpcRequestFrame(
            argv=("publish", "-m", message),
            cwd="/app",
            session_id=session_id,
            worker_id=session_id,
        )
    )


# ---------------------------------------------------------------------------
# T-10: 20-round concurrent `board ready` barrier race with real review views
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_t10_concurrent_ready_unique_verifier_20_rounds_both_arms(tmp_path: Path, arm: Arm) -> None:
    spec = _make_dummy_spec(tmp_path)
    for round_idx in range(20):
        run_dir = tmp_path / f"round-{arm}-{round_idx}"
        board = FreeCollabBoardService(
            run_dir / BOARD_DB_FILENAME,
            worker_ids=("w1", "w2", "w3"),
            run_id=f"TB4-R3-2.3-t10-{round_idx:03d}",
        )
        try:
            if arm == Arm.GIT:
                _init_host_git_fixture(run_dir)
                rt: GitRuntime | PFRuntime = GitRuntime(
                    run_dir=run_dir,
                    run_id=f"TB4-R3-2.3-t10-{round_idx:03d}",
                    spec=spec,
                    adapter=HarborAdapter(),
                    board=board,
                    board_rpc_dir=run_dir / "runtime" / "board-rpc",
                )
            else:
                _init_host_pf_fixture(run_dir)
                rt = PFRuntime(
                    run_dir=run_dir,
                    run_id=f"TB4-R3-2.3-t10-{round_idx:03d}",
                    spec=spec,
                    adapter=HarborAdapter(),
                    board=board,
                    board_rpc_dir=run_dir / "runtime" / "board-rpc",
                )

            board.configure_runtime_hooks(
                get_trunk_version_fn=rt.current_trunk_version,
                get_in_flight_writes_fn=rt.in_flight_trunk_writes,
                acquire_finalize_gate_fn=rt.acquire_finalize_gate,
                release_finalize_gate_fn=rt.release_finalize_gate,
                freeze_trunk_fn=lambda reason, ver, _rt=rt: _rt.freeze_trunk(reason, pinned_version=ver),
                unfreeze_trunk_fn=rt.unfreeze_trunk,
                prepare_review_view_fn=rt.prepare_review_view,
                discard_review_view_fn=rt.discard_review_view,
                verify_review_view_fn=rt.verify_review_view,
                require_review_ready=True,
            )

            r1 = board.declare_ready("w1", summary="w1 done")
            assert r1["role"] == "parked"

            barrier = threading.Barrier(2)
            results: dict[str, dict[str, Any]] = {}
            errors: list[BaseException] = []

            def _fire(
                wid: str,
                _barrier: threading.Barrier = barrier,
                _results: dict[str, dict[str, Any]] = results,
                _board: FreeCollabBoardService = board,
                _errors: list[BaseException] = errors,
            ) -> None:
                try:
                    _barrier.wait(timeout=5.0)
                    _results[wid] = _board.declare_ready(wid, summary=f"{wid} ready")
                except BaseException as exc:  # pragma: no cover
                    _errors.append(exc)

            t2 = threading.Thread(target=_fire, args=("w2",))
            t3 = threading.Thread(target=_fire, args=("w3",))
            t2.start()
            t3.start()
            t2.join(timeout=10.0)
            t3.join(timeout=10.0)
            assert not errors

            verifiers = [wid for wid, r in results.items() if r.get("role") == "verifier"]
            parked = [wid for wid, r in results.items() if r.get("role") == "parked"]
            assert len(verifiers) == 1
            assert len(parked) == 1
            winner = verifiers[0]
            assert results[winner]["acceptance_epoch"] == 1
            assert results[winner]["review_ready"] is True
            assert results[winner]["review_dir"] == f"{CONTAINER_REVIEW_DIR}/epoch-1"

            ep = board.get_acceptance_epoch(1)
            assert ep is not None
            assert ep.verifier_id == winner
            assert ep.review_ready is True
            assert ep.bound_trunk_version == rt.current_trunk_version()
            assert rt.host_review_dir_for_epoch(1).is_dir()
            assert compute_workspace_manifest_digest(rt.host_review_dir_for_epoch(1)) == ep.review_manifest_digest
        finally:
            board.close()


# ---------------------------------------------------------------------------
# T-11 & T-13: In-flight trunk write blocks VERIFYING & finalize (both orderings,
# zero valid write cancellation, real GitRpcServer & real PF _LockedDispatcher)
# ---------------------------------------------------------------------------


def test_t11_and_t13_git_inflight_write_and_atomic_freeze_both_orderings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _make_dummy_spec(tmp_path)
    run_dir = tmp_path / "git-t11-t13"
    bare_dir, _, worktrees, v1_sha = _init_host_git_fixture(run_dir)
    board = FreeCollabBoardService(
        run_dir / BOARD_DB_FILENAME,
        worker_ids=("w1", "w2", "w3"),
        run_id="TB4-R3-2.3-git-t11",
    )
    rt = GitRuntime(
        run_dir=run_dir,
        run_id="TB4-R3-2.3-git-t11",
        spec=spec,
        adapter=HarborAdapter(),
        board=board,
        board_rpc_dir=run_dir / "runtime" / "board-rpc",
    )
    board.configure_runtime_hooks(
        get_trunk_version_fn=rt.current_trunk_version,
        get_in_flight_writes_fn=rt.in_flight_trunk_writes,
        acquire_finalize_gate_fn=rt.acquire_finalize_gate,
        release_finalize_gate_fn=rt.release_finalize_gate,
        freeze_trunk_fn=lambda reason, ver: rt.freeze_trunk(reason, pinned_version=ver),
        unfreeze_trunk_fn=rt.unfreeze_trunk,
        prepare_review_view_fn=rt.prepare_review_view,
        discard_review_view_fn=rt.discard_review_view,
        verify_review_view_fn=rt.verify_review_view,
        require_review_ready=True,
    )
    srv = GitRpcServer(
        run_dir / "runtime" / "git-rpc" / "git.sock",
        container_workdir="/app",
        events_log_path=rt.events_log_path,
        bare_repo_dir=bare_dir,
        on_trunk_publish=rt._on_trunk_publish,
        write_tracker=rt._write_tracker,
        on_trunk_writes_drained=rt._on_trunk_writes_drained,
    )
    rt._rpc_server = srv
    for wid, wt in worktrees.items():
        srv.register_worker(wid, wt)

    try:
        # ---- Part A (T-11a): Slow in-flight write defers VERIFYING until drained ----
        op_id, err = rt._write_tracker.begin_write("w1", "push")
        assert op_id is not None and err == ""
        board.declare_ready("w1")
        board.declare_ready("w2")
        r3_deferred = board.declare_ready("w3")
        assert r3_deferred["role"] == "parked"
        assert r3_deferred["waiting_inflight_writes"] is True
        assert r3_deferred["active_writers"] == ["w1"]
        assert board.summary().global_phase == BoardGlobalPhase.RUNNING

        assert rt._write_tracker.end_write(op_id) is True
        ep1 = board.on_trunk_writes_drained(rt.current_trunk_version())
        assert ep1 is not None
        assert ep1.epoch == 1 and ep1.verifier_id == "w3" and ep1.bound_trunk_version == v1_sha
        assert ep1.review_ready is True and ep1.review_dir == f"{CONTAINER_REVIEW_DIR}/epoch-1"
        deliver_review(board, 1)

        # ---- Part B (T-11b & T-13 Ordering 1: write wins gate first; valid write NOT cancelled!) ----
        push_started = threading.Event()
        allow_push_finish = threading.Event()
        orig_run_host_git = orch_mod.GitRuntime  # keep unused check clean
        _ = orig_run_host_git
        import pf_runner.git_runtime as gr_mod

        real_run_host_git = gr_mod._run_host_git

        def _slow_push_git(args: Sequence[str], **kwargs: Any) -> Any:
            if args and args[0] == "push":
                push_started.set()
                assert allow_push_finish.wait(timeout=5.0)
            return real_run_host_git(args, **kwargs)

        monkeypatch.setattr(gr_mod, "_run_host_git", _slow_push_git)

        push_resp_holder: list[Any] = []

        def _do_w1_push() -> None:
            resp = _git_commit_and_push_via_rpc(
                srv, "w1", worktrees["w1"], "src/app.py", "VERSION = 'V2'\n", "feat: V2 from w1"
            )
            push_resp_holder.append(resp)

        t_push = threading.Thread(target=_do_w1_push)
        t_push.start()
        assert push_started.wait(timeout=5.0)

        # While w1's push is in flight, w3 attempts `board finalize --epoch 1` -> MUST reject immediately!
        fin_err = dispatch_board_cli(board, ["finalize", "--epoch", "1", "--json"], worker_id="w3")
        assert fin_err.exit_code == 1
        fin_payload = json.loads(fin_err.stdout)
        assert fin_payload["error_code"] == "in_flight_writes_active"
        assert fin_payload["active_writers"] == ["w1"]
        assert rt.is_trunk_frozen is False

        # Release w1's valid write -> MUST complete undisturbed (zero cancellation!) and revoke epoch 1!
        allow_push_finish.set()
        t_push.join(timeout=10.0)
        monkeypatch.setattr(gr_mod, "_run_host_git", real_run_host_git)

        assert len(push_resp_holder) == 1 and push_resp_holder[0].exit_code == 0
        v2_sha = rt.current_trunk_version()
        assert v2_sha != v1_sha
        assert board.summary().global_phase == BoardGlobalPhase.RUNNING
        assert board.get_acceptance_epoch(1).status == "revoked"  # type: ignore[union-attr]
        assert board.get_member("w1").state == MemberLogicalState.WORKING  # type: ignore[union-attr]
        assert board.get_member("w3").state == MemberLogicalState.WORKING  # type: ignore[union-attr]

        # ---- Part C (T-13 Ordering 2: finalize wins gate first; late publish rejected!) ----
        board.declare_ready("w1")
        r3_ep2 = board.declare_ready("w3")
        assert r3_ep2["role"] == "verifier" and r3_ep2["acceptance_epoch"] == 2
        assert r3_ep2["bound_trunk_version"] == v2_sha
        assert r3_ep2["review_ready"] is True
        deliver_review(board, 2)

        fin_ok = dispatch_board_cli(board, ["finalize", "--epoch", "2", "-m", "V2 confirmed", "--json"], worker_id="w3")
        assert fin_ok.exit_code == 0
        assert rt.is_trunk_frozen is True

        # Late push after finalize MUST be rejected without mutating bare.git main!
        late_resp = _git_commit_and_push_via_rpc(
            srv, "w1", worktrees["w1"], "src/app.py", "VERSION = 'V3-LATE'\n", "late push"
        )
        assert late_resp.exit_code == 1
        assert "frozen" in late_resp.stderr.lower()
        assert rt.current_trunk_version() == v2_sha

        # DEF-2: export_trunk asserts exact commit SHA and matches review view byte-for-byte!
        with pytest.raises(RuntimeError, match="mismatch"):
            rt.export_trunk(run_dir / "bad-export", expected_version=v1_sha)

        export_dir = run_dir / "verifier" / "trunk-export"
        rt.export_trunk(export_dir, expected_version=v2_sha)
        review_dir_host = rt.host_review_dir_for_epoch(2)
        assert diff_workspace_manifests(review_dir_host, export_dir) == []
        assert compute_workspace_manifest_digest(export_dir) == board.get_acceptance_epoch(2).review_manifest_digest  # type: ignore[union-attr]
        assert (export_dir / "src" / "app.py").read_text(encoding="utf-8") == "VERSION = 'V2'\n"
        assert (export_dir / "latest.py").is_symlink()
        assert os.readlink(export_dir / "latest.py") == "src/app.py"
        assert (stat.S_IMODE(os.lstat(export_dir / "run.sh").st_mode) & 0o111) != 0
    finally:
        board.close()


def test_t11_and_t13_pf_inflight_write_atomic_freeze_and_shared_disabled(tmp_path: Path) -> None:
    spec = _make_dummy_spec(tmp_path)
    run_dir = tmp_path / "pf-t11-t13"

    # Explicit host_task_policy containing `[shared]` to verify DEF-1 stripping & warning in free-collab.
    user_policy = tmp_path / "user-shared-policy.toml"
    user_policy.write_text('[shared]\npaths = ["shared_state.db"]\n', encoding="utf-8")

    store_db, _, _ = _init_host_pf_fixture(run_dir)
    board = FreeCollabBoardService(
        run_dir / BOARD_DB_FILENAME,
        worker_ids=("w1", "w2", "w3"),
        run_id="TB4-R3-2.3-pf-t11",
    )
    rt = PFRuntime(
        run_dir=run_dir,
        run_id="TB4-R3-2.3-pf-t11",
        spec=spec,
        adapter=HarborAdapter(),
        board=board,
        board_rpc_dir=run_dir / "runtime" / "board-rpc",
        host_task_policy_path=user_policy,
    )
    assert rt.shared_dir_enabled is False
    rt._audit_disabled_shared_policy()
    assert any(w.code == "pf_shared_disabled_in_free_collab" for w in rt.policy_warnings)

    # Plant a file inside `pf-state/shared/` to prove free-collab export & review NEVER overlay it!
    rt.shared_dir.mkdir(parents=True, exist_ok=True)
    (rt.shared_dir / "leaked_shared.txt").write_text("MUST NOT APPEAR IN EXPORT\n", encoding="utf-8")

    board.configure_runtime_hooks(
        get_trunk_version_fn=rt.current_trunk_version,
        get_in_flight_writes_fn=rt.in_flight_trunk_writes,
        acquire_finalize_gate_fn=rt.acquire_finalize_gate,
        release_finalize_gate_fn=rt.release_finalize_gate,
        freeze_trunk_fn=lambda reason, ver: rt.freeze_trunk(reason, pinned_version=ver),
        unfreeze_trunk_fn=rt.unfreeze_trunk,
        prepare_review_view_fn=rt.prepare_review_view,
        discard_review_view_fn=rt.discard_review_view,
        verify_review_view_fn=rt.verify_review_view,
        require_review_ready=True,
    )

    store_w1 = Store(store_db)
    store_w3 = Store(store_db)
    try:
        runner_w1 = ValidationRunner(store_w1, "w1", "/app")
        runner_w3 = ValidationRunner(store_w3, "w3", "/app")
        cli_w1 = PFCliDispatcher(runner_w1)
        cli_w3 = PFCliDispatcher(runner_w3)

        disp_w1 = _LockedDispatcher(
            cli_w1,
            frozen_event=rt._trunk_frozen,
            freeze_reason_fn=lambda: rt.freeze_reason,
            worker_id="w1",
            on_trunk_publish=rt._on_trunk_publish,
            write_tracker=rt._write_tracker,
            publish_order_lock=rt._publish_order_lock,
            on_trunk_writes_drained=rt._on_trunk_writes_drained,
            current_trunk_version_fn=rt.current_trunk_version,
        )
        disp_w3 = _LockedDispatcher(
            cli_w3,
            frozen_event=rt._trunk_frozen,
            freeze_reason_fn=lambda: rt.freeze_reason,
            worker_id="w3",
            on_trunk_publish=rt._on_trunk_publish,
            write_tracker=rt._write_tracker,
            publish_order_lock=rt._publish_order_lock,
            on_trunk_writes_drained=rt._on_trunk_writes_drained,
            current_trunk_version_fn=rt.current_trunk_version,
        )

        # ---- T-11a: Slow in-flight PF publish defers VERIFYING ----
        op_id, err = rt._write_tracker.begin_write("w1", "publish")
        assert op_id is not None and err == ""
        board.declare_ready("w1")
        board.declare_ready("w2")
        r3_wait = board.declare_ready("w3")
        assert r3_wait["waiting_inflight_writes"] is True and r3_wait["role"] == "parked"
        assert rt._write_tracker.end_write(op_id) is True
        ep1 = board.on_trunk_writes_drained(rt.current_trunk_version())
        assert ep1 is not None and ep1.epoch == 1 and ep1.bound_trunk_version == "pub:1"
        assert ep1.review_ready is True
        deliver_review(board, 1)

        # ---- T-11b & T-13 Ordering 1: Slow real `pf publish` blocks finalize & completes undisturbed ----
        _pf_write_draft(store_w1, "w1", "src/app.py", b"VERSION = 'PF-V2'\n")
        pub_started = threading.Event()
        allow_pub_finish = threading.Event()
        real_dispatch = cli_w1.dispatch_request

        def _slow_pf_dispatch(req: RpcRequestFrame, *, cancel_event: threading.Event | None = None) -> Any:
            pub_started.set()
            assert allow_pub_finish.wait(timeout=5.0)
            return real_dispatch(req, cancel_event=cancel_event)

        cli_w1.dispatch_request = _slow_pf_dispatch  # type: ignore[method-assign]
        pub_holder: list[Any] = []

        def _do_pf_pub() -> None:
            pub_holder.append(_pf_publish_via_dispatcher(disp_w1, "w1", "PF V2 update"))

        t_pub = threading.Thread(target=_do_pf_pub)
        t_pub.start()
        assert pub_started.wait(timeout=5.0)

        fin_err = dispatch_board_cli(board, ["finalize", "--epoch", "1", "--json"], worker_id="w3")
        assert fin_err.exit_code == 1
        assert json.loads(fin_err.stdout)["error_code"] == "in_flight_writes_active"
        assert rt.is_trunk_frozen is False

        allow_pub_finish.set()
        t_pub.join(timeout=10.0)
        cli_w1.dispatch_request = real_dispatch  # type: ignore[method-assign]

        assert len(pub_holder) == 1 and pub_holder[0].exit_code == 0
        assert rt.current_trunk_version() == "pub:2"
        assert board.get_acceptance_epoch(1).status == "revoked"  # type: ignore[union-attr]

        # ---- T-12c: Verifier self-publish revokes epoch 2 while keeping peers w1/w2 READY ----
        board.declare_ready("w1")
        ep2_r = board.declare_ready("w3")
        assert ep2_r["role"] == "verifier" and ep2_r["acceptance_epoch"] == 2
        assert ep2_r["bound_trunk_version"] == "pub:2"

        _pf_write_draft(store_w3, "w3", "src/hotfix.py", b"HOTFIX = True\n")
        self_pub = _pf_publish_via_dispatcher(disp_w3, "w3", "verifier hotfix")
        assert self_pub.exit_code == 0
        assert rt.current_trunk_version() == "pub:3"
        assert board.get_acceptance_epoch(2).status == "revoked"  # type: ignore[union-attr]
        assert board.get_member("w3").state == MemberLogicalState.WORKING  # type: ignore[union-attr]
        # Peers w1 & w2 remain READY (zero broadcast wakeup)!
        assert board.get_member("w1").state == MemberLogicalState.READY  # type: ignore[union-attr]
        assert board.get_member("w2").state == MemberLogicalState.READY  # type: ignore[union-attr]

        # Re-ready w3 -> wins epoch 3 bound to pub:3 -> finalize succeeds -> late publish rejected!
        ep3_r = board.declare_ready("w3")
        assert ep3_r["role"] == "verifier" and ep3_r["acceptance_epoch"] == 3 and ep3_r["bound_trunk_version"] == "pub:3"
        deliver_review(board, 3)

        fin_ok = dispatch_board_cli(board, ["finalize", "--epoch", "3", "-m", "pub:3 confirmed", "--json"], worker_id="w3")
        assert fin_ok.exit_code == 0
        assert rt.is_trunk_frozen is True

        _pf_write_draft(store_w1, "w1", "src/late.py", b"LATE = True\n")
        late_pub = _pf_publish_via_dispatcher(disp_w1, "w1", "late pub after finalize")
        assert late_pub.exit_code == 1
        assert "frozen" in (late_pub.stderr + late_pub.stdout).lower()
        assert rt.current_trunk_version() == "pub:3"

        # DEF-1: pinned export matches review view byte-for-byte & NEVER overlays `pf-state/shared/`!
        with pytest.raises(RuntimeError, match="mismatch"):
            rt.export_trunk(run_dir / "bad-pf-export", expected_version="pub:2")

        export_dir = run_dir / "verifier" / "trunk-export"
        rt.export_trunk(export_dir, expected_version="pub:3")
        review_dir_host = rt.host_review_dir_for_epoch(3)
        assert not (export_dir / "leaked_shared.txt").exists()
        assert not (review_dir_host / "leaked_shared.txt").exists()
        assert diff_workspace_manifests(review_dir_host, export_dir) == []
        assert compute_workspace_manifest_digest(export_dir) == board.get_acceptance_epoch(3).review_manifest_digest  # type: ignore[union-attr]
        assert (export_dir / "src" / "app.py").read_text(encoding="utf-8") == "VERSION = 'PF-V2'\n"
        assert (export_dir / "src" / "hotfix.py").read_text(encoding="utf-8") == "HOTFIX = True\n"

        # Legacy compatibility check: `materialize_pf_trunk(..., publication=None)` still overlays shared when requested.
        legacy_export = run_dir / "legacy-export"
        materialize_pf_trunk(store_db, legacy_export, publication=None, include_shared_dir=True)
        assert (legacy_export / "leaked_shared.txt").is_file()
    finally:
        store_w1.close()
        store_w3.close()
        board.close()


# ---------------------------------------------------------------------------
# T-14 & T-20: Multi-step-SWE step transition + late/stale/missing/duplicate finalize
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_t14_and_t20_multistep_transition_and_duplicate_or_stale_finalize(tmp_path: Path, arm: Arm) -> None:
    spec = _make_dummy_spec(tmp_path)
    run_dir = tmp_path / f"t14-t20-{arm}"
    board = FreeCollabBoardService(
        run_dir / BOARD_DB_FILENAME,
        worker_ids=("w1", "w2", "w3"),
        run_id=f"TB4-R3-2.3-t20-{arm}",
    )
    if arm == Arm.GIT:
        bare_dir, _, worktrees, v1 = _init_host_git_fixture(run_dir)
        rt: GitRuntime | PFRuntime = GitRuntime(
            run_dir=run_dir,
            run_id=f"TB4-R3-2.3-t20-{arm}",
            spec=spec,
            adapter=HarborAdapter(),
            board=board,
            board_rpc_dir=run_dir / "runtime" / "board-rpc",
        )
        srv = GitRpcServer(
            run_dir / "runtime" / "git-rpc" / "git.sock",
            container_workdir="/app",
            events_log_path=rt.events_log_path,
            bare_repo_dir=bare_dir,
            on_trunk_publish=rt._on_trunk_publish,
            write_tracker=rt._write_tracker,
            on_trunk_writes_drained=rt._on_trunk_writes_drained,
        )
        rt._rpc_server = srv
        for wid, wt in worktrees.items():
            srv.register_worker(wid, wt)
    else:
        store_db, _, v1 = _init_host_pf_fixture(run_dir)
        rt = PFRuntime(
            run_dir=run_dir,
            run_id=f"TB4-R3-2.3-t20-{arm}",
            spec=spec,
            adapter=HarborAdapter(),
            board=board,
            board_rpc_dir=run_dir / "runtime" / "board-rpc",
        )

    freeze_calls: list[tuple[str, str]] = []

    def _tracked_freeze(reason: str, ver: str) -> None:
        freeze_calls.append((reason, ver))
        rt.freeze_trunk(reason, pinned_version=ver)

    board.configure_runtime_hooks(
        get_trunk_version_fn=rt.current_trunk_version,
        get_in_flight_writes_fn=rt.in_flight_trunk_writes,
        acquire_finalize_gate_fn=rt.acquire_finalize_gate,
        release_finalize_gate_fn=rt.release_finalize_gate,
        freeze_trunk_fn=_tracked_freeze,
        unfreeze_trunk_fn=rt.unfreeze_trunk,
        prepare_review_view_fn=rt.prepare_review_view,
        discard_review_view_fn=rt.discard_review_view,
        verify_review_view_fn=rt.verify_review_view,
        require_review_ready=True,
    )

    try:
        # Persist fake worker session marker to prove Step 2 preserves session history on disk.
        for wid in ("w1", "w2", "w3"):
            sdir = run_dir / WORKERS_DIRNAME / wid
            sdir.mkdir(parents=True, exist_ok=True)
            (sdir / SESSION_DB_FILENAME).write_text(f"session-history-{wid}-step1", encoding="utf-8")

        # T-20: Same w3 wins epoch 1 on V1, wakes w1 (no publish), re-readies -> epoch 2 on SAME V1!
        board.declare_ready("w1")
        board.declare_ready("w2")
        r_ep1 = board.declare_ready("w3")
        assert r_ep1["acceptance_epoch"] == 1 and r_ep1["bound_trunk_version"] == v1

        wk = board.wake_members("w3", "w1", reason="double check edge case")
        assert wk["revoked_epoch"] == 1

        board.declare_ready("w1")
        r_ep2 = board.declare_ready("w3")
        assert r_ep2["acceptance_epoch"] == 2 and r_ep2["bound_trunk_version"] == v1
        assert r_ep2["review_ready"] is True
        deliver_review(board, 2)

        # Missing --epoch -> exit 2, epoch 2 STILL active!
        miss = dispatch_board_cli(board, ["finalize", "--json"], worker_id="w3")
        assert miss.exit_code == 2 and json.loads(miss.stdout)["error_code"] == "missing_epoch"
        assert board.get_acceptance_epoch(2).status == "active"  # type: ignore[union-attr]

        # Stale --epoch 1 -> exit 1, epoch 2 STILL active!
        stale = dispatch_board_cli(board, ["finalize", "--epoch", "1", "--json"], worker_id="w3")
        assert stale.exit_code == 1 and json.loads(stale.stdout)["error_code"] == "stale_acceptance_epoch"
        assert board.get_acceptance_epoch(2).status == "active"  # type: ignore[union-attr]

        # Concurrent duplicate `finalize --epoch 2` -> both exit 0, freeze called STRICTLY ONCE!
        bar = threading.Barrier(2)
        fin_outs: list[Any] = []

        def _fin_call() -> None:
            bar.wait(timeout=5.0)
            fin_outs.append(
                dispatch_board_cli(board, ["finalize", "--epoch", "2", "-m", "step1 ok", "--json"], worker_id="w3")
            )

        ta = threading.Thread(target=_fin_call)
        tb = threading.Thread(target=_fin_call)
        ta.start()
        tb.start()
        ta.join(timeout=10.0)
        tb.join(timeout=10.0)

        assert len(fin_outs) == 2
        assert all(r.exit_code == 0 for r in fin_outs)
        parsed = [json.loads(r.stdout) for r in fin_outs]
        assert sorted(bool(p["already_finalized"]) for p in parsed) == [False, True]
        assert len(freeze_calls) == 1
        assert rt.is_trunk_frozen is True

        # Lock Step 1 export independently.
        step1_export = run_dir / "step-1-export"
        rt.export_trunk(step1_export, expected_version=v1)
        step1_digest = compute_workspace_manifest_digest(step1_export)
        assert step1_digest == board.get_acceptance_epoch(2).review_manifest_digest  # type: ignore[union-attr]

        # ---- T-14: open_next_step(2) unfreezes trunk, advances epoch floor, resets WORKING ----
        step2_res = board.open_next_step(2, step_name="step-2")
        assert step2_res["step_index"] == 2
        assert step2_res["acceptance_epoch_floor"] >= 3
        assert rt.is_trunk_frozen is False
        assert board.is_finalized() is False
        assert all(m.state == MemberLogicalState.WORKING for m in board.list_members())

        # Cross-step replay of Step 1's epoch 2 MUST fail in Step 2!
        cross_running = dispatch_board_cli(board, ["finalize", "--epoch", "2", "--json"], worker_id="w3")
        assert cross_running.exit_code == 1 and json.loads(cross_running.stdout)["error_code"] == "not_in_verifying_phase"

        # Publish V2 in Step 2 (confirming trunk was unfrozen cleanly).
        if arm == Arm.GIT:
            assert isinstance(rt, GitRuntime) and rt._rpc_server is not None
            push2 = _git_commit_and_push_via_rpc(
                rt._rpc_server, "w1", worktrees["w1"], "src/app.py", "VERSION = 'STEP2'\n", "step 2 feature"
            )
            assert push2.exit_code == 0
            v2 = rt.current_trunk_version()
        else:
            st_w1 = Store(store_db)
            try:
                disp = _LockedDispatcher(
                    PFCliDispatcher(ValidationRunner(st_w1, "w1", "/app")),
                    frozen_event=rt._trunk_frozen,
                    freeze_reason_fn=lambda: rt.freeze_reason,
                    worker_id="w1",
                    on_trunk_publish=rt._on_trunk_publish,
                    write_tracker=rt._write_tracker,
                    publish_order_lock=rt._publish_order_lock,
                    on_trunk_writes_drained=rt._on_trunk_writes_drained,
                    current_trunk_version_fn=rt.current_trunk_version,
                )
                _pf_write_draft(st_w1, "w1", "src/app.py", b"VERSION = 'STEP2'\n")
                pub2 = _pf_publish_via_dispatcher(disp, "w1", "step 2 feature")
                assert pub2.exit_code == 0
            finally:
                st_w1.close()
            v2 = rt.current_trunk_version()
        assert v2 != v1

        board.declare_ready("w1")
        board.declare_ready("w2")
        step2_ep = board.declare_ready("w3")
        s2_epoch = int(step2_ep["acceptance_epoch"])
        assert s2_epoch >= 4
        assert step2_ep["bound_trunk_version"] == v2
        deliver_review(board, s2_epoch)

        # Cross-step replay of Step 1's epoch 2 during Step 2 VERIFYING MUST reject WITHOUT revoking Step 2 epoch!
        cross_verifying = dispatch_board_cli(board, ["finalize", "--epoch", "2", "--json"], worker_id="w3")
        assert cross_verifying.exit_code == 1
        assert json.loads(cross_verifying.stdout)["error_code"] == "stale_acceptance_epoch"
        assert board.get_acceptance_epoch(s2_epoch).status == "active"  # type: ignore[union-attr]

        # Finalize Step 2 cleanly; Step 1 export & session history remain intact!
        fin_s2 = dispatch_board_cli(board, ["finalize", "--epoch", str(s2_epoch), "-m", "step2 ok", "--json"], worker_id="w3")
        assert fin_s2.exit_code == 0
        assert compute_workspace_manifest_digest(step1_export) == step1_digest
        assert (step1_export / "src" / "app.py").read_text(encoding="utf-8") == "VERSION = 'V1'\n"
        for wid in ("w1", "w2", "w3"):
            assert (run_dir / WORKERS_DIRNAME / wid / SESSION_DB_FILENAME).read_text(encoding="utf-8") == f"session-history-{wid}-step1"
    finally:
        board.close()


# ---------------------------------------------------------------------------
# T-21: Local V5 + private draft vs trunk V6, review-not-ready, missing review
# rebuild, export manifest mismatch refusal, and post-FINALIZED crash resume
# ---------------------------------------------------------------------------


@dataclass
class _HostTestHandle:
    worker_id: str
    container_name: str
    workspace: Any
    alive: bool = True
    worktree_dir: Path | None = None
    rpc_store: Store | None = None
    rpc_lock: threading.RLock | None = None

    def is_container_alive(self) -> bool:
        return self.alive

    def compaction_snapshot(self) -> str:
        return "clean"


class _HostBoardShellWorkspace:
    """Runs real C11 `board` CLI over per-worker UDS socket plus local file/git/pf actions."""

    def __init__(
        self,
        worker_id: str,
        board_sock: Path,
        *,
        on_bash: Callable[[str, str], dict[str, Any] | None] | None = None,
    ) -> None:
        self.worker_id = worker_id
        self.board_sock = board_sock
        self._on_bash = on_bash
        self.identity = {"kind": "host-c11-board", "worker": worker_id}

    def compaction_status(self) -> str:
        return "clean"

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "bash":
            cmd = str(arguments.get("command") or "")
            if self._on_bash is not None:
                custom = self._on_bash(self.worker_id, cmd)
                if custom is not None:
                    return custom
            tokens = shlex.split(cmd)
            if tokens and tokens[0] == "board":
                env = dict(os.environ)
                env["PF_BOARD_SOCK"] = str(self.board_sock)
                env["PF_WORKER_ID"] = self.worker_id
                env["PF_BOARD_PROTOCOL"] = "free"
                proc = subprocess.run(
                    [str(BOARD_BIN), *tokens[1:]],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=10.0,
                )
                combined = proc.stdout + proc.stderr
                return {
                    "exit_code": proc.returncode,
                    "output": combined,
                    "bytes": len(combined.encode("utf-8", "replace")),
                    "truncated": False,
                    "duration_ms": 1,
                }
            return {"exit_code": 0, "output": f"ran: {cmd}\n", "bytes": 10, "truncated": False, "duration_ms": 1}
        return {"ok": True}


class _HostRealGitRuntime(GitRuntime):
    """Real `GitRuntime` using host `bare.git`, worktrees, `GitRpcServer`, and review views (no Docker)."""

    def __init__(self, *, on_bash: Callable[[str, str], dict[str, Any] | None] | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._on_bash = on_bash
        self.host_handles: dict[str, _HostTestHandle] = {}

    def prepare(self, worker_ids: Sequence[str]) -> None:
        self.review_root_dir.mkdir(parents=True, exist_ok=True)
        if not self.bare_repo_dir.exists():
            _init_host_git_fixture(self.run_dir, worker_ids)
        if self._rpc_server is None:
            self._rpc_server = GitRpcServer(
                self.git_rpc_sock,
                container_workdir=self.spec.workdir,
                events_log_path=self.events_log_path,
                bare_repo_dir=self.bare_repo_dir,
                socket_mode=0o666,
                on_trunk_publish=self._on_trunk_publish,
                write_tracker=self._write_tracker,
                on_trunk_writes_drained=self._on_trunk_writes_drained,
            ).start()
            if self._trunk_frozen.is_set() or self._write_tracker.is_frozen:
                self._rpc_server.freeze_trunk(self.freeze_reason, pinned_version=self._write_tracker.pinned_version)
        for wid in worker_ids:
            wt = self.worktrees_root / wid
            self._rpc_server.register_worker(wid, wt)

    def start_worker(self, worker_id: str) -> Any:
        sock = self.board_rpc_dir / worker_id / "board.sock"
        ws = _HostBoardShellWorkspace(worker_id, sock, on_bash=self._on_bash)
        h = _HostTestHandle(
            worker_id=worker_id,
            container_name=f"host-git-{worker_id}",
            workspace=ws,
            worktree_dir=self.worktrees_root / worker_id,
        )
        self.host_handles[worker_id] = h
        return h

    def stop_worker(self, worker_id: str, *, isolated: bool = False) -> None:
        _ = isolated
        h = self.host_handles.get(worker_id)
        if h is not None:
            h.alive = False

    def stop_worker_containers(self, worker_ids: Sequence[str]) -> None:
        for wid in worker_ids:
            h = self.host_handles.get(wid)
            if h is not None:
                h.alive = False


class _HostRealPFRuntime(PFRuntime):
    """Real `PFRuntime` using host `Store`, `_LockedDispatcher`, and review views (no Docker/FUSE)."""

    def __init__(self, *, on_bash: Callable[[str, str], dict[str, Any] | None] | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._on_bash = on_bash
        self.host_handles: dict[str, _HostTestHandle] = {}
        self.dispatchers: dict[str, _LockedDispatcher] = {}
        self._stores: dict[str, Store] = {}

    def prepare(self, worker_ids: Sequence[str]) -> None:
        self.review_root_dir.mkdir(parents=True, exist_ok=True)
        if not self.store_db_path.is_file():
            _init_host_pf_fixture(self.run_dir, worker_ids)
        self._audit_disabled_shared_policy()
        for wid in worker_ids:
            if wid not in self._stores:
                st = Store(self.store_db_path)
                self._stores[wid] = st
                disp = _LockedDispatcher(
                    PFCliDispatcher(ValidationRunner(st, wid, "/app")),
                    frozen_event=self._trunk_frozen,
                    freeze_reason_fn=lambda: self.freeze_reason,
                    worker_id=wid,
                    on_trunk_publish=self._on_trunk_publish,
                    write_tracker=self._write_tracker,
                    publish_order_lock=self._publish_order_lock,
                    on_trunk_writes_drained=self._on_trunk_writes_drained,
                    current_trunk_version_fn=self.current_trunk_version,
                )
                self.dispatchers[wid] = disp

    def start_worker(self, worker_id: str) -> Any:
        sock = self.board_rpc_dir / worker_id / "board.sock"
        ws = _HostBoardShellWorkspace(worker_id, sock, on_bash=self._on_bash)
        disp = self.dispatchers[worker_id]
        h = _HostTestHandle(
            worker_id=worker_id,
            container_name=f"host-pf-{worker_id}",
            workspace=ws,
            rpc_store=self._stores[worker_id],
            rpc_lock=disp.lock,
        )
        self.host_handles[worker_id] = h
        return h

    def stop_worker(self, worker_id: str, *, isolated: bool = False) -> None:
        _ = isolated
        h = self.host_handles.get(worker_id)
        if h is not None:
            h.alive = False

    def stop_worker_containers(self, worker_ids: Sequence[str]) -> None:
        for wid in worker_ids:
            h = self.host_handles.get(wid)
            if h is not None:
                h.alive = False

    def close(self) -> None:
        self.freeze_trunk("runtime_closing")
        for st in self._stores.values():
            st.close()
        self._stores.clear()


class _RecordingAdapter(HarborAdapter):
    """Test adapter recording every `verify_workspace` call and exported bytes."""

    def __init__(self, spec: Any | None = None) -> None:
        super().__init__()
        self._spec = spec
        self.verify_calls: list[tuple[Path, str | None]] = []

    def load_task(self, task_dir: Path | str) -> Any:
        if self._spec is not None:
            return self._spec
        return super().load_task(task_dir)

    def verify_workspace(self, spec: HarborTaskSpec, workspace_dir: Path, **kwargs: Any) -> VerificationResult:
        _ = spec, kwargs
        digest = compute_workspace_manifest_digest(workspace_dir)
        self.verify_calls.append((workspace_dir, digest))
        return VerificationResult(
            reward=1.0,
            verified=True,
            exit_code=0,
            ctrf_passed=3,
            ctrf_total=3,
            reward_source="test",
        )


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_t21_local_v5_vs_trunk_v6_review_view_missing_rebuild_and_orchestrator_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arm: Arm
) -> None:
    """Full orchestrator T-21:
    - w3 stays at local V5 + untouched private draft while w1 publishes V6.
    - Review view materializes exact V6 without touching w3's draft.
    - Deleting host review view before finalize causes `review_view_not_ready` + automatic rebuild.
    - After receiving the rebuilt view and inspecting it, finalize succeeds,
      export matches review view byte-for-byte, and `export_state == 'verified'`.
    """
    spec = _make_dummy_spec(tmp_path)
    run_dir = tmp_path / f"orch-t21-{arm}"
    adapter = _RecordingAdapter(spec)
    runtime_holder: list[Any] = []
    v6_published = threading.Event()
    w1_w2_ready = threading.Barrier(2)
    tampered_review_once = threading.Event()

    def _on_bash(wid: str, cmd: str) -> dict[str, Any] | None:
        rt = runtime_holder[0]
        if cmd == "__PUBLISH_V6__":
            if arm == Arm.GIT:
                assert rt._rpc_server is not None
                resp = _git_commit_and_push_via_rpc(
                    rt._rpc_server, wid, rt.worktrees_root / wid, "src/app.py", "VERSION = 'V6'\n", "publish V6"
                )
                assert resp.exit_code == 0
            else:
                _pf_write_draft(rt._stores[wid], wid, "src/app.py", b"VERSION = 'V6'\n")
                resp = _pf_publish_via_dispatcher(rt.dispatchers[wid], wid, "publish V6")
                assert resp.exit_code == 0
            v6_published.set()
            return {"exit_code": 0, "output": "published V6\n", "bytes": 13, "truncated": False, "duration_ms": 1}
        if cmd == "__WRITE_PRIVATE_DRAFT__":
            if arm == Arm.GIT:
                (rt.worktrees_root / wid / "private_draft.txt").write_text("w3 secret draft\n", encoding="utf-8")
            else:
                _pf_write_draft(rt._stores[wid], wid, "private_draft.txt", b"w3 secret draft\n")
            return {"exit_code": 0, "output": "draft written\n", "bytes": 14, "truncated": False, "duration_ms": 1}
        if cmd == "__DELETE_REVIEW_DIR_ONCE__":
            if not tampered_review_once.is_set():
                tampered_review_once.set()
                shutil.rmtree(rt.host_review_dir_for_epoch(1), ignore_errors=True)
            return {"exit_code": 0, "output": "removed review dir\n", "bytes": 19, "truncated": False, "duration_ms": 1}
        if cmd == "__INSPECT_REVIEW_EPOCH_1__":
            rdir = rt.host_review_dir_for_epoch(1)
            assert rdir.is_dir()
            assert (rdir / "src" / "app.py").read_text(encoding="utf-8") == "VERSION = 'V6'\n"
            assert not (rdir / "private_draft.txt").exists()
            return {"exit_code": 0, "output": "review verified V6\n", "bytes": 19, "truncated": False, "duration_ms": 1}
        return None

    def _make_runtime(**kwargs: Any) -> Any:
        rt = (
            _HostRealGitRuntime(on_bash=_on_bash, **kwargs)
            if arm == Arm.GIT
            else _HostRealPFRuntime(on_bash=_on_bash, **kwargs)
        )
        runtime_holder.append(rt)
        return rt

    monkeypatch.setattr(orch_mod, "GitRuntime" if arm == Arm.GIT else "PFRuntime", _make_runtime)

    worker_turns = {"w1": 0, "w2": 0, "w3": 0}
    w3_saw_finalize_reject = {"flag": False}

    def _transport_factory(wid: str) -> Any:
        def _transport(
            provider: Provider,
            session_id: str,
            body: str,
            observed: dict[str, Any],
            **_kw: Any,
        ) -> dict[str, Any]:
            _ = provider, session_id
            observed["done"] = True
            observed["usage"] = _usage()
            messages = list(json.loads(body).get("messages") or [])
            worker_turns[wid] += 1
            step = worker_turns[wid]
            if wid == "w1":
                if step == 1:
                    return _tool_call_msg("w1-1", "bash", {"command": "__PUBLISH_V6__"})
                if step == 2:
                    w1_w2_ready.wait(timeout=10.0)
                    return _tool_call_msg("w1-2", "bash", {"command": 'board ready -m "V6 pushed"'})
                return _text_msg("w1 done")
            if wid == "w2":
                if step == 1:
                    assert v6_published.wait(timeout=10.0)
                    w1_w2_ready.wait(timeout=10.0)
                    return _tool_call_msg("w2-1", "bash", {"command": 'board ready -m "w2 ok"'})
                return _text_msg("w2 done")
            # w3: writes private draft while staying at local V5, waits for w1+w2 ready, becomes verifier
            if step == 1:
                assert v6_published.wait(timeout=10.0)
                return _tool_call_msg("w3-1", "bash", {"command": "__WRITE_PRIVATE_DRAFT__"})
            if step == 2:
                # Wait briefly for w1 & w2 to declare ready so w3 is deterministic last-ready verifier.
                rt = runtime_holder[0]
                for _ in range(100):
                    if sum(1 for m in rt.board.list_members() if m.state == MemberLogicalState.READY) >= 2:
                        break
                    time.sleep(0.02)
                return _tool_call_msg("w3-2", "bash", {"command": 'board ready -m "w3 ready"'})
            if step == 3:
                # Simulate review directory disappearing before finalize!
                return _tool_call_msg("w3-3", "bash", {"command": "__DELETE_REVIEW_DIR_ONCE__"})
            if step == 4:
                return _tool_call_msg("w3-4", "bash", {"command": 'board finalize --epoch 1 -m "try missing"'})
            if step == 5:
                # The rebuilt view is independently delivered beside the rejected tool receipt.
                assert "Read-only review:" in messages[-1]["content"]
                last_tool_out = next(m["content"] for m in reversed(messages) if m.get("tool_call_id") == "w3-4")
                if "rebuilding snapshot" in last_tool_out or "review view" in last_tool_out:
                    w3_saw_finalize_reject["flag"] = True
                return _tool_call_msg("w3-5", "bash", {"command": "board status"})
            if step == 6:
                return _tool_call_msg("w3-6", "bash", {"command": "__INSPECT_REVIEW_EPOCH_1__"})
            if step == 7:
                return _tool_call_msg("w3-7", "bash", {"command": 'board finalize --epoch 1 -m "V6 verified"'})
            return _text_msg("w3 done")

        return _transport

    cfg = RunConfig(
        run_id=f"TB4-R3-2.3-t21-{arm}",
        task_dir=spec.task_dir,
        run_dir=run_dir,
        arm=arm,
        provider=_dummy_provider(),
        mode=RunMode.FREE_COLLAB,
        workers_count=3,
        wall_timeout_sec=30,
        skip_verifier=False,
        transport_factory=_transport_factory,
        watchdog_interval_sec=0.05,
        shutdown_grace_sec=3.0,
    )
    res = MultiWorkerOrchestrator(cfg, adapter=adapter).run()
    assert res.run_state.status == RunStatus.COMPLETED
    assert w3_saw_finalize_reject["flag"] is True
    assert len(adapter.verify_calls) == 1

    export_dir = run_dir / VERIFIER_DIRNAME / "trunk-export"
    review_dir_host = run_dir / "runtime" / "review" / "epoch-1"
    assert diff_workspace_manifests(review_dir_host, export_dir) == []
    assert (export_dir / "src" / "app.py").read_text(encoding="utf-8") == "VERSION = 'V6'\n"
    assert not (export_dir / "private_draft.txt").exists()

    # Verify w3's local V5 + private draft stayed 100% untouched!
    if arm == Arm.GIT:
        wt3 = run_dir / "git-state" / "worktrees" / "w3"
        assert (wt3 / "src" / "app.py").read_text(encoding="utf-8") == "VERSION = 'V1'\n"
        assert (wt3 / "private_draft.txt").read_text(encoding="utf-8") == "w3 secret draft\n"
    else:
        with Store(run_dir / PF_STATE_DIRNAME / "store.sqlite3") as st_chk:
            draft_paths = [d["path"] for d in st_chk.drafts("w3")]
            assert "private_draft.txt" in draft_paths

    # Verify persisted `acceptance_epochs` export progress & summary provenance match byte-for-byte.
    with FreeCollabBoardService(run_dir / BOARD_DB_FILENAME) as b_chk:
        ep1 = b_chk.get_acceptance_epoch(1)
        assert ep1 is not None
        assert ep1.status == "finalized"
        assert ep1.export_state == "verified"
        assert ep1.export_manifest_digest == ep1.review_manifest_digest
        assert ep1.export_manifest_digest == adapter.verify_calls[0][1]

    # Post-FINALIZED `--resume` MUST freeze trunk, launch 0 workers, and reuse `verification.json`!
    resumed_cfg = RunConfig(
        run_id=f"TB4-R3-2.3-t21-{arm}",
        task_dir=spec.task_dir,
        run_dir=run_dir,
        arm=arm,
        provider=_dummy_provider(),
        mode=RunMode.FREE_COLLAB,
        workers_count=3,
        wall_timeout_sec=30,
        skip_verifier=False,
        resume=True,
        transport_factory=lambda _wid: (_ for _ in ()).throw(AssertionError("LLM must not run on finalized resume")),
        watchdog_interval_sec=0.05,
        shutdown_grace_sec=3.0,
    )
    res_resume = MultiWorkerOrchestrator(resumed_cfg, adapter=adapter).run()
    assert res_resume.run_state.status == RunStatus.COMPLETED
    assert len(adapter.verify_calls) == 1  # Reused saved verification.json!
    assert res_resume.verification is not None and res_resume.verification.reward == 1.0


def test_t21_export_manifest_mismatch_refuses_grading_and_preserves_diff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If exported snapshot digest disagrees with confirmed review digest, refuse grading and save diff."""
    spec = _make_dummy_spec(tmp_path)
    run_dir = tmp_path / "orch-mismatch"
    _init_host_git_fixture(run_dir)
    adapter = _RecordingAdapter(spec)

    # Pre-commit FINALIZED on epoch 1 with a valid review dir, then tamper export_trunk to emit wrong bytes!
    with FreeCollabBoardService(
        run_dir / BOARD_DB_FILENAME,
        worker_ids=("w1", "w2", "w3"),
        run_id="TB4-R3-2.3-mismatch",
    ) as b:
        rt_init = _HostRealGitRuntime(
            run_dir=run_dir,
            run_id="TB4-R3-2.3-mismatch",
            spec=spec,
            adapter=adapter,
            board=b,
            board_rpc_dir=run_dir / "runtime" / "board-rpc",
        )
        b.configure_runtime_hooks(
            get_trunk_version_fn=rt_init.current_trunk_version,
            get_in_flight_writes_fn=rt_init.in_flight_trunk_writes,
            acquire_finalize_gate_fn=rt_init.acquire_finalize_gate,
            release_finalize_gate_fn=rt_init.release_finalize_gate,
            freeze_trunk_fn=lambda reason, ver: rt_init.freeze_trunk(reason, pinned_version=ver),
            prepare_review_view_fn=rt_init.prepare_review_view,
            verify_review_view_fn=rt_init.verify_review_view,
            require_review_ready=True,
        )
        b.declare_ready("w1")
        b.declare_ready("w2")
        b.declare_ready("w3")
        deliver_review(b, 1)
        b.finalize("w3", expected_epoch=1, summary="ok")

    class _TamperedExportGitRuntime(_HostRealGitRuntime):
        def export_trunk(self, dest_dir: Path, *, expected_version: str | None = None) -> Path:
            out = super().export_trunk(dest_dir, expected_version=expected_version)
            (out / "src" / "app.py").write_text("VERSION = 'CORRUPTED'\n", encoding="utf-8")
            return out

    monkeypatch.setattr(orch_mod, "GitRuntime", _TamperedExportGitRuntime)

    cfg = RunConfig(
        run_id="TB4-R3-2.3-mismatch",
        task_dir=spec.task_dir,
        run_dir=run_dir,
        arm=Arm.GIT,
        provider=_dummy_provider(),
        mode=RunMode.FREE_COLLAB,
        workers_count=3,
        wall_timeout_sec=30,
        skip_verifier=False,
        resume=True,
        transport_factory=lambda _wid: (_ for _ in ()).throw(AssertionError("LLM must not run")),
    )
    res = MultiWorkerOrchestrator(cfg, adapter=adapter).run()
    assert res.run_state.status == RunStatus.FAILED
    assert res.run_state.pause_reason == PauseReason.WORKSPACE_ERROR
    assert len(adapter.verify_calls) == 0  # Grading REFUSED!
    assert any(w.code == "export_manifest_mismatch" for w in res.warnings)

    mismatch_file = run_dir / VERIFIER_DIRNAME / "export_manifest_mismatch.json"
    assert mismatch_file.is_file()
    mismatch_data = json.loads(mismatch_file.read_text(encoding="utf-8"))
    assert mismatch_data["epoch"] == 1
    assert any(d["path"] == "src/app.py" and d["diff"] == "changed" for d in mismatch_data["diffs"])

    with FreeCollabBoardService(run_dir / BOARD_DB_FILENAME) as b_chk:
        ep1 = b_chk.get_acceptance_epoch(1)
        assert ep1 is not None and ep1.export_state == "manifest_mismatch"


# ---------------------------------------------------------------------------
# T-15 & T-16: Verifier crash during VERIFYING with accurate unpublished draft
# collection, successor reassignment + review prep, and all-isolated stop
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_t15_verifier_crash_during_verifying_collects_drafts_and_reassigns_successor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arm: Arm
) -> None:
    spec = _make_dummy_spec(tmp_path)
    run_dir = tmp_path / f"orch-t15-{arm}"
    adapter = _RecordingAdapter(spec)
    runtime_holder: list[Any] = []
    w3_killed = threading.Event()
    w2_saw_peer_isolated_notice = {"flag": False}
    w2_saw_epoch2_review_dir = {"flag": False}

    def _on_bash(wid: str, cmd: str) -> dict[str, Any] | None:
        rt = runtime_holder[0]
        if cmd == "__CREATE_W3_UNPUBLISHED_DRAFTS__":
            if arm == Arm.GIT:
                wt3 = rt.worktrees_root / "w3"
                # 1 uncommitted file + 1 locally committed (unpushed) file!
                (wt3 / "uncommitted.txt").write_text("dirty\n", encoding="utf-8")
                (wt3 / "unpushed.py").write_text("LOCAL = 1\n", encoding="utf-8")
                env = _worker_git_env("w3")
                _run_host_git(["add", "unpushed.py"], cwd=wt3, env=env)
                _run_host_git(["commit", "--quiet", "-m", "local unpushed"], cwd=wt3, env=env)
            else:
                _pf_write_draft(rt._stores["w3"], "w3", "draft_a.py", b"A = 1\n")
                _pf_write_draft(rt._stores["w3"], "w3", "draft_b.py", b"B = 2\n")
            return {"exit_code": 0, "output": "drafts created\n", "bytes": 14, "truncated": False, "duration_ms": 1}
        if cmd == "__KILL_W3_CONTAINER__":
            rt.host_handles["w3"].alive = False
            w3_killed.set()
            return {"exit_code": 137, "output": "killed\n", "bytes": 7, "truncated": False, "duration_ms": 1}
        return None

    def _make_runtime(**kwargs: Any) -> Any:
        rt = (
            _HostRealGitRuntime(on_bash=_on_bash, **kwargs)
            if arm == Arm.GIT
            else _HostRealPFRuntime(on_bash=_on_bash, **kwargs)
        )
        runtime_holder.append(rt)
        return rt

    monkeypatch.setattr(orch_mod, "GitRuntime" if arm == Arm.GIT else "PFRuntime", _make_runtime)

    turns = {"w1": 0, "w2": 0, "w3": 0}
    w1_ready_done = threading.Event()
    w2_ready_done = threading.Event()

    def _transport_factory(wid: str) -> Any:
        def _transport(
            provider: Provider,
            session_id: str,
            body: str,
            observed: dict[str, Any],
            **_kw: Any,
        ) -> dict[str, Any]:
            _ = provider, session_id
            observed["done"] = True
            observed["usage"] = _usage()
            messages = list(json.loads(body).get("messages") or [])
            turns[wid] += 1
            step = turns[wid]
            if wid == "w1":
                if step == 1:
                    return _tool_call_msg("w1-1", "bash", {"command": 'board ready -m "w1 ready"'})
                return _text_msg("w1 parked")
            if wid == "w2":
                if step == 1:
                    # Wait until w1 is ready so w2 has strictly higher `ready_seq` than w1 -> deterministic successor!
                    rt = runtime_holder[0]
                    for _ in range(100):
                        m1 = rt.board.get_member("w1")
                        if m1 is not None and m1.state == MemberLogicalState.READY:
                            w1_ready_done.set()
                            break
                        time.sleep(0.02)
                    return _tool_call_msg("w2-1", "bash", {"command": 'board ready -m "w2 ready"'})
                # Woken as successor verifier (epoch 2) with w3 isolation notice + review_dir!
                last_user = "\n".join(m["content"] for m in messages if m.get("role") == "user")
                assert "Read-only review:" in messages[-1]["content"]
                if "Peer w3 was isolated" in last_user and "unpublished drafts: 2" in last_user:
                    w2_saw_peer_isolated_notice["flag"] = True
                if f"{CONTAINER_REVIEW_DIR}/epoch-2" in last_user:
                    w2_saw_epoch2_review_dir["flag"] = True
                return _tool_call_msg(
                    f"w2-{step}", "bash", {"command": 'board finalize --epoch 2 -m "successor verified"'}
                )
            # w3: creates 2 unpublished drafts, becomes verifier (epoch 1), then container dies!
            if step == 1:
                return _tool_call_msg("w3-1", "bash", {"command": "__CREATE_W3_UNPUBLISHED_DRAFTS__"})
            if step == 2:
                rt = runtime_holder[0]
                for _ in range(100):
                    if sum(1 for m in rt.board.list_members() if m.state == MemberLogicalState.READY) >= 2:
                        w2_ready_done.set()
                        break
                    time.sleep(0.02)
                return _tool_call_msg("w3-2", "bash", {"command": 'board ready -m "w3 ready"'})
            return _tool_call_msg("w3-3", "bash", {"command": "__KILL_W3_CONTAINER__"})

        return _transport

    cfg = RunConfig(
        run_id=f"TB4-R3-2.3-t15-{arm}",
        task_dir=spec.task_dir,
        run_dir=run_dir,
        arm=arm,
        provider=_dummy_provider(),
        mode=RunMode.FREE_COLLAB,
        workers_count=3,
        wall_timeout_sec=30,
        skip_verifier=False,
        transport_factory=_transport_factory,
        watchdog_interval_sec=0.05,
        shutdown_grace_sec=3.0,
    )
    res = MultiWorkerOrchestrator(cfg, adapter=adapter).run()
    assert res.run_state.status == RunStatus.COMPLETED
    assert res.run_state.degraded is True
    assert "w3" in res.run_state.isolated_workers
    assert res.run_state.available_workers_count == 2
    assert w2_saw_peer_isolated_notice["flag"] is True
    assert w2_saw_epoch2_review_dir["flag"] is True
    assert len(adapter.verify_calls) == 1

    with FreeCollabBoardService(run_dir / BOARD_DB_FILENAME) as b_chk:
        m3 = b_chk.get_member("w3")
        assert m3 is not None and m3.state == MemberLogicalState.ISOLATED
        assert m3.unpublished_draft_count == 2
        ev_iso = [e for e in b_chk.list_events() if e.action == "member_isolated"]
        assert len(ev_iso) == 1
        preview = ev_iso[0].parsed_detail().get("unpublished_draft_preview")
        if arm == Arm.GIT:
            assert set(preview) == {"uncommitted.txt", "unpushed.py"}
        else:
            assert set(preview) == {"draft_a.py", "draft_b.py"}
        ep1 = b_chk.get_acceptance_epoch(1)
        ep2 = b_chk.get_acceptance_epoch(2)
        assert ep1 is not None and ep1.status == "revoked" and ep1.revoked_reason == "verifier_isolated"
        assert ep2 is not None and ep2.status == "finalized" and ep2.verifier_id == "w2"
        assert ep2.available_members == ("w1", "w2")
        assert ep2.export_state == "verified"
        assert ep2.export_manifest_digest == ep2.review_manifest_digest


def test_t16_all_members_crash_during_running_and_verifying_stops_without_finalize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _make_dummy_spec(tmp_path)
    run_dir = tmp_path / "orch-t16"
    adapter = _RecordingAdapter(spec)
    runtime_holder: list[Any] = []

    def _on_bash(wid: str, cmd: str) -> dict[str, Any] | None:
        if cmd == "__DIE__":
            runtime_holder[0].host_handles[wid].alive = False
            return {"exit_code": 137, "output": "oom\n", "bytes": 4, "truncated": False, "duration_ms": 1}
        return None

    def _make_runtime(**kwargs: Any) -> Any:
        rt = _HostRealGitRuntime(on_bash=_on_bash, **kwargs)
        runtime_holder.append(rt)
        return rt

    monkeypatch.setattr(orch_mod, "GitRuntime", _make_runtime)

    turns = {"w1": 0, "w2": 0, "w3": 0}

    def _transport_factory(wid: str) -> Any:
        def _transport(
            provider: Provider,
            session_id: str,
            body: str,
            observed: dict[str, Any],
            **_kw: Any,
        ) -> dict[str, Any]:
            _ = provider, session_id, body
            observed["done"] = True
            observed["usage"] = _usage()
            turns[wid] += 1
            step = turns[wid]
            if wid == "w1":
                return _tool_call_msg("w1-1", "bash", {"command": "__DIE__"})
            if wid == "w2":
                if step == 1:
                    # Wait for w1 to isolate first, then become READY.
                    rt = runtime_holder[0]
                    for _ in range(100):
                        m1 = rt.board.get_member("w1")
                        if m1 is not None and m1.state == MemberLogicalState.ISOLATED:
                            break
                        time.sleep(0.02)
                    return _tool_call_msg("w2-1", "bash", {"command": 'board ready -m "w2 ready"'})
                # Reassigned as sole surviving verifier -> crashes during VERIFYING!
                return _tool_call_msg(f"w2-{step}", "bash", {"command": "__DIE__"})
            # w3: becomes verifier for surviving {w2, w3}, then dies during VERIFYING!
            if step == 1:
                rt = runtime_holder[0]
                for _ in range(100):
                    m1 = rt.board.get_member("w1")
                    m2 = rt.board.get_member("w2")
                    if (
                        m1 is not None
                        and m1.state == MemberLogicalState.ISOLATED
                        and m2 is not None
                        and m2.state == MemberLogicalState.READY
                    ):
                        break
                    time.sleep(0.02)
                return _tool_call_msg("w3-1", "bash", {"command": 'board ready -m "w3 ready"'})
            return _tool_call_msg("w3-2", "bash", {"command": "__DIE__"})

        return _transport

    cfg = RunConfig(
        run_id="TB4-R3-2.3-t16",
        task_dir=spec.task_dir,
        run_dir=run_dir,
        arm=Arm.GIT,
        provider=_dummy_provider(),
        mode=RunMode.FREE_COLLAB,
        workers_count=3,
        wall_timeout_sec=30,
        skip_verifier=False,
        transport_factory=_transport_factory,
        watchdog_interval_sec=0.05,
        shutdown_grace_sec=3.0,
    )
    res = MultiWorkerOrchestrator(cfg, adapter=adapter).run()
    assert res.run_state.status == RunStatus.FAILED
    assert res.run_state.pause_reason == PauseReason.WORKER_ISOLATED
    assert len(adapter.verify_calls) == 0
    assert runtime_holder[0].is_trunk_frozen is True

    with FreeCollabBoardService(run_dir / BOARD_DB_FILENAME) as b_chk:
        assert b_chk.is_finalized() is False
        assert b_chk.summary().members_isolated == 3


# ---------------------------------------------------------------------------
# Real Docker container verification: RO review snapshot mount + zero PF shared
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_docker_image(PYTHONLESS_IMAGE), reason=f"Docker image {PYTHONLESS_IMAGE} unavailable")
def test_real_container_readonly_review_mount_and_no_pf_shared(tmp_path: Path) -> None:
    """Verify inside a real Docker container:
    1. `/e2e_workspace/review/epoch-1` is readable and matches trunk bytes verbatim.
    2. Attempting to write inside `/e2e_workspace/review/epoch-1` fails with Read-only file system.
    3. `/e2e_workspace/shared` is absent in free-collab mode.
    """
    spec = _make_dummy_spec(tmp_path)
    run_dir = tmp_path / "docker-review-ro"
    _init_host_pf_fixture(run_dir)
    board = FreeCollabBoardService(
        run_dir / BOARD_DB_FILENAME,
        worker_ids=("w1", "w2", "w3"),
        run_id="TB4-R3-2.3-docker-ro",
    )
    rt = PFRuntime(
        run_dir=run_dir,
        run_id="TB4-R3-2.3-docker-ro",
        spec=spec,
        adapter=HarborAdapter(),
        board=board,
        board_rpc_dir=run_dir / "runtime" / "board-rpc",
    )
    try:
        rdir, digest = rt.prepare_review_view(1, "pub:1")
        assert rdir == f"{CONTAINER_REVIEW_DIR}/epoch-1"
        assert digest.startswith("sha256:")

        cmd = [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{rt.review_root_dir}:{CONTAINER_REVIEW_DIR}:ro",
            PYTHONLESS_IMAGE,
            "sh",
            "-c",
            (
                f"cat {rdir}/src/app.py && "
                f"test -x {rdir}/run.sh && "
                f"test -L {rdir}/latest.py && "
                f"if touch {rdir}/mutate_attempt 2>/dev/null; then echo WRITABLE_FAIL; exit 1; else echo RO_OK; fi && "
                f"if [ -e {PF_SHARED_DIR} ]; then echo SHARED_PRESENT_FAIL; exit 1; else echo NO_SHARED_OK; fi"
            ),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30.0)
        assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
        assert "VERSION = 'V1'" in proc.stdout
        assert "RO_OK" in proc.stdout
        assert "NO_SHARED_OK" in proc.stdout
    finally:
        board.close()


# ---------------------------------------------------------------------------
# Unit tests for InFlightWriteTracker & stale review view discard
# ---------------------------------------------------------------------------


def test_inflight_write_tracker_gate_and_stale_review_discard(tmp_path: Path) -> None:
    tracker = InFlightWriteTracker()
    op1, err1 = tracker.begin_write("w1", "push")
    assert op1 is not None and err1 == ""
    gate_blocked = tracker.acquire_finalize_gate(lambda: "sha1")
    assert gate_blocked.acquired is False
    assert [w["worker_id"] for w in gate_blocked.active_writers] == ["w1"]

    assert tracker.end_write(op1) is True
    gate_ok = tracker.acquire_finalize_gate(lambda: "sha1")
    assert gate_ok.acquired is True and gate_ok.trunk_version == "sha1"

    # While finalize gate is pending, new write is immediately rejected.
    op2, err2 = tracker.begin_write("w2", "push")
    assert op2 is None and err2 == "board_finalize_in_progress"

    tracker.release_finalize_gate()
    op3, err3 = tracker.begin_write("w2", "push")
    assert op3 is not None and err3 == ""
    assert tracker.end_write(op3) is True

    # Stale review view discard: revoke epoch while `prepare_review_view_fn` is running!
    run_dir = tmp_path / "stale-prep"
    board = FreeCollabBoardService(
        run_dir / BOARD_DB_FILENAME,
        worker_ids=("w1", "w2", "w3"),
        run_id="TB4-R3-2.3-stale-prep",
    )
    discarded: list[int] = []
    prep_entered = threading.Event()
    allow_prep_finish = threading.Event()

    def _slow_prepare(epoch: int, trunk: str) -> tuple[str, str]:
        _ = trunk
        prep_entered.set()
        assert allow_prep_finish.wait(timeout=5.0)
        return f"{CONTAINER_REVIEW_DIR}/epoch-{epoch}", "sha256:stale"

    board.configure_runtime_hooks(
        get_trunk_version_fn=lambda: "pub:1",
        prepare_review_view_fn=_slow_prepare,
        discard_review_view_fn=lambda ep: discarded.append(ep),
        require_review_ready=True,
    )
    try:
        board.declare_ready("w1")
        board.declare_ready("w2")
        r3_holder: list[dict[str, Any]] = []

        def _w3_ready() -> None:
            r3_holder.append(board.declare_ready("w3"))

        t = threading.Thread(target=_w3_ready)
        t.start()
        assert prep_entered.wait(timeout=5.0)

        # Peer w1 publishes while w3's review view is being materialized -> revokes epoch 1!
        pub_res = board.record_trunk_publish("w1", "pub:2", summary="race during review prep")
        assert pub_res["revoked_epoch"] == 1
        allow_prep_finish.set()
        t.join(timeout=10.0)

        assert discarded == [1]
        assert r3_holder[0]["revoked_during_review_prep"] is True
        assert r3_holder[0]["review_ready"] is False
        ep1 = board.get_acceptance_epoch(1)
        assert ep1 is not None and ep1.status == "revoked" and ep1.review_ready is False
    finally:
        board.close()


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_t21_pre_prompt_rejection_v7_revocation_and_post_finalized_crash_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arm: Arm
) -> None:
    """Explicitly cover:
    1. `board finalize` rejected with `review_delivery_pending` when `review_ready=1` but `prompt_persisted=0`.
    2. Peer publishing V7 while w3 holds epoch 1 (V6) immediately revokes epoch 1 without freezing trunk.
    3. Crash right after `FINALIZED` committed (`export_state='pending'`, zero `trunk-export` / `verification.json`)
       -> `--resume` freezes trunk, starts 0 workers, exports locked version byte-for-byte, and marks `verified`.
    """
    spec = _make_dummy_spec(tmp_path)
    run_dir = tmp_path / f"crash-after-finalized-{arm}"
    adapter = _RecordingAdapter(spec)

    if arm == Arm.GIT:
        bare_dir, _, worktrees, _ = _init_host_git_fixture(run_dir)
    else:
        store_db, _, _ = _init_host_pf_fixture(run_dir)

    with FreeCollabBoardService(
        run_dir / BOARD_DB_FILENAME,
        worker_ids=("w1", "w2", "w3"),
        run_id=f"TB4-R3-2.3-crash-{arm}",
    ) as b:
        rt: Any = (
            _HostRealGitRuntime(
                run_dir=run_dir,
                run_id=f"TB4-R3-2.3-crash-{arm}",
                spec=spec,
                adapter=adapter,
                board=b,
                board_rpc_dir=run_dir / "runtime" / "board-rpc",
            )
            if arm == Arm.GIT
            else _HostRealPFRuntime(
                run_dir=run_dir,
                run_id=f"TB4-R3-2.3-crash-{arm}",
                spec=spec,
                adapter=adapter,
                board=b,
                board_rpc_dir=run_dir / "runtime" / "board-rpc",
            )
        )
        rt.prepare(("w1", "w2", "w3"))
        b.configure_runtime_hooks(
            get_trunk_version_fn=rt.current_trunk_version,
            get_in_flight_writes_fn=rt.in_flight_trunk_writes,
            acquire_finalize_gate_fn=rt.acquire_finalize_gate,
            release_finalize_gate_fn=rt.release_finalize_gate,
            freeze_trunk_fn=lambda reason, ver: rt.freeze_trunk(reason, pinned_version=ver),
            unfreeze_trunk_fn=rt.unfreeze_trunk,
            prepare_review_view_fn=rt.prepare_review_view,
            discard_review_view_fn=rt.discard_review_view,
            verify_review_view_fn=rt.verify_review_view,
            require_review_ready=True,
        )
        try:
            # Publish V6 and converge to epoch 1 on V6.
            if arm == Arm.GIT:
                assert rt._rpc_server is not None
                assert _git_commit_and_push_via_rpc(
                    rt._rpc_server, "w1", worktrees["w1"], "src/app.py", "VERSION = 'V6'\n", "V6"
                ).exit_code == 0
            else:
                _pf_write_draft(rt._stores["w1"], "w1", "src/app.py", b"VERSION = 'V6'\n")
                assert _pf_publish_via_dispatcher(rt.dispatchers["w1"], "w1", "V6").exit_code == 0
            v6 = rt.current_trunk_version()

            b.declare_ready("w1")
            b.declare_ready("w2")
            r3 = b.declare_ready("w3")
            assert r3["acceptance_epoch"] == 1 and r3["review_ready"] is True

            # 1. `prompt_persisted=0` -> MUST reject finalize without revoking epoch 1 or freezing!
            pre_prompt = dispatch_board_cli(b, ["finalize", "--epoch", "1", "--json"], worker_id="w3")
            assert pre_prompt.exit_code == 1
            assert json.loads(pre_prompt.stdout)["error_code"] == "review_delivery_pending"
            assert b.get_acceptance_epoch(1).status == "active"  # type: ignore[union-attr]
            assert rt.is_trunk_frozen is False

            # 2. Peer w1 publishes V7 -> immediately revokes epoch 1; finalize --epoch 1 rejected!
            if arm == Arm.GIT:
                assert rt._rpc_server is not None
                assert _git_commit_and_push_via_rpc(
                    rt._rpc_server, "w1", worktrees["w1"], "src/app.py", "VERSION = 'V7'\n", "V7"
                ).exit_code == 0
            else:
                _pf_write_draft(rt._stores["w1"], "w1", "src/app.py", b"VERSION = 'V7'\n")
                assert _pf_publish_via_dispatcher(rt.dispatchers["w1"], "w1", "V7").exit_code == 0
            v7 = rt.current_trunk_version()
            assert v7 != v6
            assert b.get_acceptance_epoch(1).status == "revoked"  # type: ignore[union-attr]
            revoked_try = dispatch_board_cli(b, ["finalize", "--epoch", "1", "--json"], worker_id="w3")
            assert revoked_try.exit_code == 1
            assert rt.is_trunk_frozen is False

            # Re-ready on V7 -> epoch 2 -> commit FINALIZED then simulate crash BEFORE export!
            b.declare_ready("w1")
            r3_v7 = b.declare_ready("w3")
            assert r3_v7["acceptance_epoch"] == 2 and r3_v7["bound_trunk_version"] == v7
            deliver_review(b, 2)
            fin_ok = dispatch_board_cli(b, ["finalize", "--epoch", "2", "-m", "V7 ok", "--json"], worker_id="w3")
            assert fin_ok.exit_code == 0
            ep2 = b.get_acceptance_epoch(2)
            assert ep2 is not None and ep2.export_state == "pending"
        finally:
            rt.close()

    assert not (run_dir / VERIFIER_DIRNAME / "trunk-export").exists()
    assert not (run_dir / VERIFIER_DIRNAME / "verification.json").exists()

    # 3. `--resume` after crash must launch 0 workers, export exact V7, verify manifest & grade ONCE!
    monkeypatch.setattr(
        orch_mod,
        "GitRuntime" if arm == Arm.GIT else "PFRuntime",
        _HostRealGitRuntime if arm == Arm.GIT else _HostRealPFRuntime,
    )
    cfg = RunConfig(
        run_id=f"TB4-R3-2.3-crash-{arm}",
        task_dir=spec.task_dir,
        run_dir=run_dir,
        arm=arm,
        provider=_dummy_provider(),
        mode=RunMode.FREE_COLLAB,
        workers_count=3,
        wall_timeout_sec=30,
        skip_verifier=False,
        resume=True,
        transport_factory=lambda _wid: (_ for _ in ()).throw(AssertionError("LLM must not run")),
    )
    res = MultiWorkerOrchestrator(cfg, adapter=adapter).run()
    assert res.run_state.status == RunStatus.COMPLETED
    assert len(adapter.verify_calls) == 1
    export_dir = run_dir / VERIFIER_DIRNAME / "trunk-export"
    assert (export_dir / "src" / "app.py").read_text(encoding="utf-8") == "VERSION = 'V7'\n"
    assert diff_workspace_manifests(run_dir / "runtime" / "review" / "epoch-2", export_dir) == []
    with FreeCollabBoardService(run_dir / BOARD_DB_FILENAME) as b_chk:
        ep2_after = b_chk.get_acceptance_epoch(2)
        assert ep2_after is not None
        assert ep2_after.export_state == "verified"
        assert ep2_after.export_manifest_digest == ep2_after.review_manifest_digest

