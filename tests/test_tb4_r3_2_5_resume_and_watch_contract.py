"""TB4-R3-2.5 verification suite: session resume, degraded survival, post-FINALIZED crash
recovery, legacy v1 archive copy resume, DEF-3/DEF-6/DEF-8/DEF-9, and real Docker + FUSE
stop/resume + swe-milestone-watch read-only verification.

Covers NOTE-531 §3.6, §3.7, §5 (T-17, T-18, T-23), and §6.2 (DEF-3, DEF-6, DEF-8, DEF-9):
- T-17a: HOLD (usage_limit) & CAP_REACHED (wall_timeout) stop/resume across Git & PF arms:
         preserves private drafts, trunk, board notes/state, READY parking (0 LLM calls),
         ISOLATED exclusion (0 container restart), DEF-9 WorkerStatus.PAUSED, WAL truncation,
         and warn-only drift tolerance (tampered state_checksum / git_commit_short / model).
- T-17b: VERIFYING resume reconciliation across all 4 branches:
         (1) valid epoch + missing review dir -> preserved & rebuilt atomically;
         (2) trunk version drift -> revoked + verifier_revoked notice + READY peers stay parked;
         (3) unavailable/isolated verifier -> revoked + deterministic successor + review view;
         (4) all members isolated -> 0 container launches + frozen trunk + FAILED(worker_isolated).
- T-23: Post-FINALIZED crash recovery across all 4 boundaries (pending / dirty exporting /
        exported-with-verification-json / verified + wrong-epoch/step rejection) on Git & PF.
- DEF-9: Single-agent external pauses (`wall_timeout`, `operator_stop`, `token_fuse`) emit
         `WorkerStatus.PAUSED` (never `WorkerStatus.WAITING`), while `usage_limit` stays `HOLD`.
- Legacy v1 archive copy resume & swe-watch replay: copies real frozen TB4-R2-3.2 archive(s)
  to `tmp_path`, confirms source untouched, confirms `swe-watch` zero `schema_drift`, and
  confirms `--resume` with conflicting `--mode free-collab` stays `pf.board.v1` non-destructively.
- Real Docker + FUSE end-to-end stop/degraded/resume + `swe-watch` replay on Git & PF arms
  (verifying `tb4-r3-` container prefix, zero orphan containers/mounts, byte-for-byte export,
  and zero `schema_drift` / zero false alerts from `swe-milestone-watch`).
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import shlex
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import pf_runner.orchestrator as orch_mod
from pf_core.cli import PFCliDispatcher
from pf_core.contracts import STORE_DB_FILENAME, RpcRequestFrame
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_core.view import View
from pf_plugins.harbor.adapter import HarborAdapter
from pf_plugins.harbor.docker import ImageRuntimeInfo
from pf_plugins.harbor.results import VerificationResult
from pf_runner.board import (
    FreeCollabBoardService,
    dispatch_board_cli,
    resolve_board_protocol_for_resume,
)
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    PF_STATE_DIRNAME,
    RUN_STATE_FILENAME,
    SESSION_DB_FILENAME,
    VERIFIER_DIRNAME,
    WORKERS_DIRNAME,
    Arm,
    BoardGlobalPhase,
    BoardProtocol,
    MemberLogicalState,
    PauseReason,
    RunMode,
    RunStatus,
    WorkerStatus,
)
from pf_runner.git_runtime import (
    GIT_SHIM_MARKER,
    GitRpcServer,
    GitRuntime,
    _run_host_git,
    _worker_git_env,
)
from pf_runner.host_provider import GoUsageLimitError, Provider
from pf_runner.orchestrator import (
    RUN_CONFIG_FILENAME,
    MultiWorkerOrchestrator,
    RunConfig,
)
from pf_runner.pf_runtime import PFRuntime, _LockedDispatcher
from pf_runner.single_agent import SingleAgentConfig, _SingleAgentRunner
from pf_runner.trunk_gate import diff_workspace_manifests
from tests.review_helpers import deliver_review

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[1]
WATCH_REPO = REPO_ROOT.parent / "swe-milestone-watch"
LEGACY_GIT_ARCHIVE = REPO_ROOT / "runs" / "TB4-R2-3.2-Git-010"
LEGACY_PF_ARCHIVE = REPO_ROOT / "runs" / "TB4-R2-3.2-PF-010"
PYTHONLESS_IMAGE = "swe-milestone-preflight/busybox:1.37.0"


def _has_docker_image(image: str) -> bool:
    if shutil.which("docker") is None:
        return False
    proc = subprocess.run(["docker", "image", "inspect", image], capture_output=True, check=False)
    return proc.returncode == 0


def _has_fuse_support() -> bool:
    if shutil.which("fusermount3") is None:
        return False
    if not Path("/dev/fuse").exists():
        return False
    fuse_conf = Path("/etc/fuse.conf")
    if fuse_conf.is_file():
        txt = fuse_conf.read_text(encoding="utf-8", errors="ignore")
        return any(line.strip() == "user_allow_other" for line in txt.splitlines())
    return False


def _load_swe_watch_modules() -> tuple[Any, Any, Any]:
    """Import `contracts`, `probes`, `swe_watch` from sibling `~/codes/swe-milestone-watch` cleanly."""
    assert WATCH_REPO.is_dir(), f"swe-milestone-watch repo missing at {WATCH_REPO}"
    watch_str = str(WATCH_REPO)
    added = False
    if watch_str not in sys.path:
        sys.path.insert(0, watch_str)
        added = True
    saved = {k: sys.modules.get(k) for k in ("contracts", "probes", "swe_watch", "wake")}
    try:
        for k in ("swe_watch", "probes", "wake", "contracts"):
            sys.modules.pop(k, None)

        def _load(name: str, path: Path) -> Any:
            spec = importlib.util.spec_from_file_location(name, path)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
            return mod

        c_mod = _load("contracts", WATCH_REPO / "contracts.py")
        p_mod = _load("probes", WATCH_REPO / "probes.py")
        _load("wake", WATCH_REPO / "wake.py")
        w_mod = _load("swe_watch", WATCH_REPO / "swe_watch.py")
        return c_mod, p_mod, w_mod
    finally:
        for k, old in saved.items():
            if old is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = old
        if added:
            with contextlib.suppress(ValueError):
                sys.path.remove(watch_str)


def _make_dummy_spec(tmp_path: Path, slug: str = "tb4-r3-25-fixture") -> Any:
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
        environment=SimpleNamespace(env={}, cpus=1, memory_mb=512, storage_mb=1024, gpus=0),
    )


def _dummy_provider(model: str = "mock-model", provider: str = "mock") -> Provider:
    return Provider(
        provider=provider,
        model=model,
        endpoint="http://127.0.0.1:9/v1/chat/completions",
        api_key_env="MOCK_KEY",
        protocol="chat_completions",
        token_fuse=10_000_000,
        allow_insecure_local=True,
    )


def _seed_source_tree(root: Path, files: dict[str, str]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    return root


class _StubHarborAdapter(HarborAdapter):
    """Harbor adapter stub with deterministic seed extraction & verifier recording."""

    def __init__(self, spec: Any, seed_dir: Path, *, reward: float = 1.0, image: str = "stub-agent:test") -> None:
        super().__init__(docker_bin="docker")
        self.spec = spec
        self.seed_dir = seed_dir
        self.reward = reward
        self.image = image
        self.verify_calls: list[Path] = []

    def load_task(self, _task_dir: Path) -> Any:
        return self.spec

    def build_agent_image(self, _spec: Any) -> str:
        return self.image

    def ensure_agent_image(self, _spec: Any, **_kwargs: Any) -> str:
        return self.image

    def inspect_agent_runtime(self, image: str, workdir: str = "/app", *, refresh: bool = False) -> ImageRuntimeInfo:
        _ = refresh
        if image == PYTHONLESS_IMAGE:
            return super().inspect_agent_runtime(image, workdir=workdir)
        return ImageRuntimeInfo(
            image=image,
            workdir=workdir,
            user_spec="0:0",
            uid=0,
            gid=0,
            username="root",
        )

    def extract_seed_workspace(self, spec: Any, dest_dir: Path, *, image: str | None = None, **_kwargs: Any) -> Any:
        dest_dir.mkdir(parents=True, exist_ok=True)
        for src in self.seed_dir.rglob("*"):
            rel = src.relative_to(self.seed_dir)
            dst = dest_dir / rel
            if src.is_dir():
                dst.mkdir(parents=True, exist_ok=True)
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        return SimpleNamespace(
            image=image or self.image,
            workdir=getattr(spec, "workdir", "/app"),
            dest_dir=dest_dir,
            runtime_info=SimpleNamespace(user="0:0", uid=0, gid=0, env={}),
            extracted_entries=len(list(self.seed_dir.rglob("*"))),
            skipped_protected_relpaths=(),
            anti_cheat_mounts=(),
        )

    def verify_workspace(self, _spec: Any, workspace_dir: Path, **kwargs: Any) -> VerificationResult:
        self.verify_calls.append(workspace_dir)
        log_dir = kwargs.get("log_dir")
        if log_dir is not None:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
        return VerificationResult(
            reward=self.reward,
            verified=True,
            exit_code=0,
            timed_out=False,
            ctrf_passed=1,
            ctrf_failed=0,
            ctrf_skipped=0,
            ctrf_pending=0,
            ctrf_other=0,
            ctrf_total=1,
            ctrf_tests=(),
            reward_details={"reward": self.reward},
            reward_source="stub",
            duration_ms=5,
            artifacts_extracted=(),
            log_dir=Path(log_dir) if log_dir else None,
        )


def _tool_call_msg(call_id: str, cmd: str) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": "bash", "arguments": json.dumps({"command": cmd})},
            }
        ],
    }


def _git_commit_and_push_via_rpc(
    rpc_server: GitRpcServer,
    worker_id: str,
    wt_dir: Path,
    relpath: str,
    content: str,
    commit_msg: str,
) -> Any:
    env = _worker_git_env(worker_id)
    _run_host_git(["pull", "--no-edit", "origin", "main"], cwd=wt_dir, env=env, check=False)
    target = wt_dir / relpath
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    _run_host_git(["add", relpath], cwd=wt_dir, env=env)
    _run_host_git(["commit", "-m", commit_msg], cwd=wt_dir, env=env)
    return rpc_server._execute_git(
        RpcRequestFrame(
            argv=(GIT_SHIM_MARKER, "push", "origin", "HEAD:main"),
            cwd="/app",
            session_id=worker_id,
            worker_id=worker_id,
        )
    )


def _pf_write_draft(store: Store, session_id: str, relpath: str, data: bytes) -> None:
    view = View(store, session_id)
    try:
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, pid=100)
    except FileNotFoundError:
        fh = view.create(relpath, 0o100644, pid=100)
    view.write(fh, data, 0, pid=100)
    view.release(fh)


def _pf_read_file(store: Store, session_id: str, relpath: str) -> bytes:
    view = View(store, session_id)
    fh = view.open(relpath, os.O_RDONLY, pid=100)
    try:
        return view.read(fh, 65536, 0, pid=100)
    finally:
        view.release(fh)


def _pf_publish_via_dispatcher(dispatcher: _LockedDispatcher, session_id: str, message: str) -> Any:
    return dispatcher.dispatch_request(
        RpcRequestFrame(
            argv=("publish", "-m", message),
            cwd="/app",
            session_id=session_id,
            worker_id=session_id,
        )
    )


@dataclass
class _HostWorkerWorkspace:
    """In-process bash executor backed by real GitRpcServer / real PF Store + real FreeCollabBoardService."""

    worker_id: str
    runtime: Any
    board: Any

    def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name != "bash":
            return {"exit_code": 1, "stdout": "", "stderr": f"unsupported tool {name}"}
        cmd = str(args.get("command") or "").strip()
        parts = shlex.split(cmd)
        if not parts:
            return {"exit_code": 0, "stdout": "", "stderr": ""}
        if parts[0] == "board":
            res = dispatch_board_cli(self.board, parts[1:], worker_id=self.worker_id)
            return {"exit_code": res.exit_code, "stdout": res.stdout, "stderr": res.stderr}
        if parts[0] == "draft":
            # `draft <relpath> <content>` writes an UNPUBLISHED private draft to real worktree / PF view
            rel, content = parts[1], parts[2]
            if isinstance(self.runtime, _HostRealGitRuntime):
                p = self.runtime.worktrees_root / self.worker_id / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")
                return {"exit_code": 0, "stdout": f"drafted {rel}\n", "stderr": ""}
            store = self.runtime._stores[self.worker_id]
            _pf_write_draft(store, self.worker_id, rel, content.encode("utf-8"))
            return {"exit_code": 0, "stdout": f"drafted {rel}\n", "stderr": ""}
        if parts[0] == "publish":
            rel, content, msg = parts[1], parts[2], parts[3]
            if isinstance(self.runtime, _HostRealGitRuntime):
                assert self.runtime._rpc_server is not None
                wt = self.runtime.worktrees_root / self.worker_id
                resp = _git_commit_and_push_via_rpc(self.runtime._rpc_server, self.worker_id, wt, rel, content, msg)
                return {"exit_code": resp.exit_code, "stdout": resp.stdout, "stderr": resp.stderr}
            store = self.runtime._stores[self.worker_id]
            _pf_write_draft(store, self.worker_id, rel, content.encode("utf-8"))
            resp = _pf_publish_via_dispatcher(self.runtime.dispatchers[self.worker_id], self.worker_id, msg)
            return {"exit_code": resp.exit_code, "stdout": resp.stdout, "stderr": resp.stderr}
        return {"exit_code": 0, "stdout": f"ran: {cmd}\n", "stderr": ""}


class _HostWorkerHandle:
    def __init__(self, worker_id: str, workspace: _HostWorkerWorkspace, runtime: Any) -> None:
        self.worker_id = worker_id
        self.container_name = f"tb4-r3-host-{worker_id}"
        self.workspace = workspace
        self._runtime = runtime
        self.alive = True
        self._container_stopped = False

    def is_container_alive(self) -> bool:
        return self.alive

    def compaction_snapshot(self) -> str:
        return ""

    def workspace_prompt(self) -> str:
        return ""


class _HostRealGitRuntime(GitRuntime):
    """Real bare.git + real per-worker worktrees + real GitRpcServer + real review view (no Docker)."""

    started_workers_log: list[str] = []

    def prepare(self, worker_ids: Any) -> None:
        with self._lock:
            self._closed = False
            self._init_bare_and_worktrees_repo()
            self.review_root_dir.mkdir(parents=True, exist_ok=True)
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
            for wid in worker_ids:
                wt = self._ensure_worker_worktree(wid)
                self._rpc_server.register_worker(wid, wt)

    def start_worker(self, worker_id: str) -> Any:
        self.started_workers_log.append(worker_id)
        ws = _HostWorkerWorkspace(worker_id=worker_id, runtime=self, board=self.board)
        handle = _HostWorkerHandle(worker_id, ws, self)
        with self._lock:
            self._workers[worker_id] = handle  # type: ignore[assignment]
        return handle

    def set_worker_idle(self, worker_id: str, idle: bool) -> None:
        _ = (worker_id, idle)

    def stop_worker(self, worker_id: str, *, isolated: bool = False) -> None:
        _ = isolated
        with self._lock:
            h = self._workers.get(worker_id)
        if h is not None:
            h.alive = False  # type: ignore[attr-defined]
            h._container_stopped = True  # type: ignore[attr-defined]

    def stop_worker_containers(self, worker_ids: Any = None) -> None:
        with self._lock:
            targets = list(self._workers.keys()) if worker_ids is None else list(worker_ids)
        for wid in targets:
            self.stop_worker(wid)

    def close(self) -> None:
        self.freeze_trunk("runtime_closing")
        with self._lock:
            srv = self._rpc_server
            self._rpc_server = None
            self._workers.clear()
            self._closed = True
        if srv is not None:
            srv.close()


class _HostRealPFRuntime(PFRuntime):
    """Real PF Store + real _LockedDispatcher + real review view (no FUSE/Docker)."""

    started_workers_log: list[str] = []

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._store_lock = threading.RLock()
        self._stores: dict[str, Store] = {}
        self.dispatchers: dict[str, _LockedDispatcher] = {}

    def prepare(self, worker_ids: Any) -> None:
        with self._lock:
            self._closed = False
            self._init_store(worker_ids)
            self.review_root_dir.mkdir(parents=True, exist_ok=True)
            for wid in worker_ids:
                if wid not in self._stores:
                    self._stores[wid] = Store(self.store_db_path, host_task_policy=self._active_policy_path)
                store = self._stores[wid]
                inner = PFCliDispatcher(ValidationRunner(store, wid, "/app"))
                self.dispatchers[wid] = _LockedDispatcher(
                    inner,
                    lock=self._store_lock,
                    frozen_event=self._trunk_frozen,
                    freeze_reason_fn=lambda: self._freeze_reason,
                    worker_id=wid,
                    on_trunk_publish=self._on_trunk_publish,
                    write_tracker=self._write_tracker,
                    publish_order_lock=self._publish_order_lock,
                    on_trunk_writes_drained=self._on_trunk_writes_drained,
                    current_trunk_version_fn=self.current_trunk_version,
                )

    def start_worker(self, worker_id: str) -> Any:
        self.started_workers_log.append(worker_id)
        ws = _HostWorkerWorkspace(worker_id=worker_id, runtime=self, board=self.board)
        handle = _HostWorkerHandle(worker_id, ws, self)
        with self._lock:
            self._workers[worker_id] = handle  # type: ignore[assignment]
        return handle

    def set_worker_idle(self, worker_id: str, idle: bool) -> None:
        _ = (worker_id, idle)

    def stop_worker(self, worker_id: str, *, isolated: bool = False) -> None:
        _ = isolated
        with self._lock:
            h = self._workers.get(worker_id)
        if h is not None:
            h.alive = False  # type: ignore[attr-defined]
            h._container_stopped = True  # type: ignore[attr-defined]

    def stop_worker_containers(self, worker_ids: Any = None) -> None:
        with self._lock:
            targets = list(self._workers.keys()) if worker_ids is None else list(worker_ids)
        for wid in targets:
            self.stop_worker(wid)

    def close(self) -> None:
        self.freeze_trunk("runtime_closing")
        with self._lock:
            stores = list(self._stores.values())
            self._stores.clear()
            self.dispatchers.clear()
            self._workers.clear()
            self._closed = True
        for st in stores:
            with contextlib.suppress(Exception):
                st.close()


def _assert_wal_truncated(db_path: Path) -> None:
    assert db_path.is_file()
    wal = db_path.with_name(db_path.name + "-wal")
    assert (not wal.exists()) or wal.stat().st_size == 0, f"WAL not truncated: {wal} ({wal.stat().st_size} bytes)"


# ===========================================================================
# T-17a: HOLD (USAGE_LIMIT) + CAP_REACHED (WALL_TIMEOUT) -> Tamper -> --resume
# ===========================================================================


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
@pytest.mark.parametrize("stop_kind", ["usage_limit", "wall_timeout"])
def test_t17_hold_and_cap_reached_resume_preserves_ready_isolated_drafts_and_drift_warnings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arm: Arm,
    stop_kind: str,
) -> None:
    """T-17 + DEF-3 + DEF-9: Stop under HOLD/WALL_TIMEOUT, tamper checksum/commit/model, --resume."""
    seed = _seed_source_tree(tmp_path / "seed", {"src/app.py": "VERSION = 'V0'\n"})
    spec = _make_dummy_spec(tmp_path, slug=f"t17-{arm.value}-{stop_kind}")
    adapter = _StubHarborAdapter(spec, seed)
    run_dir = tmp_path / f"run-t17-{arm.value}-{stop_kind}"

    rt_cls = _HostRealGitRuntime if arm == Arm.GIT else _HostRealPFRuntime
    rt_cls.started_workers_log = []
    monkeypatch.setattr(orch_mod, "GitRuntime" if arm == Arm.GIT else "PFRuntime", rt_cls)

    w2_ready_ev = threading.Event()
    w1_drafted_ev = threading.Event()
    w3_isolated_ev = threading.Event()
    orch_holder: list[MultiWorkerOrchestrator] = []
    phase1_calls: dict[str, int] = {"w1": 0, "w2": 0, "w3": 0}

    def _phase1_transport(wid: str):
        def _send(_prov: Provider, _sid: str, _body: str, obs: dict[str, Any]) -> dict[str, Any]:
            phase1_calls[wid] += 1
            obs["http_status"] = 200
            obs["done"] = True
            obs["finish"] = "tool_calls"
            obs["usage"] = {"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100}

            if wid == "w2":
                if phase1_calls[wid] == 1:
                    return _tool_call_msg("w2-pub", "publish src/w2.py W2_OK 'w2 shipped'")
                if phase1_calls[wid] == 2:
                    w2_ready_ev.set()
                    return _tool_call_msg("w2-rdy", 'board ready -m "w2 done"')
                raise AssertionError("w2 must stay parked in READY")

            if wid == "w3":
                # Wait until w2 is ready, then simulate container kill -> ISOLATED.
                w2_ready_ev.wait(timeout=5.0)
                if orch_holder:
                    orch = orch_holder[0]
                    assert orch._runtime is not None
                    orch._handles["w3"].alive = False
                    w3_isolated_ev.set()
                return _tool_call_msg("w3-noop", "echo dying")

            # wid == "w1": write private draft + board note, then trigger HOLD or WALL_TIMEOUT!
            if phase1_calls[wid] == 1:
                return _tool_call_msg("w1-draft", "draft src/private_w1.txt KEEP_ME_W1")
            if phase1_calls[wid] == 2:
                w1_drafted_ev.set()
                return _tool_call_msg("w1-note", 'board note "w1 drafted private work"')

            w2_ready_ev.wait(timeout=5.0)
            w3_isolated_ev.wait(timeout=5.0)
            # Wait briefly until orchestrator isolates w3 on board.
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and orch_holder:
                b = orch_holder[0]._board
                if isinstance(b, FreeCollabBoardService):
                    m3 = b.get_member("w3")
                    m2 = b.get_member("w2")
                    if (
                        m3 is not None
                        and m3.state == MemberLogicalState.ISOLATED
                        and m2 is not None
                        and m2.state == MemberLogicalState.READY
                    ):
                        break
                time.sleep(0.02)

            if stop_kind == "usage_limit":
                raise GoUsageLimitError("quota exhausted for test")
            # Wait for short wall_timeout_sec to expire naturally!
            time.sleep(2.0)
            return _tool_call_msg("w1-late", "echo late")

        return _send

    cfg1 = RunConfig(
        run_id=f"TB4-R3-2.5-t17-{arm.value.upper()}-001",
        task_dir=spec.task_dir,
        run_dir=run_dir,
        arm=arm,
        provider=_dummy_provider(model="model-v1", provider="prov-v1"),
        mode=RunMode.FREE_COLLAB,
        workers_count=3,
        wall_timeout_sec=3 if stop_kind == "wall_timeout" else 30,
        skip_verifier=(stop_kind == "usage_limit"),
        watchdog_interval_sec=0.05,
        shutdown_grace_sec=5.0,
        transport_factory=_phase1_transport,
        wait=lambda _s: None,
    )
    orch1 = MultiWorkerOrchestrator(cfg1, adapter=adapter)
    orch_holder.append(orch1)
    res1 = orch1.run()

    # Verify stop status, DEF-9 WorkerStatus.PAUSED vs HOLD, logical_state & WAL truncation!
    if stop_kind == "usage_limit":
        assert res1.run_state.status == RunStatus.HOLD
        assert res1.run_state.pause_reason == PauseReason.USAGE_LIMIT
    else:
        assert res1.run_state.status == RunStatus.CAP_REACHED
        assert res1.run_state.pause_reason == PauseReason.WALL_TIMEOUT

    snaps1 = {w.worker_id: w for w in res1.run_state.workers}
    assert snaps1["w3"].status == WorkerStatus.ISOLATED
    assert snaps1["w3"].logical_state == "isolated"
    assert snaps1["w2"].logical_state == "ready"
    assert snaps1["w1"].logical_state == "working"
    if stop_kind == "usage_limit":
        assert snaps1["w1"].status == WorkerStatus.HOLD
        assert snaps1["w2"].status == WorkerStatus.HOLD
    else:
        # DEF-9: wall_timeout must set external pause status to PAUSED (NEVER WAITING!)
        assert snaps1["w1"].status == WorkerStatus.PAUSED
        assert snaps1["w2"].status == WorkerStatus.PAUSED
    assert res1.run_state.degraded is True
    assert res1.run_state.isolated_workers == ("w3",)

    _assert_wal_truncated(run_dir / BOARD_DB_FILENAME)
    if arm == Arm.PF:
        _assert_wal_truncated(run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME)
    for wid in ("w1", "w2", "w3"):
        _assert_wal_truncated(run_dir / WORKERS_DIRNAME / wid / SESSION_DB_FILENAME)

    # Deliberately tamper state_checksum, git_commit_short, and override model -> MUST warn-only!
    rs_path = run_dir / RUN_STATE_FILENAME
    rc_path = run_dir / RUN_CONFIG_FILENAME
    rs_raw = json.loads(rs_path.read_text(encoding="utf-8"))
    rs_raw["git_commit_short"] = "0000000"
    rs_path.write_text(json.dumps(rs_raw, indent=2) + "\n", encoding="utf-8")
    rc_raw = json.loads(rc_path.read_text(encoding="utf-8"))
    rc_raw["state_checksum"] = "deadbeef" * 8
    rc_path.write_text(json.dumps(rc_raw, indent=2) + "\n", encoding="utf-8")

    # Verify private draft of w1 survived cleanly on disk BEFORE resume!
    if arm == Arm.GIT:
        assert (run_dir / "git-state" / "worktrees" / "w1" / "src" / "private_w1.txt").read_text(
            encoding="utf-8"
        ) == "KEEP_ME_W1"
    else:
        with Store(run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME) as st_chk:
            drafts = st_chk.drafts("w1")
            assert any(d["path"] == "src/private_w1.txt" for d in drafts)
            assert _pf_read_file(st_chk, "w1", "src/private_w1.txt") == b"KEEP_ME_W1"

    # Phase 2: `--resume` -> w3 MUST NOT start container, w2 MUST remain READY (0 LLM calls),
    # w1 publishes its preserved work + readies -> becomes verifier -> finalizes!
    rt_cls.started_workers_log = []
    phase2_calls: dict[str, int] = {"w1": 0, "w2": 0, "w3": 0}
    adapter.verify_calls.clear()

    def _phase2_transport(wid: str):
        def _send(_prov: Provider, _sid: str, _body: str, obs: dict[str, Any]) -> dict[str, Any]:
            phase2_calls[wid] += 1
            obs["http_status"] = 200
            obs["done"] = True
            obs["finish"] = "tool_calls"
            obs["usage"] = {"prompt_tokens": 90, "completion_tokens": 25, "total_tokens": 115}
            if wid in ("w2", "w3"):
                raise AssertionError(f"{wid} must NOT invoke LLM on resume (w2=READY parked, w3=ISOLATED)")
            if phase2_calls["w1"] == 1:
                return _tool_call_msg("w1-pub-resumed", "publish src/w1.py W1_RESUMED 'w1 resumed publish'")
            if phase2_calls["w1"] == 2:
                return _tool_call_msg("w1-ready-resumed", 'board ready -m "w1 ready after resume"')
            return _tool_call_msg("w1-fin", 'board finalize --epoch 1 -m "verified resumed trunk"')

        return _send

    cfg2 = RunConfig(
        run_id=cfg1.run_id,
        task_dir=spec.task_dir,
        run_dir=run_dir,
        arm=arm,
        provider=_dummy_provider(model="model-v2-override", provider="prov-v1"),
        mode=RunMode.FREE_COLLAB,
        workers_count=3,
        wall_timeout_sec=30,
        skip_verifier=False,
        resume=True,
        watchdog_interval_sec=0.05,
        shutdown_grace_sec=5.0,
        transport_factory=_phase2_transport,
        wait=lambda _s: None,
    )
    res2 = MultiWorkerOrchestrator(cfg2, adapter=adapter).run()

    assert res2.run_state.status == RunStatus.COMPLETED
    assert res2.run_state.degraded is True
    assert res2.run_state.isolated_workers == ("w3",)
    assert "w3" not in rt_cls.started_workers_log, "ISOLATED worker w3 must never restart container on --resume"
    assert phase2_calls["w2"] == 0, "READY worker w2 must stay parked with 0 LLM calls on --resume"
    assert phase2_calls["w3"] == 0, "ISOLATED worker w3 must make 0 LLM calls on --resume"

    warn_codes = {w.code for w in res2.run_state.warnings}
    assert "checkpoint_checksum_drift" in warn_codes
    assert "git_commit_drift" in warn_codes
    assert "model_config_drift" in warn_codes

    # Verify exported trunk contains BOTH w2's pre-stop work AND w1's post-resume work,
    # while w1's unpublished private draft stayed untouched on disk.
    export_dir = run_dir / VERIFIER_DIRNAME / "trunk-export"
    assert (export_dir / "src" / "w2.py").read_text(encoding="utf-8") == "W2_OK"
    assert (export_dir / "src" / "w1.py").read_text(encoding="utf-8") == "W1_RESUMED"
    assert diff_workspace_manifests(run_dir / "runtime" / "review" / "epoch-1", export_dir) == []
    assert len(adapter.verify_calls) == 1

    # Verify board note from Phase 1 was preserved across resume!
    with FreeCollabBoardService(run_dir / BOARD_DB_FILENAME) as b_chk:
        notes = b_chk.list_notes(limit=20)
        assert any("w1 drafted private work" in n.body for n in notes)


# ===========================================================================
# T-17b: VERIFYING resume reconciliation (rebuild, trunk drift, verifier loss, all isolated)
# ===========================================================================


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_t17_verifying_resume_reconciles_view_rebuild_trunk_drift_verifier_loss_and_all_isolated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arm: Arm,
) -> None:
    """T-17b: Exercise all 4 reconcile_on_resume branches on real Git & PF runtimes."""
    seed = _seed_source_tree(tmp_path / "seed", {"src/app.py": "V = 1\n"})
    spec = _make_dummy_spec(tmp_path, slug=f"t17b-{arm.value}")

    def _setup_verifying_run(name: str) -> tuple[Path, _StubHarborAdapter, Any, str]:
        rd = tmp_path / f"run-{name}-{arm.value}"
        adapter = _StubHarborAdapter(spec, seed)
        rt_cls = _HostRealGitRuntime if arm == Arm.GIT else _HostRealPFRuntime
        rt = rt_cls(
            run_dir=rd,
            run_id=f"TB4-R3-2.5-{name}-{arm.value.upper()}-001",
            spec=spec,
            adapter=adapter,
            board=None,
            board_rpc_dir=rd / "runtime" / "board-rpc",
        )
        with FreeCollabBoardService(rd / BOARD_DB_FILENAME, worker_ids=("w1", "w2", "w3")) as b:
            rt.board = b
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
            rt.prepare(("w1", "w2", "w3"))
            if arm == Arm.GIT:
                assert rt._rpc_server is not None
                _git_commit_and_push_via_rpc(
                    rt._rpc_server, "w1", rt.worktrees_root / "w1", "src/app.py", "V = 2\n", "v2"
                )
            else:
                _pf_write_draft(rt._stores["w1"], "w1", "src/app.py", b"V = 2\n")
                _pf_publish_via_dispatcher(rt.dispatchers["w1"], "w1", "v2")
            v2 = rt.current_trunk_version()
            b.declare_ready("w1")
            b.declare_ready("w2")
            r3 = b.declare_ready("w3")
            assert r3["acceptance_epoch"] == 1 and r3["bound_trunk_version"] == v2
            deliver_review(b, 1)
            rt.close()
        return rd, adapter, rt_cls, v2

    # --- Branch 1: Valid VERIFYING epoch with deleted review dir -> rebuilt & finalized cleanly ---
    rd1, ad1, rt_cls1, _v2_1 = _setup_verifying_run("rebuild")
    shutil.rmtree(rd1 / "runtime" / "review" / "epoch-1")
    assert not (rd1 / "runtime" / "review" / "epoch-1").exists()

    monkeypatch.setattr(orch_mod, "GitRuntime" if arm == Arm.GIT else "PFRuntime", rt_cls1)

    def _t_rebuild(wid: str):
        def _send(_p: Provider, _s: str, _b: str, obs: dict[str, Any]) -> dict[str, Any]:
            obs.update(http_status=200, done=True, finish="tool_calls", usage={"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60})
            if wid != "w3":
                raise AssertionError(f"READY peer {wid} must stay parked")
            return _tool_call_msg("w3-fin", 'board finalize --epoch 1 -m "rebuilt view ok"')

        return _send

    res_rebuild = MultiWorkerOrchestrator(
        RunConfig(
            run_id=f"TB4-R3-2.5-rebuild-{arm.value.upper()}-001",
            task_dir=spec.task_dir,
            run_dir=rd1,
            arm=arm,
            provider=_dummy_provider(),
            mode=RunMode.FREE_COLLAB,
            workers_count=3,
            wall_timeout_sec=20,
            resume=True,
            watchdog_interval_sec=0.05,
            transport_factory=_t_rebuild,
            wait=lambda _s: None,
        ),
        adapter=ad1,
    ).run()
    assert res_rebuild.run_state.status == RunStatus.COMPLETED
    assert (rd1 / "runtime" / "review" / "epoch-1").is_dir()
    assert diff_workspace_manifests(rd1 / "runtime" / "review" / "epoch-1", rd1 / VERIFIER_DIRNAME / "trunk-export") == []

    # --- Branch 2: External trunk drift while stopped -> epoch 1 revoked, w3 -> WORKING, READY peers stay READY ---
    rd2, ad2, rt_cls2, v2_2 = _setup_verifying_run("trunkdrift")
    # Advance trunk externally (simulating commit/publication landing right before unclean crash).
    rt_adv = rt_cls2(
        run_dir=rd2,
        run_id=f"TB4-R3-2.5-trunkdrift-{arm.value.upper()}-001",
        spec=spec,
        adapter=ad2,
        board=None,
        board_rpc_dir=rd2 / "runtime" / "board-rpc",
    )
    rt_adv.prepare(("w1", "w2", "w3"))
    if arm == Arm.GIT:
        assert rt_adv._rpc_server is not None
        _git_commit_and_push_via_rpc(
            rt_adv._rpc_server, "w1", rt_adv.worktrees_root / "w1", "src/app.py", "V = 3\n", "v3"
        )
    else:
        _pf_write_draft(rt_adv._stores["w1"], "w1", "src/app.py", b"V = 3\n")
        _pf_publish_via_dispatcher(rt_adv.dispatchers["w1"], "w1", "v3")
    v3_2 = rt_adv.current_trunk_version()
    assert v3_2 != v2_2
    rt_adv.close()

    with FreeCollabBoardService(rd2 / BOARD_DB_FILENAME) as b_drift:
        rec = b_drift.reconcile_on_resume(("w1", "w2", "w3"), actual_trunk_version=v3_2)
        assert rec["action"] == "revoked_stale_epoch"
        assert rec["revoked_epoch"] == 1
        assert rec["revoke_reason"] == "resume_trunk_version_changed"
        assert any(w["code"] == "resume_trunk_version_drift" for w in rec["warnings"])
        assert b_drift.summary().global_phase == BoardGlobalPhase.RUNNING
        assert b_drift.get_member("w3").state == MemberLogicalState.WORKING  # type: ignore[union-attr]
        assert b_drift.get_member("w1").state == MemberLogicalState.READY  # type: ignore[union-attr]
        assert b_drift.get_member("w2").state == MemberLogicalState.READY  # type: ignore[union-attr]
        notices_w3 = b_drift.peek_worker_notices("w3")
        assert any(n["kind"] == "verifier_revoked" for n in notices_w3)
        # Old --epoch 1 MUST be rejected!
        stale_res = dispatch_board_cli(b_drift, ["finalize", "--epoch", "1", "--json"], worker_id="w3")
        assert stale_res.exit_code == 1

    # --- Branch 3: Verifier w3 unavailable on --resume (e.g. reduced worker set) -> successor w2 gets epoch 2 ---
    rd3, ad3, rt_cls3, v2_3 = _setup_verifying_run("verloss")
    rt_chk3 = rt_cls3(
        run_dir=rd3,
        run_id=f"TB4-R3-2.5-verloss-{arm.value.upper()}-001",
        spec=spec,
        adapter=ad3,
        board=None,
        board_rpc_dir=rd3 / "runtime" / "board-rpc",
    )
    with FreeCollabBoardService(rd3 / BOARD_DB_FILENAME) as b_loss:
        b_loss.configure_runtime_hooks(
            get_trunk_version_fn=rt_chk3.current_trunk_version,
            prepare_review_view_fn=rt_chk3.prepare_review_view,
            discard_review_view_fn=rt_chk3.discard_review_view,
            verify_review_view_fn=rt_chk3.verify_review_view,
            require_review_ready=True,
        )
        rec3 = b_loss.reconcile_on_resume(("w1", "w2"), actual_trunk_version=v2_3)
        assert rec3["action"] == "reassigned_verifier"
        assert rec3["revoked_epoch"] == 1
        assert rec3["reassigned_verifier"] == "w2"
        assert rec3["active_epoch"] == 2
        assert (rd3 / "runtime" / "review" / "epoch-2").is_dir()
        assert not (rd3 / "runtime" / "review" / "epoch-1").exists()

    # --- Branch 4: All workers isolated on --resume -> 0 containers started, FAILED(worker_isolated), finalized==0 ---
    rd4, ad4, rt_cls4, _v2_4 = _setup_verifying_run("alliso")
    with FreeCollabBoardService(rd4 / BOARD_DB_FILENAME) as b_iso:
        b_iso.isolate_member("w1", "killed_1")
        b_iso.isolate_member("w2", "killed_2")
        b_iso.isolate_member("w3", "killed_3")

    rt_cls4.started_workers_log = []
    res_all_iso = MultiWorkerOrchestrator(
        RunConfig(
            run_id=f"TB4-R3-2.5-alliso-{arm.value.upper()}-001",
            task_dir=spec.task_dir,
            run_dir=rd4,
            arm=arm,
            provider=_dummy_provider(),
            mode=RunMode.FREE_COLLAB,
            workers_count=3,
            wall_timeout_sec=20,
            skip_verifier=True,
            resume=True,
            transport_factory=lambda _w: (_ for _ in ()).throw(AssertionError("LLM must not run")),
        ),
        adapter=ad4,
    ).run()
    assert res_all_iso.run_state.status == RunStatus.FAILED
    assert res_all_iso.run_state.pause_reason == PauseReason.WORKER_ISOLATED
    assert rt_cls4.started_workers_log == []
    with FreeCollabBoardService(rd4 / BOARD_DB_FILENAME) as b_iso_chk:
        assert not b_iso_chk.is_finalized()


# ===========================================================================
# T-23: Post-FINALIZED crash recovery across all 4 boundaries (Git & PF)
# ===========================================================================


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_t23_post_finalized_crash_recovery_all_boundaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arm: Arm,
) -> None:
    """T-23: Crash after FINALIZED commit (pending / dirty exporting / exported+ver_json / verified)."""
    seed = _seed_source_tree(tmp_path / "seed", {"src/app.py": "VAL = 'INIT'\n"})
    spec = _make_dummy_spec(tmp_path, slug=f"t23-{arm.value}")
    adapter = _StubHarborAdapter(spec, seed, reward=1.0)
    run_dir = tmp_path / f"run-t23-{arm.value}"
    rt_cls = _HostRealGitRuntime if arm == Arm.GIT else _HostRealPFRuntime
    monkeypatch.setattr(orch_mod, "GitRuntime" if arm == Arm.GIT else "PFRuntime", rt_cls)

    # Create a finalized epoch 1 on V2 and stop BEFORE exporting!
    rt = rt_cls(
        run_dir=run_dir,
        run_id=f"TB4-R3-2.5-t23-{arm.value.upper()}-001",
        spec=spec,
        adapter=adapter,
        board=None,
        board_rpc_dir=run_dir / "runtime" / "board-rpc",
    )
    with FreeCollabBoardService(run_dir / BOARD_DB_FILENAME, worker_ids=("w1", "w2", "w3")) as b:
        rt.board = b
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
        rt.prepare(("w1", "w2", "w3"))
        if arm == Arm.GIT:
            assert rt._rpc_server is not None
            _git_commit_and_push_via_rpc(
                rt._rpc_server, "w1", rt.worktrees_root / "w1", "src/app.py", "VAL = 'FINAL_V2'\n", "v2"
            )
        else:
            _pf_write_draft(rt._stores["w1"], "w1", "src/app.py", b"VAL = 'FINAL_V2'\n")
            _pf_publish_via_dispatcher(rt.dispatchers["w1"], "w1", "v2")
        b.declare_ready("w1")
        b.declare_ready("w2")
        b.declare_ready("w3")
        deliver_review(b, 1)
        fin = dispatch_board_cli(b, ["finalize", "--epoch", "1", "-m", "final v2", "--json"], worker_id="w3")
        assert fin.exit_code == 0
        rt.close()

    def _run_resume(expected_step: int | None = None) -> Any:
        rt_cls.started_workers_log = []
        return MultiWorkerOrchestrator(
            RunConfig(
                run_id=f"TB4-R3-2.5-t23-{arm.value.upper()}-001",
                task_dir=spec.task_dir,
                run_dir=run_dir,
                arm=arm,
                provider=_dummy_provider(),
                mode=RunMode.FREE_COLLAB,
                workers_count=3,
                wall_timeout_sec=20,
                skip_verifier=False,
                resume=True,
                step_index=expected_step,
                transport_factory=lambda _w: (_ for _ in ()).throw(AssertionError("LLM must not run")),
            ),
            adapter=adapter,
        ).run()

    # Boundary 1 + 2: Simulate crash mid-export (`export_state="exporting"` + dirty leftover junk file)
    export_dir = run_dir / VERIFIER_DIRNAME / "trunk-export"
    export_dir.mkdir(parents=True, exist_ok=True)
    (export_dir / "stale_junk.txt").write_text("CORRUPT_PARTIAL_EXPORT", encoding="utf-8")
    with FreeCollabBoardService(run_dir / BOARD_DB_FILENAME) as b:
        b.record_export_state(1, export_state="exporting")

    res_b2 = _run_resume()
    assert res_b2.run_state.status == RunStatus.COMPLETED
    assert rt_cls.started_workers_log == []
    assert len(adapter.verify_calls) == 1
    assert not (export_dir / "stale_junk.txt").exists()
    assert (export_dir / "src" / "app.py").read_text(encoding="utf-8") == "VAL = 'FINAL_V2'\n"
    assert diff_workspace_manifests(run_dir / "runtime" / "review" / "epoch-1", export_dir) == []

    # Check finalized_meta persisted inside verification.json
    ver_json = json.loads((run_dir / VERIFIER_DIRNAME / "verification.json").read_text(encoding="utf-8"))
    assert ver_json["finalized_meta"]["epoch"] == 1
    assert ver_json["finalized_meta"]["step_index"] == 1

    # Boundary 3: Crash AFTER writing verification.json, BEFORE setting export_state="verified"
    with FreeCollabBoardService(run_dir / BOARD_DB_FILENAME) as b:
        ep1 = b.get_acceptance_epoch(1)
        assert ep1 is not None
        b.record_export_state(1, export_state="exported", export_manifest_digest=ep1.export_manifest_digest)

    adapter.verify_calls.clear()
    res_b3 = _run_resume()
    assert res_b3.run_state.status == RunStatus.COMPLETED
    assert len(adapter.verify_calls) == 0, "Intact matching verification.json must be reused idempotently"
    with FreeCollabBoardService(run_dir / BOARD_DB_FILENAME) as b:
        assert b.get_acceptance_epoch(1).export_state == "verified"  # type: ignore[union-attr]

    # Boundary 4: Crash AFTER verified; also verify cross-step mismatch warns without mutating step!
    adapter.verify_calls.clear()
    res_b4 = _run_resume(expected_step=2)
    assert res_b4.run_state.status == RunStatus.COMPLETED
    assert len(adapter.verify_calls) == 0
    assert any(w.code == "resume_step_mismatch_finalized" for w in res_b4.run_state.warnings)

    # Boundary 4b: Wrong-epoch verification.json MUST NOT be reused when export_state == "exported"
    ver_json["finalized_meta"]["epoch"] = 999
    (run_dir / VERIFIER_DIRNAME / "verification.json").write_text(json.dumps(ver_json), encoding="utf-8")
    with FreeCollabBoardService(run_dir / BOARD_DB_FILENAME) as b:
        b.record_export_state(1, export_state="exported")
    adapter.verify_calls.clear()
    res_wrong_meta = _run_resume()
    assert res_wrong_meta.run_state.status == RunStatus.COMPLETED
    assert len(adapter.verify_calls) == 1, "Mismatched finalized_meta must trigger fresh grading"


# ===========================================================================
# DEF-9: Single-agent external pauses use WorkerStatus.PAUSED
# ===========================================================================


def test_def9_single_agent_external_pause_uses_paused_status(tmp_path: Path) -> None:
    """DEF-9: SingleAgentRunner._resolve_terminal_status maps external pauses to WorkerStatus.PAUSED."""
    spec = _make_dummy_spec(tmp_path, slug="def9-single")
    seed = _seed_source_tree(tmp_path / "seed", {"a.txt": "ok\n"})
    adapter = _StubHarborAdapter(spec, seed)
    runner = _SingleAgentRunner(
        SingleAgentConfig(
            task_dir=spec.task_dir,
            arm=Arm.PF,
            run_dir=tmp_path / "single-run",
            run_id="TB4-R3-2.5-single-PF-001",
            provider=_dummy_provider(),
            skip_verifier=True,
        ),
        adapter=adapter,
    )
    assert runner._resolve_terminal_status({"phase": "paused", "pause": "wall_timeout"}) == (
        RunStatus.CAP_REACHED,
        WorkerStatus.PAUSED,
        PauseReason.WALL_TIMEOUT,
    )
    assert runner._resolve_terminal_status({"phase": "paused", "pause": "operator_stop"}) == (
        RunStatus.PAUSED,
        WorkerStatus.PAUSED,
        PauseReason.OPERATOR_STOP,
    )
    assert runner._resolve_terminal_status({"phase": "paused", "pause": "token_fuse"}) == (
        RunStatus.PAUSED,
        WorkerStatus.PAUSED,
        PauseReason.TOKEN_FUSE,
    )
    assert runner._resolve_terminal_status({"phase": "paused", "pause": "usage_limit"}) == (
        RunStatus.HOLD,
        WorkerStatus.HOLD,
        PauseReason.USAGE_LIMIT,
    )
    assert runner._resolve_terminal_status({"phase": "complete", "pause": None}) == (
        RunStatus.COMPLETED,
        WorkerStatus.DONE,
        None,
    )


# ===========================================================================
# Legacy v1 archive COPY resume & swe-watch read-only replay
# ===========================================================================


@pytest.mark.parametrize(
    ("archive_dir", "arm"),
    [
        (LEGACY_GIT_ARCHIVE, Arm.GIT),
        (LEGACY_PF_ARCHIVE, Arm.PF),
    ],
)
def test_legacy_v1_archive_copy_resume_and_swe_watch_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    archive_dir: Path,
    arm: Arm,
) -> None:
    """Copy a real frozen TB4-R2-3.2 archive to tmp_path; verify swe-watch replay & non-destructive v1 resume."""
    if not archive_dir.is_dir():
        pytest.skip(f"Legacy archive {archive_dir} not present")

    # Record original file stats to prove 0 mutation of source archive.
    src_board = archive_dir / BOARD_DB_FILENAME
    src_rs = archive_dir / RUN_STATE_FILENAME
    before_stats = {
        str(src_board): (src_board.stat().st_mtime_ns, src_board.stat().st_size),
        str(src_rs): (src_rs.stat().st_mtime_ns, src_rs.stat().st_size),
    }

    copy_dir = tmp_path / f"copy-{archive_dir.name}"
    copy_dir.mkdir(parents=True, exist_ok=True)
    for fname in (BOARD_DB_FILENAME, f"{BOARD_DB_FILENAME}-wal", f"{BOARD_DB_FILENAME}-shm", RUN_STATE_FILENAME, RUN_CONFIG_FILENAME):
        if (archive_dir / fname).is_file():
            shutil.copy2(archive_dir / fname, copy_dir / fname)
    # Copy worker session DBs (small)
    if (archive_dir / WORKERS_DIRNAME).is_dir():
        for wchild in (archive_dir / WORKERS_DIRNAME).iterdir():
            if wchild.is_dir() and (wchild / SESSION_DB_FILENAME).is_file():
                dst_w = copy_dir / WORKERS_DIRNAME / wchild.name
                dst_w.mkdir(parents=True, exist_ok=True)
                shutil.copy2(wchild / SESSION_DB_FILENAME, dst_w / SESSION_DB_FILENAME)

    # 1. Verify swe-watch offline replay on copied legacy v1 archive -> ZERO schema_drift!
    contracts_w, _probes_w, swe_watch_w = _load_swe_watch_modules()
    rep = swe_watch_w.run_replay(trial_dir=copy_dir, name=archive_dir.name)
    assert rep["layout"] == contracts_w.LAYOUT_TB4
    assert "schema_drift" not in [a["event_type"] for a in rep["alerts"]]
    assert rep["snapshot"]["board"]["board_protocol"] == "claim-board"
    assert rep["snapshot"]["board"]["tasks_total"] > 0

    # 2. Verify protocol resolution keeps CLAIM_BOARD even if caller passes `--mode free-collab`, emitting drift warning!
    proto, p_warns = resolve_board_protocol_for_resume(
        copy_dir / BOARD_DB_FILENAME,
        explicit_mode=RunMode.FREE_COLLAB,
    )
    assert proto == BoardProtocol.CLAIM_BOARD
    assert any(w.code == "board_protocol_drift" for w in p_warns)

    # 3. Run real MultiWorkerOrchestrator `--resume` on the copied v1 archive (with fake runtime & immediate token_fuse stop)
    #    and verify tasks table is intact and NEVER upgraded to pf.board.v2!
    with sqlite3.connect(str(copy_dir / BOARD_DB_FILENAME)) as con_before:
        tasks_before = con_before.execute("SELECT id, title, status FROM tasks ORDER BY seq").fetchall()

    seed = _seed_source_tree(tmp_path / "seed-legacy", {"README.md": "legacy\n"})
    spec = _make_dummy_spec(tmp_path, slug="legacy-v1-copy")
    adapter = _StubHarborAdapter(spec, seed)
    rt_cls = _HostRealGitRuntime if arm == Arm.GIT else _HostRealPFRuntime
    monkeypatch.setattr(orch_mod, "GitRuntime" if arm == Arm.GIT else "PFRuntime", rt_cls)

    def _stop_immediately(_wid: str):
        def _send(_p: Provider, _s: str, _b: str, _obs: dict[str, Any]) -> dict[str, Any]:
            raise GoUsageLimitError("stop legacy resume immediately after boot verification")

        return _send

    res = MultiWorkerOrchestrator(
        RunConfig(
            run_id=archive_dir.name,
            task_dir=spec.task_dir,
            run_dir=copy_dir,
            arm=arm,
            provider=_dummy_provider(model="different-model"),
            mode=RunMode.FREE_COLLAB,  # Deliberate protocol conflict -> warn-only, preserve v1!
            workers_count=3,
            wall_timeout_sec=15,
            skip_verifier=True,
            resume=True,
            watchdog_interval_sec=0.05,
            shutdown_grace_sec=3.0,
            transport_factory=_stop_immediately,
            wait=lambda _s: None,
        ),
        adapter=adapter,
    ).run()

    assert res.run_state.mode == RunMode.TRACK_A
    # Already-finalized legacy archive stays COMPLETED; paused legacy archive enters HOLD cleanly.
    assert res.run_state.status in (RunStatus.HOLD, RunStatus.COMPLETED)
    if archive_dir == LEGACY_PF_ARCHIVE:
        assert res.run_state.status == RunStatus.HOLD
    else:
        assert res.run_state.status == RunStatus.COMPLETED
    warn_codes = {w.code for w in res.run_state.warnings}
    assert "board_protocol_drift" in warn_codes
    assert "git_commit_drift" in warn_codes

    with sqlite3.connect(str(copy_dir / BOARD_DB_FILENAME)) as con_after:
        tables = {r[0] for r in con_after.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert "tasks" in tables
        tasks_after = con_after.execute("SELECT id, title, status FROM tasks ORDER BY seq").fetchall()
        assert [t[0] for t in tasks_after] == [t[0] for t in tasks_before]
        if "meta" in tables:
            sv = con_after.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
            assert sv is None or str(sv[0]) != "pf.board.v2"

    # Confirm original archive files were NEVER touched!
    for p_str, (mt, sz) in before_stats.items():
        st = Path(p_str).stat()
        assert (st.st_mtime_ns, st.st_size) == (mt, sz)


# ===========================================================================
# Real Docker + real FUSE end-to-end stop/degraded/resume + swe-watch replay
# ===========================================================================


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_real_docker_and_fuse_stop_resume_degraded_and_watch_replay(
    tmp_path: Path,
    arm: Arm,
) -> None:
    """Real Docker containers + real libfuse3 mounts (PF) + real C11 board/pf CLI stop/degraded/resume + swe-watch."""
    if not _has_docker_image(PYTHONLESS_IMAGE):
        pytest.skip(f"Docker image {PYTHONLESS_IMAGE} not available")
    if arm == Arm.PF and not _has_fuse_support():
        pytest.skip("FUSE / user_allow_other not available on host")

    seed = _seed_source_tree(tmp_path / "seed-real", {"app.txt": "V0\n"})
    spec = _make_dummy_spec(tmp_path, slug=f"real-25-{arm.value}")
    adapter = _StubHarborAdapter(spec, seed, image=PYTHONLESS_IMAGE)
    run_id = f"TB4-R3-2.5-real-{arm.value.upper()}-001"
    run_dir = tmp_path / f"real-run-{arm.value}"

    w2_done = threading.Event()
    w3_killed = threading.Event()
    orch_ref: list[MultiWorkerOrchestrator] = []
    calls1: dict[str, int] = {"w1": 0, "w2": 0, "w3": 0}
    seen_containers: dict[str, str] = {}

    def _on_ready(handles: dict[str, Any]) -> None:
        for wid, h in handles.items():
            seen_containers[wid] = h.container_name

    def _phase1_transport(wid: str):
        def _send(_p: Provider, _s: str, _b: str, obs: dict[str, Any]) -> dict[str, Any]:
            calls1[wid] += 1
            obs.update(http_status=200, done=True, finish="tool_calls", usage={"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125})
            if wid == "w2":
                if calls1["w2"] == 1:
                    if arm == Arm.GIT:
                        cmd = "printf 'W2_REAL\\n' > w2.txt && git add w2.txt && git commit -m 'w2 real' && git push origin HEAD:main"
                    else:
                        cmd = "printf 'W2_REAL\\n' > w2.txt && pf publish -m 'w2 real'"
                    return _tool_call_msg("w2-pub", cmd)
                if calls1["w2"] == 2:
                    w2_done.set()
                    return _tool_call_msg("w2-rdy", 'board ready -m "w2 real ready"')
                raise AssertionError("w2 must stay parked in READY")

            if wid == "w3":
                w2_done.wait(timeout=15.0)
                cname = seen_containers.get("w3")
                assert cname and cname.startswith("tb4-r3-"), f"DEF-6 violated: container name {cname!r}"
                # Actually kill w3's real Docker container!
                subprocess.run(["docker", "rm", "-f", cname], capture_output=True, check=False)
                w3_killed.set()
                return _tool_call_msg("w3-after-kill", "echo should_fail_isolated")

            # wid == "w1": write private draft, post board note, wait for w3 isolation, then hit USAGE_LIMIT!
            if calls1["w1"] == 1:
                return _tool_call_msg("w1-draft", "printf 'W1_PRIVATE_REAL\\n' > w1_private.txt")
            if calls1["w1"] == 2:
                return _tool_call_msg("w1-note", 'board note "w1 real private draft saved"')
            w2_done.wait(timeout=15.0)
            w3_killed.wait(timeout=15.0)
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline and orch_ref:
                b = orch_ref[0]._board
                if isinstance(b, FreeCollabBoardService):
                    m3 = b.get_member("w3")
                    m2 = b.get_member("w2")
                    if m3 and m3.state == MemberLogicalState.ISOLATED and m2 and m2.state == MemberLogicalState.READY:
                        break
                time.sleep(0.05)
            raise GoUsageLimitError("real stop test HOLD")

        return _send

    cfg1 = RunConfig(
        run_id=run_id,
        task_dir=spec.task_dir,
        run_dir=run_dir,
        arm=arm,
        provider=_dummy_provider(model="real-m1"),
        mode=RunMode.FREE_COLLAB,
        workers_count=3,
        wall_timeout_sec=60,
        skip_verifier=True,
        watchdog_interval_sec=0.05,
        shutdown_grace_sec=10.0,
        transport_factory=_phase1_transport,
        wait=lambda _s: None,
        on_workers_ready=_on_ready,
    )
    orch1 = MultiWorkerOrchestrator(cfg1, adapter=adapter)
    orch_ref.append(orch1)
    res1 = orch1.run()

    assert res1.run_state.status == RunStatus.HOLD
    assert res1.run_state.pause_reason == PauseReason.USAGE_LIMIT
    assert res1.run_state.degraded is True
    assert res1.run_state.isolated_workers == ("w3",)
    for wid, cname in seen_containers.items():
        assert cname.startswith("tb4-r3-"), f"{wid}: expected tb4-r3- prefix, got {cname}"

    # Verify ZERO residual Docker containers & ZERO residual FUSE mounts after HOLD!
    ps_ctrs = subprocess.run(
        ["docker", "ps", "-a", "--filter", f"label=org.provenancefs.run-id={run_id}", "--format", "{{.Names}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ps_ctrs.stdout.strip() == "", f"Residual containers found: {ps_ctrs.stdout}"
    mounts_txt = Path("/proc/mounts").read_text(encoding="utf-8", errors="ignore")
    assert str(run_dir) not in mounts_txt, f"Residual FUSE mount found under {run_dir}"
    _assert_wal_truncated(run_dir / BOARD_DB_FILENAME)
    if arm == Arm.PF:
        _assert_wal_truncated(run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME)

    # Run swe-watch offline replay on HOLD state -> must detect run_hold, degraded=True, zero schema_drift!
    contracts_w, _probes_w, swe_watch_w = _load_swe_watch_modules()
    rep_hold = swe_watch_w.run_replay(trial_dir=run_dir, name=run_id)
    assert rep_hold["layout"] == contracts_w.LAYOUT_TB4
    assert [a["event_type"] for a in rep_hold["alerts"]] == ["run_hold"]
    assert rep_hold["snapshot"]["board_protocol"] == "free-collab"
    assert rep_hold["snapshot"]["degraded"] is True

    # Tamper state_checksum before `--resume` -> warn-only!
    rc_path = run_dir / RUN_CONFIG_FILENAME
    rc_raw = json.loads(rc_path.read_text(encoding="utf-8"))
    rc_raw["state_checksum"] = "12345678" * 8
    rc_path.write_text(json.dumps(rc_raw, indent=2) + "\n", encoding="utf-8")

    # Phase 2: `--resume` in real Docker + real FUSE -> w3 NOT restarted, w2 stays READY, w1 sees
    # preserved `w1_private.txt`, publishes `w1.txt`, readies, verifies `/e2e_workspace/review/epoch-1`, finalizes!
    resumed_containers: dict[str, str] = {}
    calls2: dict[str, int] = {"w1": 0, "w2": 0, "w3": 0}

    def _on_ready2(handles: dict[str, Any]) -> None:
        for wid, h in handles.items():
            resumed_containers[wid] = h.container_name

    def _phase2_transport(wid: str):
        def _send(_p: Provider, _s: str, _b: str, obs: dict[str, Any]) -> dict[str, Any]:
            calls2[wid] += 1
            obs.update(http_status=200, done=True, finish="tool_calls", usage={"prompt_tokens": 110, "completion_tokens": 25, "total_tokens": 135})
            if wid in ("w2", "w3"):
                raise AssertionError(f"{wid} must not call LLM on resume")
            if calls2["w1"] == 1:
                # Confirm private draft survived inside real container worktree/FUSE mount, then publish w1.txt!
                if arm == Arm.GIT:
                    cmd = (
                        "test \"$(cat w1_private.txt)\" = 'W1_PRIVATE_REAL' && "
                        "git pull --no-edit origin main && "
                        "printf 'W1_REAL_RESUMED\\n' > w1.txt && git add w1.txt && "
                        "git commit -m 'w1 resumed' && git push origin HEAD:main"
                    )
                else:
                    cmd = (
                        "test \"$(cat w1_private.txt)\" = 'W1_PRIVATE_REAL' && "
                        "printf 'W1_REAL_RESUMED\\n' > w1.txt && pf publish -m 'w1 resumed'"
                    )
                return _tool_call_msg("w1-pub2", cmd)
            if calls2["w1"] == 2:
                return _tool_call_msg("w1-rdy2", 'board ready -m "w1 ready after real resume"')
            # Verify /e2e_workspace/review/epoch-1 exists read-only with both w1 & w2 files, then finalize!
            return _tool_call_msg(
                "w1-fin2",
                "cat /e2e_workspace/review/epoch-1/w2.txt && cat /e2e_workspace/review/epoch-1/w1.txt && "
                'board finalize --epoch 1 -m "real resumed verified"',
            )

        return _send

    cfg2 = RunConfig(
        run_id=run_id,
        task_dir=spec.task_dir,
        run_dir=run_dir,
        arm=arm,
        provider=_dummy_provider(model="real-m2"),
        mode=RunMode.FREE_COLLAB,
        workers_count=3,
        wall_timeout_sec=60,
        skip_verifier=False,
        resume=True,
        watchdog_interval_sec=0.05,
        shutdown_grace_sec=10.0,
        transport_factory=_phase2_transport,
        wait=lambda _s: None,
        on_workers_ready=_on_ready2,
    )
    res2 = MultiWorkerOrchestrator(cfg2, adapter=adapter).run()

    assert res2.run_state.status == RunStatus.COMPLETED
    assert "w3" not in resumed_containers
    assert calls2["w2"] == 0 and calls2["w3"] == 0
    assert any(w.code == "checkpoint_checksum_drift" for w in res2.run_state.warnings)

    export_dir = run_dir / VERIFIER_DIRNAME / "trunk-export"
    assert (export_dir / "w2.txt").read_text(encoding="utf-8") == "W2_REAL\n"
    assert (export_dir / "w1.txt").read_text(encoding="utf-8") == "W1_REAL_RESUMED\n"
    assert diff_workspace_manifests(run_dir / "runtime" / "review" / "epoch-1", export_dir) == []

    # Verify ZERO residual Docker containers & FUSE mounts after COMPLETED!
    ps_ctrs2 = subprocess.run(
        ["docker", "ps", "-a", "--filter", f"label=org.provenancefs.run-id={run_id}", "--format", "{{.Names}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ps_ctrs2.stdout.strip() == ""
    assert str(run_dir) not in Path("/proc/mounts").read_text(encoding="utf-8", errors="ignore")

    # Final swe-watch replay on COMPLETED real free-collab run -> trial_complete, zero schema_drift!
    rep_done = swe_watch_w.run_replay(trial_dir=run_dir, name=run_id)
    assert [a["event_type"] for a in rep_done["alerts"]] == ["trial_complete"]
    assert rep_done["snapshot"]["board_protocol"] == "free-collab"
    assert rep_done["snapshot"]["degraded"] is True
    assert rep_done["alerts"][0]["metrics"]["degraded"] is True
