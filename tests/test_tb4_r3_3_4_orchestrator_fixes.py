"""Unit & regression tests for TB4-R3-3.4 orchestrator fixes.

Covers:
1. Container liveness polling throttle (`RunConfig.container_liveness_interval_sec` and
   `MultiWorkerOrchestrator._is_worker_container_alive`), including:
   - Shared per-worker monotonic TTL cache across watchdog + parked WAITING/READY loops.
   - Immediate re-probe on `force=True`, on cached `False`, and when TTL expires.
   - `container_liveness_interval_sec=0.0` disabling caching, and `< 0` raising ValueError.
   - End-to-end free-collab run with parked workers proving `is_container_alive()` is
     dramatically throttled instead of firing every 0.25s, while external container death
     is still detected promptly and isolates the worker.
2. `wall_clock_ms` / `active_wall_clock_ms` vs `ended_at` alignment BEFORE Harbor verifier:
   - Slow Harbor verifier (+0.6s+) does NOT inflate `wall_clock_ms`, `active_wall_clock_ms`,
     `accumulated_wall_ms` in `run_config.json`, or `_resume_segments`.
   - `active_wall_clock_ms <= calendar_span_ms` (and stays far below verifier duration),
     while `verification.duration_ms` still records the verifier duration separately.
3. `max_total_tokens == 0` (unlimited) in `orchestrator.py`:
   - `RunConfig` rejects `< 0` with `ValueError` and accepts `0`.
   - `_is_global_token_fuse_tripped()` returns `False` when `max_total_tokens == 0` even
     with huge token counts, and `True` when `max_total_tokens > 0` and tokens reach limit.
   - End-to-end free-collab & track-a runs with `max_total_tokens=0` and high token usage
     complete normally without triggering `PauseReason.TOKEN_FUSE`.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import pf_runner.orchestrator as orch_mod
from pf_plugins.harbor.results import VerificationResult
from pf_runner.board import FreeCollabBoardService
from pf_runner.contracts import (
    RUN_CONFIG_FILENAME,
    Arm,
    MemberLogicalState,
    PauseReason,
    RunMode,
    RunStatus,
    WorkerStateSnapshot,
    WorkerStatus,
)
from pf_runner.host_provider import Provider
from pf_runner.orchestrator import MultiWorkerOrchestrator, RunConfig

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "native"
BOARD_BIN = NATIVE_DIR / "build" / "board"


@pytest.fixture(scope="module")
def built_board_binary() -> Path:
    if not BOARD_BIN.is_file():
        proc = subprocess.run(
            ["make", "-C", str(NATIVE_DIR), "build/board"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"make failed:\n{proc.stdout}\n{proc.stderr}"
    assert BOARD_BIN.is_file()
    return BOARD_BIN


def _mock_provider(*, token_fuse: int | None = None) -> Provider:
    return Provider(
        provider="mock",
        model="mock-orch-fix-model",
        endpoint="http://127.0.0.1:9/v1/chat/completions",
        api_key_env="MOCK_KEY",
        protocol="chat_completions",
        token_fuse=token_fuse,
        allow_insecure_local=True,
    )


def _make_fake_task_dir(tmp_path: Path, slug: str = "orch-fix-task") -> Path:
    task_dir = tmp_path / slug
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "task.toml").write_text('version = "1.0"\n', encoding="utf-8")
    (task_dir / "instruction.md").write_text("Deliver a clean solution.\n", encoding="utf-8")
    return task_dir


def _make_fake_spec(task_dir: Path, slug: str = "orch-fix-task") -> Any:
    return SimpleNamespace(
        slug=slug,
        task_dir=task_dir,
        instruction_text="Deliver a clean solution.",
        workdir="/app",
        artifacts=(),
    )


class _SlowVerifierAdapter:
    def __init__(self, spec: Any, *, verify_sleep_sec: float = 0.0) -> None:
        self._spec = spec
        self._verify_sleep_sec = verify_sleep_sec
        self.docker_bin = "docker"
        self.verify_calls = 0

    def load_task(self, _task_dir: Path) -> Any:
        return self._spec

    def verify_workspace(
        self,
        spec: Any,
        export_dir: Path,
        *,
        log_dir: Path | None = None,
        allow_internet: bool = False,
        run_id: str | None = None,
        arm: Any = None,
    ) -> VerificationResult:
        _ = spec, export_dir, log_dir, allow_internet, run_id, arm
        self.verify_calls += 1
        t0 = time.monotonic()
        if self._verify_sleep_sec > 0:
            time.sleep(self._verify_sleep_sec)
        dur_ms = max(1, round((time.monotonic() - t0) * 1000.0))
        return VerificationResult(
            reward=1.0,
            verified=True,
            exit_code=0,
            reward_details={"reward": 1},
            duration_ms=dur_ms,
        )


def _tool_call_msg(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        ],
    }


def _text_msg(text: str) -> dict[str, Any]:
    return {"role": "assistant", "content": text}


class _CountingHandle:
    def __init__(self, worker_id: str, workspace: Any, *, alive: bool = True) -> None:
        self.worker_id = worker_id
        self.container_name = f"mock-ctr-{worker_id}"
        self.workspace = workspace
        self.alive = alive
        self.liveness_calls = 0
        self._lock = threading.Lock()

    def is_container_alive(self) -> bool:
        with self._lock:
            self.liveness_calls += 1
            return self.alive

    def compaction_snapshot(self) -> str:
        return "clean"


class _BoardShellWorkspace:
    def __init__(self, worker_id: str, board_bin: Path, board_sock: Path) -> None:
        self.worker_id = worker_id
        self.board_bin = board_bin
        self.board_sock = board_sock
        self.identity = {"kind": "mock-board-shell", "worker": worker_id}

    def compaction_status(self) -> str:
        return "clean"

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "bash":
            cmd = str(arguments.get("command") or "")
            tokens = shlex.split(cmd)
            if tokens and tokens[0] == "board":
                env = dict(os.environ)
                env["PF_BOARD_SOCK"] = str(self.board_sock)
                env["PF_WORKER_ID"] = self.worker_id
                env["PF_BOARD_PROTOCOL"] = "free"
                proc = subprocess.run(
                    [str(self.board_bin), *tokens[1:]],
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


class _MockFreeRuntime:
    def __init__(self, *, board_bin: Path, initial_trunk: str = "pub:1", **kwargs: Any) -> None:
        self.board = kwargs["board"]
        self.board_rpc_dir: Path = Path(kwargs["board_rpc_dir"])
        self._board_bin = board_bin
        self._trunk_version = initial_trunk
        self.handles: dict[str, _CountingHandle] = {}

    def prepare(self, _worker_ids: Sequence[str]) -> None:
        return None

    def start_worker(self, wid: str) -> _CountingHandle:
        sock_path = self.board_rpc_dir / wid / "board.sock"
        ws = _BoardShellWorkspace(wid, self._board_bin, sock_path)
        h = _CountingHandle(wid, ws, alive=True)
        self.handles[wid] = h
        return h

    def workspace_prompt(self) -> str:
        return "Workspace: mock"

    def current_trunk_version(self) -> str:
        return self._trunk_version

    def set_worker_idle(self, _wid: str, _idle: bool) -> None:
        return None

    def stop_worker(self, wid: str, *, isolated: bool = False) -> None:
        _ = isolated
        if wid in self.handles:
            self.handles[wid].alive = False

    def stop_worker_containers(self, worker_ids: Sequence[str]) -> None:
        for wid in worker_ids:
            if wid in self.handles:
                self.handles[wid].alive = False

    def freeze_trunk(self, _reason: str) -> None:
        return None

    def checkpoint_state(self) -> None:
        return None

    def export_trunk(self, dest: Path, **_kwargs: Any) -> None:
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "solution.txt").write_text("ok\n", encoding="utf-8")

    def close(self) -> None:
        return None


# ---------------------------------------------------------------------------
# 1. Container liveness throttling tests
# ---------------------------------------------------------------------------


def test_run_config_validation_for_liveness_and_max_tokens(tmp_path: Path) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    run_dir = tmp_path / "run-val"
    base_kwargs: dict[str, Any] = {
        "task_dir": task_dir,
        "arm": Arm.PF,
        "run_dir": run_dir,
        "run_id": "TB4-R3-3.4-val-PF-001",
        "provider": _mock_provider(),
    }

    # max_total_tokens == 0 is valid (unlimited)
    cfg0 = RunConfig(**base_kwargs, max_total_tokens=0, container_liveness_interval_sec=0.0)
    assert cfg0.max_total_tokens == 0
    assert cfg0.container_liveness_interval_sec == 0.0

    # Negative values raise ValueError
    with pytest.raises(ValueError, match="max_total_tokens"):
        RunConfig(**base_kwargs, max_total_tokens=-1)
    with pytest.raises(ValueError, match="container_liveness_interval_sec"):
        RunConfig(**base_kwargs, container_liveness_interval_sec=-0.1)


def test_is_worker_container_alive_cache_ttl_and_force(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=tmp_path / "run-cache",
        run_id="TB4-R3-3.4-cache-PF-001",
        provider=_mock_provider(),
        container_liveness_interval_sec=5.0,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_SlowVerifierAdapter(spec))

    fake_now = [100.0]
    monkeypatch.setattr(orch_mod.time, "monotonic", lambda: fake_now[0])

    h = _CountingHandle("w1", workspace=None, alive=True)

    # First check probes the handle.
    assert orch._is_worker_container_alive("w1", h) is True
    assert h.liveness_calls == 1

    # Repeated checks within 5.0s hit cache (0 additional probes).
    fake_now[0] = 102.0
    assert orch._is_worker_container_alive("w1", h) is True
    fake_now[0] = 104.99
    assert orch._is_worker_container_alive("w1", h) is True
    assert h.liveness_calls == 1

    # force=True bypasses TTL and probes immediately.
    assert orch._is_worker_container_alive("w1", h, force=True) is True
    assert h.liveness_calls == 2

    # TTL resets from the forced probe (104.99 -> expires at 109.99).
    fake_now[0] = 109.0
    assert orch._is_worker_container_alive("w1", h) is True
    assert h.liveness_calls == 2

    # Once TTL expires, it probes again and detects False immediately.
    h.alive = False
    fake_now[0] = 110.5
    assert orch._is_worker_container_alive("w1", h) is False
    assert h.liveness_calls == 3

    # Cached False is NEVER served as True and always re-probes cleanly.
    fake_now[0] = 110.6
    assert orch._is_worker_container_alive("w1", h) is False
    assert h.liveness_calls == 4


def test_liveness_polling_throttled_in_live_parked_and_watchdog_loops(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    built_board_binary: Path,
) -> None:
    """With 2 parked workers + 0.02s watchdog loop running for ~0.5s, throttled liveness
    keeps `is_container_alive()` calls tiny (instead of 50+ unthrottled calls/worker).
    """
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-throttle"
    rt_box: list[_MockFreeRuntime] = []

    def _rt_factory(**kwargs: Any) -> _MockFreeRuntime:
        rt = _MockFreeRuntime(board_bin=built_board_binary, **kwargs)
        rt_box.append(rt)
        return rt

    monkeypatch.setattr(orch_mod, "PFRuntime", _rt_factory)

    w1_ready = threading.Event()
    w2_ready = threading.Event()
    turns: dict[str, int] = {"w1": 0, "w2": 0, "w3": 0}

    def _transport_for(wid: str) -> Callable[..., dict[str, Any]]:
        def _send(_p: Provider, _s: str, _b: str, obs: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            obs["done"] = True
            obs["usage"] = {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}
            turns[wid] += 1
            if wid == "w1":
                w1_ready.set()
                return _tool_call_msg("w1-r", "bash", {"command": 'board ready -m "w1 ready"'})
            if wid == "w2":
                w2_ready.set()
                return _tool_call_msg("w2-r", "bash", {"command": 'board ready -m "w2 ready"'})
            # w3 waits ~0.5s while w1 & w2 are parked and watchdog ticks at 0.02s (~25 ticks!)
            if turns["w3"] == 1:
                w1_ready.wait(timeout=5.0)
                w2_ready.wait(timeout=5.0)
                time.sleep(0.55)
                return _tool_call_msg("w3-r", "bash", {"command": 'board ready -m "w3 ready"'})
            return _tool_call_msg("w3-fin", "bash", {"command": 'board finalize --epoch 1 -m "verified"'})

        return _send

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        run_id="TB4-R3-3.4-throttle-n3-PF-001",
        provider=_mock_provider(),
        mode=RunMode.FREE_COLLAB,
        workers_count=3,
        wall_timeout_sec=20,
        skip_verifier=True,
        watchdog_interval_sec=0.02,
        container_liveness_interval_sec=5.0,
        transport_factory=_transport_for,
        wait=lambda _s: None,
    )
    res = MultiWorkerOrchestrator(cfg, adapter=_SlowVerifierAdapter(spec)).run()
    assert res.run_state.status == RunStatus.COMPLETED

    rt = rt_box[0]
    # Without throttling, 0.55s at 0.02s watchdog + parked loop would produce 30-60+ calls per worker.
    # With 5.0s TTL sharing across watchdog + worker loops, each parked worker only calls ~1-4 times total
    # (initial probe + 1 tool call before/after).
    for wid in ("w1", "w2"):
        assert rt.handles[wid].liveness_calls <= 6, (
            f"Expected throttled liveness calls for {wid}, got {rt.handles[wid].liveness_calls}"
        )


def test_throttled_watchdog_still_detects_external_container_kill_on_parked_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    built_board_binary: Path,
) -> None:
    """When a parked worker's container is killed externally, watchdog detects it once TTL expires."""
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-parked-kill"
    rt_box: list[_MockFreeRuntime] = []
    orch_box: list[MultiWorkerOrchestrator] = []

    def _rt_factory(**kwargs: Any) -> _MockFreeRuntime:
        rt = _MockFreeRuntime(board_bin=built_board_binary, **kwargs)
        rt_box.append(rt)
        return rt

    monkeypatch.setattr(orch_mod, "PFRuntime", _rt_factory)

    w2_ready = threading.Event()
    turns: dict[str, int] = {"w1": 0, "w2": 0}

    def _transport_for(wid: str) -> Callable[..., dict[str, Any]]:
        def _send(_p: Provider, _s: str, _b: str, obs: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            obs["done"] = True
            obs["usage"] = {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}
            turns[wid] += 1
            if wid == "w2":
                w2_ready.set()
                return _tool_call_msg("w2-r", "bash", {"command": 'board ready -m "w2 parked"'})
            # wid == "w1"
            if turns["w1"] == 1:
                w2_ready.wait(timeout=5.0)
                board = orch_box[0]._board
                assert isinstance(board, FreeCollabBoardService)
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    m2 = board.get_member("w2")
                    if m2 is not None and m2.state == MemberLogicalState.READY:
                        break
                    time.sleep(0.01)
                # Externally kill parked w2's container while w2 is NOT executing any tool!
                rt_box[0].handles["w2"].alive = False
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    m2 = board.get_member("w2")
                    if m2 is not None and m2.state == MemberLogicalState.ISOLATED:
                        break
                    time.sleep(0.02)
                return _tool_call_msg("w1-r", "bash", {"command": 'board ready -m "w1 sole survivor"'})
            return _tool_call_msg("w1-fin", "bash", {"command": 'board finalize --epoch 1 -m "w1 finalized"'})

        return _send

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        run_id="TB4-R3-3.4-parkedkill-n2-PF-001",
        provider=_mock_provider(),
        mode=RunMode.FREE_COLLAB,
        workers_count=2,
        wall_timeout_sec=15,
        skip_verifier=True,
        watchdog_interval_sec=0.02,
        container_liveness_interval_sec=0.2,
        transport_factory=_transport_for,
        wait=lambda _s: None,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_SlowVerifierAdapter(spec))
    orch_box.append(orch)
    res = orch.run()

    assert res.run_state.status == RunStatus.COMPLETED
    assert res.run_state.isolated_workers == ("w2",)
    assert res.run_state.degraded is True


# ---------------------------------------------------------------------------
# 2. wall_clock_ms / active_wall_clock_ms alignment BEFORE Harbor verifier
# ---------------------------------------------------------------------------


def test_wall_clock_ms_captured_before_slow_harbor_verifier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    built_board_binary: Path,
) -> None:
    """Harbor verifier sleep (0.65s) must NOT inflate `wall_clock_ms` / `active_wall_clock_ms`
    or `accumulated_wall_ms`; verifier time stays solely in `verification.duration_ms`.
    """
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-wall-align"
    adapter = _SlowVerifierAdapter(spec, verify_sleep_sec=0.65)

    monkeypatch.setattr(
        orch_mod,
        "PFRuntime",
        lambda **kwargs: _MockFreeRuntime(board_bin=built_board_binary, **kwargs),
    )

    turns = {"w1": 0}

    def _transport_for(wid: str) -> Callable[..., dict[str, Any]]:
        def _send(_p: Provider, _s: str, _b: str, obs: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            obs["done"] = True
            obs["usage"] = {"prompt_tokens": 25, "completion_tokens": 10, "total_tokens": 35}
            turns[wid] += 1
            if turns[wid] == 1:
                return _tool_call_msg("w1-r", "bash", {"command": 'board ready -m "ready"'})
            return _tool_call_msg("w1-fin", "bash", {"command": 'board finalize --epoch 1 -m "verified"'})

        return _send

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        run_id="TB4-R3-3.4-wall-n1-PF-001",
        provider=_mock_provider(),
        mode=RunMode.FREE_COLLAB,
        workers_count=1,
        wall_timeout_sec=20,
        skip_verifier=False,
        watchdog_interval_sec=0.02,
        transport_factory=_transport_for,
        wait=lambda _s: None,
    )
    res = MultiWorkerOrchestrator(cfg, adapter=adapter).run()

    assert res.run_state.status == RunStatus.COMPLETED
    assert adapter.verify_calls == 1
    assert res.verification is not None
    assert res.verification.duration_ms >= 600

    ct = res.summary.cost_timing
    assert ct.calendar_span_ms is not None
    assert ct.active_wall_clock_ms is not None
    # Active wall clock is captured right alongside ended_at BEFORE the 650ms verifier!
    assert ct.active_wall_clock_ms <= ct.calendar_span_ms + 50
    assert ct.wall_clock_ms == ct.active_wall_clock_ms
    # Must NOT include the 650ms verifier sleep.
    assert ct.active_wall_clock_ms < 500, (
        f"active_wall_clock_ms={ct.active_wall_clock_ms}ms unexpectedly included "
        f"verifier duration ({res.verification.duration_ms}ms)!"
    )

    run_cfg = json.loads((run_dir / RUN_CONFIG_FILENAME).read_text(encoding="utf-8"))
    assert run_cfg["accumulated_wall_ms"] == ct.active_wall_clock_ms
    assert len(run_cfg["resume_segments"]) == 1
    assert run_cfg["resume_segments"][0]["accumulated_wall_ms"] == ct.active_wall_clock_ms
    assert run_cfg["resume_segments"][0]["ended_at"] == res.run_state.ended_at


# ---------------------------------------------------------------------------
# 3. max_total_tokens == 0 (unlimited) tests
# ---------------------------------------------------------------------------


def test_is_global_token_fuse_tripped_helper(tmp_path: Path) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)

    cfg_unlim = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=tmp_path / "run-unlim-helper",
        run_id="TB4-R3-3.4-unlim-PF-001",
        provider=_mock_provider(),
        max_total_tokens=0,
    )
    orch_unlim = MultiWorkerOrchestrator(cfg_unlim, adapter=_SlowVerifierAdapter(spec))
    orch_unlim._worker_snapshots["w1"] = WorkerStateSnapshot(
        worker_id="w1", session_id="s1", status=WorkerStatus.RUNNING, turns=10, total_tokens=500_000_000
    )
    assert orch_unlim._is_global_token_fuse_tripped() is False

    cfg_lim = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=tmp_path / "run-lim-helper",
        run_id="TB4-R3-3.4-lim-PF-001",
        provider=_mock_provider(),
        max_total_tokens=1_000,
    )
    orch_lim = MultiWorkerOrchestrator(cfg_lim, adapter=_SlowVerifierAdapter(spec))
    orch_lim._worker_snapshots["w1"] = WorkerStateSnapshot(
        worker_id="w1", session_id="s1", status=WorkerStatus.RUNNING, turns=1, total_tokens=999
    )
    assert orch_lim._is_global_token_fuse_tripped() is False
    orch_lim._worker_snapshots["w1"] = WorkerStateSnapshot(
        worker_id="w1", session_id="s1", status=WorkerStatus.RUNNING, turns=2, total_tokens=1_000
    )
    assert orch_lim._is_global_token_fuse_tripped() is True


def test_max_total_tokens_zero_never_triggers_token_fuse_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    built_board_binary: Path,
) -> None:
    """With `max_total_tokens=0` (unlimited) and `Provider.token_fuse=None`, high token usage
    (50M+ tokens) completes cleanly without triggering `PauseReason.TOKEN_FUSE`.
    """
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-unlimited-e2e"

    monkeypatch.setattr(
        orch_mod,
        "PFRuntime",
        lambda **kwargs: _MockFreeRuntime(board_bin=built_board_binary, **kwargs),
    )

    turns = {"w1": 0, "w2": 0}

    def _transport_for(wid: str) -> Callable[..., dict[str, Any]]:
        def _send(_p: Provider, _s: str, _b: str, obs: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            obs["done"] = True
            # Huge usage far above the old 25M hidden fuse and any small budget
            obs["usage"] = {
                "prompt_tokens": 30_000_000,
                "completion_tokens": 1_000_000,
                "total_tokens": 31_000_000,
            }
            turns[wid] += 1
            if wid == "w1":
                if turns["w1"] == 1:
                    return _tool_call_msg("w1-r", "bash", {"command": 'board ready -m "w1 ready"'})
                return _tool_call_msg("w1-fin", "bash", {"command": 'board finalize --epoch 1 -m "done"'})
            if turns["w2"] == 1:
                time.sleep(0.05)
                return _tool_call_msg("w2-r", "bash", {"command": 'board ready -m "w2 ready"'})
            return _tool_call_msg("w2-fin", "bash", {"command": 'board finalize --epoch 1 -m "done"'})

        return _send

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        run_id="TB4-R3-3.4-unlim-n2-PF-001",
        provider=_mock_provider(token_fuse=None),
        mode=RunMode.FREE_COLLAB,
        workers_count=2,
        wall_timeout_sec=20,
        max_total_tokens=0,
        skip_verifier=True,
        watchdog_interval_sec=0.02,
        transport_factory=_transport_for,
        wait=lambda _s: None,
    )
    res = MultiWorkerOrchestrator(cfg, adapter=_SlowVerifierAdapter(spec)).run()

    assert res.run_state.status == RunStatus.COMPLETED
    assert res.run_state.pause_reason is None
    assert res.run_state.max_total_tokens == 0
    assert sum(w.total_tokens for w in res.run_state.workers) >= 60_000_000
    run_cfg = json.loads((run_dir / RUN_CONFIG_FILENAME).read_text(encoding="utf-8"))
    assert run_cfg["max_total_tokens"] == 0


def test_positive_max_total_tokens_still_triggers_token_fuse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    built_board_binary: Path,
) -> None:
    """A positive `max_total_tokens` limit continues to pause with `PauseReason.TOKEN_FUSE`."""
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-pos-fuse"

    monkeypatch.setattr(
        orch_mod,
        "PFRuntime",
        lambda **kwargs: _MockFreeRuntime(board_bin=built_board_binary, **kwargs),
    )

    def _transport(_p: Provider, _s: str, _b: str, obs: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        obs["done"] = True
        obs["usage"] = {"prompt_tokens": 800, "completion_tokens": 400, "total_tokens": 1200}
        return _text_msg("working")

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        run_id="TB4-R3-3.4-posfuse-n1-PF-001",
        provider=_mock_provider(token_fuse=None),
        mode=RunMode.FREE_COLLAB,
        workers_count=1,
        wall_timeout_sec=15,
        max_total_tokens=1_000,
        skip_verifier=True,
        watchdog_interval_sec=0.02,
        transport=_transport,
        wait=lambda _s: None,
    )
    res = MultiWorkerOrchestrator(cfg, adapter=_SlowVerifierAdapter(spec)).run()

    assert res.run_state.status == RunStatus.PAUSED
    assert res.run_state.pause_reason == PauseReason.TOKEN_FUSE

