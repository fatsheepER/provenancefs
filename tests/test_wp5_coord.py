"""Unit & integration tests for WP5: max_request_seconds decoupling, progress-aware cold-start barrier, and board post echo."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import pf_runner.cli as cli_mod
import pf_runner.orchestrator as orch_mod
from pf_plugins.harbor.results import VerificationResult
from pf_runner.board import BoardRpcServer, BoardService, dispatch_board_cli
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    INTEGRATION_TASK_TAG,
    SUMMARY_FILENAME,
    WORKERS_DIRNAME,
    Arm,
    OutcomeMetrics,
    RunMode,
    RunState,
    RunStatus,
    SummaryMetrics,
    WorkerStatus,
    utc_now_iso,
)
from pf_runner.host_archive import archive, save, start_attempt
from pf_runner.host_provider import (
    DEFAULT_IDLE_TIMEOUT_SECONDS,
    DEFAULT_MAX_REQUEST_SECONDS,
    Provider,
)
from pf_runner.orchestrator import (
    DEFAULT_COLD_START_PLANNING_MAX_TURNS,
    DEFAULT_COLD_START_STALL_TIMEOUT_SEC,
    RUN_CONFIG_FILENAME,
    MultiWorkerOrchestrator,
    RunConfig,
    RunResult,
    _build_peer_kickoff_prompt,
    _build_worker_initial_prompt,
    _compute_cold_start_barrier_hard_cap,
)

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[1]
BOARD_BIN = REPO_ROOT / "native" / "build" / "board"


# ---------------------------------------------------------------------------
# Fast deterministic orchestrator fakes (no Docker needed)
# ---------------------------------------------------------------------------


def _mock_provider(*, max_request_seconds: float = DEFAULT_MAX_REQUEST_SECONDS) -> Provider:
    return Provider(
        provider="mock",
        endpoint="http://127.0.0.1:9/v1/chat/completions",
        model="deepseek-v4.1-flash",
        api_key_env="PF_TEST_API_KEY",
        reasoning_effort="high",
        context_window=200_000,
        allow_insecure_local=True,
        max_request_seconds=max_request_seconds,
    )


def _make_fake_task_dir(tmp_path: Path) -> Path:
    task_dir = tmp_path / "fake-task"
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "task.toml").write_text('version = "1.0"\n', encoding="utf-8")
    (task_dir / "instruction.md").write_text("Solve the synthetic WP5 task.\n", encoding="utf-8")
    return task_dir


def _make_fake_spec(task_dir: Path, *, workdir: str = "/app") -> Any:
    return SimpleNamespace(
        slug="synthetic-wp5",
        task_dir=task_dir,
        instruction_text="Solve the synthetic WP5 task.",
        workdir=workdir,
        artifacts=(),
    )


class _FakeAdapter:
    def __init__(self, spec: Any) -> None:
        self._spec = spec

    def load_task(self, _task_dir: Path) -> Any:
        return self._spec

    def verify_workspace(self, *_args: Any, **_kwargs: Any) -> VerificationResult:
        return VerificationResult(exit_code=0, reward=1.0, verified=True)


class _FakeWorkspace:
    def __init__(self, wid: str) -> None:
        self.identity = {"kind": "fake", "worker": wid}

    def compaction_status(self) -> str:
        return "clean"

    def call(self, _name: str, _arguments: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True}


@dataclass
class _FakeHandle:
    container_name: str
    workspace: _FakeWorkspace
    alive: bool = True

    def is_container_alive(self) -> bool:
        return self.alive

    def compaction_snapshot(self) -> str:
        return "clean"


class _FakeRuntime:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.handles: dict[str, _FakeHandle] = {}

    def prepare(self, _worker_ids: tuple[str, ...]) -> None:
        return None

    def start_worker(self, wid: str) -> _FakeHandle:
        h = _FakeHandle(container_name=f"fake-{wid}", workspace=_FakeWorkspace(wid))
        self.handles[wid] = h
        return h

    def workspace_prompt(self) -> str:
        return "Workspace: fake"

    def checkpoint_state(self) -> None:
        return None

    def export_trunk(self, dest: Path) -> None:
        dest.mkdir(parents=True, exist_ok=True)

    def stop_worker(self, _wid: str, *, isolated: bool = False) -> None:
        _ = isolated

    def close(self) -> None:
        return None


def _write_session_state(
    session_dir: Path,
    *,
    turns: int = 0,
    draft_paths: list[str] | None = None,
    inflight_started: float | None = None,
) -> None:
    """Create a real `session.sqlite3` with checkpoint and optional in-flight attempt."""
    session_dir.mkdir(parents=True, exist_ok=True)
    with archive(session_dir) as db:
        state: dict[str, Any] = {
            "id": session_dir.name,
            "phase": "model",
            "turns": turns,
            "draft_paths": list(draft_paths or []),
            "total_tokens": turns * 1000,
        }
        with db:
            save(db, state)
            if inflight_started is not None:
                start_attempt(
                    db,
                    "logical-turn-5",
                    '{"messages":[]}',
                    {"provider": "mock", "model": "deepseek-v4.1-flash"},
                    inflight_started,
                    purpose="turn",
                )


# ---------------------------------------------------------------------------
# 1. Decouple idle_timeout (180s) & max_request_seconds (1200s) + CLI/config
# ---------------------------------------------------------------------------


def test_timeout_defaults_and_cli_max_request_seconds_propagation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert DEFAULT_IDLE_TIMEOUT_SECONDS == 180.0
    assert DEFAULT_MAX_REQUEST_SECONDS == 1200.0

    ds = Provider.opencode_deepseek_v41_flash()
    assert ds.timeout_seconds == 180.0
    assert ds.max_request_seconds == 1200.0

    gpt = Provider.openai_gpt_62_sol()
    assert gpt.timeout_seconds == 480.0
    assert gpt.max_request_seconds == 1200.0

    custom = cli_mod.resolve_provider(model="deepseek-v4.1-flash", max_request_seconds=900.0)
    assert custom.timeout_seconds == 180.0
    assert custom.max_request_seconds == 900.0

    # CLI flag parses and threads into RunConfig.provider.max_request_seconds.
    task_dir = _make_fake_task_dir(tmp_path)
    run_dir = tmp_path / "run-max-req"
    captured_cfgs: list[RunConfig] = []

    def _fake_run_multi_worker(c: RunConfig) -> RunResult:
        captured_cfgs.append(c)
        rs = RunState(
            run_id=c.run_id,
            task_slug="synthetic-wp5",
            arm=c.arm,
            mode=RunMode.TRACK_A,
            status=RunStatus.COMPLETED,
            workers_count=c.workers_count,
            model=c.provider.model,
            provider=c.provider.provider,
            git_commit_short="abcdef1",
            wall_timeout_sec=c.wall_timeout_sec,
        )
        sm = SummaryMetrics(
            run_id=c.run_id,
            task_slug="synthetic-wp5",
            arm=c.arm,
            mode=RunMode.TRACK_A,
            status=RunStatus.COMPLETED,
            workers_count=c.workers_count,
            model=c.provider.model,
            provider=c.provider.provider,
            git_commit_short="abcdef1",
            started_at=utc_now_iso(),
            outcome=OutcomeMetrics(reward=1.0, verified=True, cap_reached=False),
        )
        return RunResult(run_dir=c.run_dir, run_state=rs, summary=sm, summary_path=c.run_dir / SUMMARY_FILENAME)

    monkeypatch.setattr(cli_mod, "run_multi_worker", _fake_run_multi_worker)
    rc = cli_mod.main(
        [
            "--task",
            str(task_dir),
            "--arm",
            "pf",
            "--run-dir",
            str(run_dir),
            "--run-id",
            "TB4-R1-4.2-PF-001",
            "--max-request-seconds",
            "950",
            "--json",
        ]
    )
    assert rc == 0
    assert len(captured_cfgs) == 1
    assert captured_cfgs[0].provider.max_request_seconds == 950.0
    assert captured_cfgs[0].provider.timeout_seconds == 180.0


def test_max_request_seconds_persisted_in_run_config_and_restored_on_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-persist-max-req"

    monkeypatch.setattr(orch_mod, "GitRuntime", _FakeRuntime)
    monkeypatch.setattr(
        orch_mod,
        "run_session",
        lambda *_a, **_kw: {"turns": 1, "total_tokens": 50, "phase": "complete", "pause": None, "warnings": []},
    )

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.GIT,
        run_dir=run_dir,
        run_id="TB4-R1-4.2-Git-001",
        provider=_mock_provider(max_request_seconds=1050.0),
        workers_count=1,
        wall_timeout_sec=120,
        max_idle_completions=0,
        skip_verifier=True,
        watchdog_interval_sec=0.05,
    )
    MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec)).run()

    saved_cfg = json.loads((run_dir / RUN_CONFIG_FILENAME).read_text(encoding="utf-8"))
    assert saved_cfg["max_request_seconds"] == 1050.0

    # CLI `--resume` without `--max-request-seconds` restores saved 1050.0; explicit flag overrides.
    seen: list[float] = []

    def _fake_run_multi_worker(c: RunConfig) -> RunResult:
        seen.append(c.provider.max_request_seconds)
        rs = RunState(
            run_id=c.run_id,
            task_slug="synthetic-wp5",
            arm=c.arm,
            mode=RunMode.TRACK_A,
            status=RunStatus.COMPLETED,
            workers_count=c.workers_count,
            model=c.provider.model,
            provider=c.provider.provider,
            git_commit_short="abcdef1",
            wall_timeout_sec=c.wall_timeout_sec,
        )
        sm = SummaryMetrics(
            run_id=c.run_id,
            task_slug="synthetic-wp5",
            arm=c.arm,
            mode=RunMode.TRACK_A,
            status=RunStatus.COMPLETED,
            workers_count=c.workers_count,
            model=c.provider.model,
            provider=c.provider.provider,
            git_commit_short="abcdef1",
            started_at=utc_now_iso(),
            outcome=OutcomeMetrics(reward=1.0, verified=True, cap_reached=False),
        )
        return RunResult(run_dir=c.run_dir, run_state=rs, summary=sm, summary_path=c.run_dir / SUMMARY_FILENAME)

    monkeypatch.setattr(cli_mod, "run_multi_worker", _fake_run_multi_worker)
    assert cli_mod.main(["--resume", str(run_dir), "--json"]) == 0
    assert cli_mod.main(["--resume", str(run_dir), "--max-request-seconds", "1500", "--json"]) == 0
    assert seen == [1050.0, 1500.0]


# ---------------------------------------------------------------------------
# 2. Progress-aware cold-start barrier & strengthened symmetric prompts
# ---------------------------------------------------------------------------


def test_hard_cap_formula_and_strengthened_arm_symmetric_prompts(tmp_path: Path) -> None:
    assert DEFAULT_COLD_START_STALL_TIMEOUT_SEC == 120.0
    assert DEFAULT_COLD_START_PLANNING_MAX_TURNS == 8

    assert _compute_cold_start_barrier_hard_cap(300.0, 1200.0) == pytest.approx(480.0)
    assert _compute_cold_start_barrier_hard_cap(300.0, 1800.0) == pytest.approx(600.0)
    assert _compute_cold_start_barrier_hard_cap(300.0, 3600.0) == pytest.approx(600.0)
    assert _compute_cold_start_barrier_hard_cap(300.0, 600.0) == pytest.approx(300.0)
    # Never exceeds 50% of wall budget from start.
    assert _compute_cold_start_barrier_hard_cap(300.0, 400.0) == pytest.approx(200.0)
    # Tiny unit-test barrier soft timeout scales cleanly.
    assert _compute_cold_start_barrier_hard_cap(0.05, 10.0) == pytest.approx(0.10)
    assert _compute_cold_start_barrier_hard_cap(0.0, 1200.0) == 0.0

    spec = _make_fake_spec(tmp_path)
    w1_git = _build_worker_initial_prompt(spec, worker_index=1, workers_count=3, workspace_prompt="Git Workspace")
    w1_pf = _build_worker_initial_prompt(
        spec, worker_index=1, workers_count=3, workspace_prompt="ProvenanceFS Workspace"
    )
    for w1_prompt in (w1_git, w1_pf):
        assert "3-6" in w1_prompt
        assert "board post" in w1_prompt
        assert "read-only structural inspection" in w1_prompt
        assert "save deep investigation, prototyping, or editing source files for AFTER posting and claiming" in w1_prompt
        assert w1_prompt.count("3-6 concrete, independent subtasks") == 1
    # Strictly arm-symmetric outside workspace section.
    assert w1_git.split("## Git Workspace")[0] == w1_pf.split("## ProvenanceFS Workspace")[0]

    peer_prompt = _build_peer_kickoff_prompt(worker_index=2, workers_count=3, barrier_timed_out=True)
    assert "re-run `board list` again immediately before calling `board post`" in peer_prompt
    assert "long/retried request" in peer_prompt


def test_barrier_extends_past_soft_timeout_when_w1_actively_planning_after_4_readonly_turns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduces PF-003: w1 completes 4 quick read-only turns and has an in-flight turn-5 LLM call.

    Even when `now - last_progress` exceeds `cold_start_stall_timeout_sec`, the in-flight LLM call
    in `session.sqlite3` + `turns=4 <= 8` + empty `draft_paths` extends the barrier past soft timeout
    until w1 posts tasks, waking w2 with the normal peer prompt (`barrier_timed_out=False`).
    """
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-barrier-extend-pf003"
    monkeypatch.setattr(orch_mod, "GitRuntime", _FakeRuntime)

    soft_sec = 0.20
    # Hard cap for (0.20, 10) is 0.40s. w1 posts at ~0.30s (past soft_sec, before hard_cap).
    w2_started_at: list[float] = []
    w2_prompts: list[str] = []
    w1_posted_at: list[float] = []
    t0_holder: list[float] = []
    lock = threading.Lock()

    def _fake_run_session(
        directory: Any,
        _provider: Provider,
        _workspace: Any,
        task: str | None = None,
        *,
        on_progress: Callable[[int, int], None] | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        wid = Path(directory).name
        if wid == "w1":
            assert on_progress is not None
            # Simulate 4 quick read-only turns completed right away, then a long in-flight turn-5 LLM call.
            on_progress(4, 12_000)
            _write_session_state(
                Path(directory),
                turns=4,
                draft_paths=[],
                inflight_started=time.time(),
            )
            # Wait past soft_sec (0.20s) + stall_timeout (0.05s), then post 2 tasks at ~0.30s!
            time.sleep(0.30)
            with BoardService(run_dir / BOARD_DB_FILENAME) as b:
                b.post_task("Subtask A", desc="Do A", worker_id="w1")
                b.post_task("Subtask B", desc="Do B", worker_id="w1")
                b.claim_task("t1", worker_id="w1")
            with lock:
                w1_posted_at.append(time.monotonic())
            time.sleep(0.15)
            return {"turns": 5, "total_tokens": 15_000, "phase": "complete", "pause": None, "warnings": []}

        with lock:
            w2_started_at.append(time.monotonic())
            if task is not None:
                w2_prompts.append(task)
        return {"turns": 1, "total_tokens": 500, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _fake_run_session)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.GIT,
        run_dir=run_dir,
        run_id="TB4-R1-4.2-Git-002",
        provider=_mock_provider(),
        workers_count=2,
        wall_timeout_sec=10,
        cold_start_barrier_timeout_sec=soft_sec,
        cold_start_stall_timeout_sec=0.05,
        max_idle_completions=0,
        skip_verifier=True,
        watchdog_interval_sec=0.05,
    )
    t0_holder.append(time.monotonic())
    MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec)).run()

    assert w1_posted_at and w2_started_at
    # w2 must NOT have fired before w1 posted at ~0.30s (proving barrier extended past soft_sec=0.20s!).
    assert w2_started_at[0] - t0_holder[0] >= soft_sec + 0.05
    assert w2_started_at[0] >= w1_posted_at[0] - 0.02
    # And w2 received the NORMAL peer prompt (not the cold-start timeout fallback!).
    assert w2_prompts
    assert "cold-start wait elapsed" not in w2_prompts[0]
    assert "board list --status open" in w2_prompts[0]


def test_barrier_respects_hard_cap_when_w1_keeps_planning_without_posting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-barrier-hardcap"
    monkeypatch.setattr(orch_mod, "GitRuntime", _FakeRuntime)

    soft_sec = 0.15
    # hard_cap = min(0.30, max(0.15, 4.0), 5.0) = 0.30s
    w2_started = threading.Event()
    w2_started_at: list[float] = []
    w2_prompts: list[str] = []

    def _fake_run_session(
        directory: Any,
        _provider: Provider,
        _workspace: Any,
        task: str | None = None,
        *,
        on_progress: Callable[[int, int], None] | None = None,
        pause_requested: Callable[[], bool] | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        wid = Path(directory).name
        if wid == "w1":
            assert on_progress is not None
            # Keep emitting fresh planning progress (turns=4 <= 8, no drafts) without posting tasks.
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not w2_started.is_set():
                if pause_requested is not None and pause_requested():
                    break
                on_progress(4, 10_000)
                time.sleep(0.03)
            return {"turns": 4, "total_tokens": 10_000, "phase": "complete", "pause": None, "warnings": []}

        w2_started_at.append(time.monotonic())
        if task is not None:
            w2_prompts.append(task)
        w2_started.set()
        return {"turns": 1, "total_tokens": 500, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _fake_run_session)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.GIT,
        run_dir=run_dir,
        run_id="TB4-R1-4.2-Git-003",
        provider=_mock_provider(),
        workers_count=2,
        wall_timeout_sec=10,
        cold_start_barrier_timeout_sec=soft_sec,
        cold_start_stall_timeout_sec=120.0,
        max_idle_completions=0,
        skip_verifier=True,
        watchdog_interval_sec=0.05,
    )
    t0 = time.monotonic()
    MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec)).run()

    assert w2_started.is_set()
    release_elapsed = w2_started_at[0] - t0
    # Extended past soft (0.15s), released right around hard_cap (0.30s), well before wall_timeout (10s).
    assert release_elapsed >= 0.27, f"Expected extension up to hard cap 0.30s, released at {release_elapsed:.3f}s"
    assert release_elapsed < 1.0, f"Expected release promptly at hard cap 0.30s, released at {release_elapsed:.3f}s"
    assert w2_prompts and "cold-start wait elapsed" in w2_prompts[0]


def test_barrier_releases_immediately_at_soft_timeout_when_w1_stalled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-barrier-stalled"
    monkeypatch.setattr(orch_mod, "GitRuntime", _FakeRuntime)

    soft_sec = 0.25
    # hard_cap = 0.50s, but stall_timeout = 0.05s -> at soft_sec=0.25s w1 has been silent for ~0.25s >= 0.05s!
    w2_started = threading.Event()
    w2_started_at: list[float] = []

    def _fake_run_session(
        directory: Any,
        _provider: Provider,
        _workspace: Any,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        wid = Path(directory).name
        if wid == "w1":
            # Stalled: no in-flight LLM call in session.sqlite3, no progress updates after start.
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not w2_started.is_set():
                time.sleep(0.02)
            return {"turns": 1, "total_tokens": 100, "phase": "complete", "pause": None, "warnings": []}

        w2_started_at.append(time.monotonic())
        w2_started.set()
        return {"turns": 1, "total_tokens": 100, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _fake_run_session)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.GIT,
        run_dir=run_dir,
        run_id="TB4-R1-4.2-Git-004",
        provider=_mock_provider(),
        workers_count=2,
        wall_timeout_sec=10,
        cold_start_barrier_timeout_sec=soft_sec,
        cold_start_stall_timeout_sec=0.05,
        max_idle_completions=0,
        skip_verifier=True,
        watchdog_interval_sec=0.05,
    )
    t0 = time.monotonic()
    MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec)).run()

    assert w2_started.is_set()
    release_elapsed = w2_started_at[0] - t0
    assert release_elapsed >= soft_sec - 0.03
    # Must NOT wait for hard_cap (0.50s)!
    assert release_elapsed < 0.42, f"Expected immediate release at soft timeout (0.25s), took {release_elapsed:.3f}s"


def test_barrier_releases_immediately_when_w1_isolated_or_diverged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)

    # Part A: Unit check of `_should_extend_cold_start_barrier` for isolated, draft_paths, and turns > 8.
    run_dir_a = tmp_path / "run-barrier-unit"
    cfg_a = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir_a,
        run_id="TB4-R1-4.2-PF-002",
        provider=_mock_provider(),
        workers_count=3,
        wall_timeout_sec=1200,
    )
    orch = MultiWorkerOrchestrator(cfg_a, adapter=_FakeAdapter(spec))
    now = time.monotonic()
    orch._worker_snapshots["w1"] = orch_mod.WorkerStateSnapshot(
        worker_id="w1", session_id="w1", status=WorkerStatus.RUNNING, turns=4
    )
    orch._record_worker_progress("w1", now_mono=now)

    # Healthy + turns=4 + no drafts + recent progress -> extend!
    can_ext, reason = orch._should_extend_cold_start_barrier("w1", now_mono=now + 10.0)
    assert can_ext is True
    assert reason == "recent_progress"

    # Deep implementation via draft_paths -> do NOT extend!
    w1_dir = run_dir_a / WORKERS_DIRNAME / "w1"
    _write_session_state(w1_dir, turns=3, draft_paths=["submission/solver.py"], inflight_started=time.time())
    can_ext, reason = orch._should_extend_cold_start_barrier("w1", now_mono=now + 10.0)
    assert can_ext is False
    assert reason == "leader_has_drafts"

    # Deep implementation via turns > 8 -> do NOT extend!
    _write_session_state(w1_dir, turns=9, draft_paths=[], inflight_started=time.time())
    can_ext, reason = orch._should_extend_cold_start_barrier("w1", now_mono=now + 10.0)
    assert can_ext is False
    assert reason == "leader_exceeded_planning_turns"

    # Isolated w1 -> do NOT extend!
    _write_session_state(w1_dir, turns=4, draft_paths=[], inflight_started=time.time())
    orch._worker_snapshots["w1"] = orch_mod.WorkerStateSnapshot(
        worker_id="w1", session_id="w1", status=WorkerStatus.ISOLATED, turns=4
    )
    can_ext, reason = orch._should_extend_cold_start_barrier("w1", now_mono=now + 10.0)
    assert can_ext is False
    assert reason == "leader_unhealthy"

    # Part B: Runtime test where w1 dies & is isolated -> w2 starts immediately without waiting for soft/hard cap!
    run_dir_b = tmp_path / "run-barrier-isolated"
    monkeypatch.setattr(orch_mod, "GitRuntime", _FakeRuntime)
    w2_started_at: list[float] = []

    def _fake_run_session_iso(
        directory: Any,
        _provider: Provider,
        _workspace: Any,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        wid = Path(directory).name
        if wid == "w1":
            raise RuntimeError("simulated w1 crash")
        w2_started_at.append(time.monotonic())
        return {"turns": 1, "total_tokens": 50, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _fake_run_session_iso)

    cfg_b = RunConfig(
        task_dir=task_dir,
        arm=Arm.GIT,
        run_dir=run_dir_b,
        run_id="TB4-R1-4.2-Git-005",
        provider=_mock_provider(),
        workers_count=2,
        wall_timeout_sec=10,
        cold_start_barrier_timeout_sec=5.0,
        max_idle_completions=0,
        skip_verifier=True,
        watchdog_interval_sec=0.05,
    )
    t0 = time.monotonic()
    res = MultiWorkerOrchestrator(cfg_b, adapter=_FakeAdapter(spec)).run()
    assert w2_started_at
    assert w2_started_at[0] - t0 < 1.5, "w2 should release immediately once w1 is isolated"
    statuses = {w.worker_id: w.status for w in res.run_state.workers}
    assert statuses["w1"] == WorkerStatus.ISOLATED


# ---------------------------------------------------------------------------
# 3. `board post` duplicate-prevention echo with deadlock-free closure
# ---------------------------------------------------------------------------


def test_board_post_echoes_existing_tasks_and_omits_on_first_task(tmp_path: Path) -> None:
    db_path = tmp_path / BOARD_DB_FILENAME
    with BoardService(db_path) as board:
        # Very first task on an empty board -> NO existing_tasks in text OR JSON!
        first_text = dispatch_board_cli(board, ["post", "Build walk solver", "--desc", "Walk"], worker_id="w1")
        assert first_text.exit_code == 0
        assert 'posted: t1 (open) "Build walk solver"' in first_text.stdout
        assert "existing_tasks" not in first_text.stdout
        assert "duplicate of" not in first_text.stdout
        assert "help: Run `board claim t1` to claim this task" in first_text.stdout

    db_path_json = tmp_path / "board-json.sqlite3"
    with BoardService(db_path_json) as board:
        first_json = dispatch_board_cli(
            board, ["post", "Build walk solver", "--desc", "Walk", "--json"], worker_id="w1"
        )
        assert first_json.exit_code == 0
        first_payload = json.loads(first_json.stdout)
        assert first_payload["task"]["id"] == "t1"
        assert "existing_tasks" not in first_payload

        # Claim t1 as w1, then w2 posts t2 -> echoes t1 in both text and JSON + duplicate closure hint!
        assert dispatch_board_cli(board, ["claim", "t1"], worker_id="w1").exit_code == 0

        second_text = dispatch_board_cli(board, ["post", "Build walk solver copy", "--desc", "Dup"], worker_id="w2")
        assert second_text.exit_code == 0
        assert 'posted: t2 (open) "Build walk solver copy"' in second_text.stdout
        assert "existing_tasks[1]{id,status,claimed_by,title}:" in second_text.stdout
        assert "t1,in_progress,w1,Build walk solver" in second_text.stdout
        assert (
            'board cancel t2 -m "duplicate of <existing_id>"'
            in second_text.stdout
        )

        third_json = dispatch_board_cli(
            board, ["post", "Build jump solver", "--desc", "Jump", "--json"], worker_id="w3"
        )
        assert third_json.exit_code == 0
        third_payload = json.loads(third_json.stdout)
        assert third_payload["task"]["id"] == "t3"
        assert third_payload["existing_tasks"] == [
            {"id": "t1", "status": "in_progress", "claimed_by": "w1", "title": "Build walk solver"},
            {"id": "t2", "status": "open", "claimed_by": None, "title": "Build walk solver copy"},
        ]

        # Deadlock-free closure of duplicate t2 via the exact hinted `board cancel` command unlocks [INTEGRATION]!
        assert dispatch_board_cli(board, ["cancel", "t2", "-m", "duplicate of t1"], worker_id="w2").exit_code == 0
        assert dispatch_board_cli(board, ["claim", "t3"], worker_id="w3").exit_code == 0
        assert dispatch_board_cli(board, ["done", "t3", "-m", "jump done"], worker_id="w3").exit_code == 0
        done_t1 = dispatch_board_cli(board, ["done", "t1", "-m", "walk done", "--json"], worker_id="w1")
        assert done_t1.exit_code == 0
        done_payload = json.loads(done_t1.stdout)
        assert done_payload["integration_task"] is not None
        assert INTEGRATION_TASK_TAG in done_payload["integration_task"]["title"]


def test_board_post_caps_existing_tasks_at_six_and_works_over_c11_uds(tmp_path: Path) -> None:
    db_path = tmp_path / BOARD_DB_FILENAME
    sock_path = tmp_path / "board-wp5.sock"

    with BoardService(db_path) as board, BoardRpcServer(board, sock_path):
        # Create 8 tasks first so completing t1..t4 does not prematurely unlock [INTEGRATION]:
        # t1..t4 done, t5..t8 active (in_progress/open).
        for idx in range(1, 5):
            board.post_task(f"Done task {idx}", worker_id="w1")
        for idx in range(5, 9):
            board.post_task(f"Active task {idx}", worker_id="w1")
        for idx in range(1, 5):
            tid = f"t{idx}"
            board.claim_task(tid, worker_id="w1")
            board.complete_task(tid, worker_id="w1", summary=f"completed {idx}")
        board.claim_task("t5", worker_id="w1")

        # Post t9 (text): should cap existing_tasks at 6, include all 4 active tasks (t5..t8) + 2 recent done (t3, t4).
        res_text = dispatch_board_cli(board, ["post", "Task 9"], worker_id="w2")
        assert res_text.exit_code == 0
        assert "existing_tasks[6]{id,status,claimed_by,title}:" in res_text.stdout
        assert "showing: 6 of 8 other tasks; run `board list` to see all" in res_text.stdout
        for expected_id in ("t3", "t4", "t5", "t6", "t7", "t8"):
            assert f"  {expected_id}," in res_text.stdout
        assert "  t1," not in res_text.stdout

        # Post t10 (--json) over real C11 `native/build/board` binary if built (zero protocol change!).
        if not BOARD_BIN.is_file():
            subprocess.run(["make", "-C", str(REPO_ROOT / "native"), "build/board"], check=True)
        env = {**os.environ, "PF_BOARD_SOCK": str(sock_path), "PF_WORKER_ID": "w3"}
        proc = subprocess.run(
            [str(BOARD_BIN), "post", "Task 10 via C11", "--json"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        payload = json.loads(proc.stdout)
        assert payload["task"]["id"] == "t10"
        assert len(payload["existing_tasks"]) == 6
        assert all(item["id"] != "t10" for item in payload["existing_tasks"])
        # All 5 active tasks (t5..t9) are prioritized over older done tasks.
        ids = [item["id"] for item in payload["existing_tasks"]]
        for active_id in ("t5", "t6", "t7", "t8", "t9"):
            assert active_id in ids
        # Confirm tasks table persisted cleanly.
        conn = sqlite3.connect(str(db_path))
        try:
            assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 10
        finally:
            conn.close()
