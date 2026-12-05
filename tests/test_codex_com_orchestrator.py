"""Unit tests verifying MultiWorkerOrchestrator stops or isolates cleanly on non-transient session pauses.

Covers both Git and PF arms for:
- `pause == "configuration"` (e.g. missing API key) -> immediate team stop, `RunStatus.FAILED` + `PauseReason.CONFIGURATION`, zero spin/prompt-spam.
- `pause == "token_fuse"` (single-worker provider token fuse) -> immediate team stop, `RunStatus.PAUSED` + `PauseReason.TOKEN_FUSE`, zero spin.
- `pause == "rejected"`, `"incomplete"`, `"context_length"`, `"incompatible_history"`, `"transient"`, or unexpected non-complete pause ->
  single-worker isolation (releasing claimed tasks for healthy peers) and clean `RunStatus.FAILED` + `PauseReason.WORKER_ISOLATED` when all workers fail.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import pf_runner.orchestrator as orch_mod
from pf_runner.board import BoardEventAction, BoardService
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    RUN_STATE_FILENAME,
    SESSION_DB_FILENAME,
    WORKERS_DIRNAME,
    Arm,
    BoardTaskStatus,
    PauseReason,
    RunStatus,
    WorkerStatus,
)
from pf_runner.host_provider import Provider, ProviderError
from pf_runner.orchestrator import MultiWorkerOrchestrator, RunConfig


def _mock_provider(
    *,
    token_fuse: int = 20_000_000,
    max_retries: int | None = 0,
    max_incomplete_retries: int = 0,
) -> Provider:
    return Provider(
        provider="mock",
        endpoint="http://127.0.0.1:9/v1/chat/completions",
        model="gpt-5.4",
        api_key_env="PF_TEST_API_KEY",
        reasoning_effort="high",
        context_window=200_000,
        protocol="chat_completions",
        allow_insecure_local=True,
        token_fuse=token_fuse,
        max_retries=max_retries,
        max_incomplete_retries=max_incomplete_retries,
    )


def _make_fake_task_dir(tmp_path: Path) -> Path:
    task_dir = tmp_path / "fake-task"
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "task.toml").write_text('version = "1.0"\n', encoding="utf-8")
    (task_dir / "instruction.md").write_text("Solve the benchmark task.\n", encoding="utf-8")
    return task_dir


def _make_fake_spec(task_dir: Path, *, workdir: str = "/app") -> Any:
    return SimpleNamespace(
        slug="codex-com-orchestrator-task",
        task_dir=task_dir,
        instruction_text="Solve the benchmark task.",
        workdir=workdir,
        artifacts=(),
    )


class _FakeAdapter:
    def __init__(self, spec: Any) -> None:
        self._spec = spec

    def load_task(self, _task_dir: Path) -> Any:
        return self._spec


class _FakeWorkspace:
    def __init__(self, wid: str = "w1") -> None:
        self.identity = {"kind": "fake", "worker": wid}

    def compaction_status(self) -> str:
        return "clean"

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "bash":
            return {"exit_code": 0, "output": f"ran:{arguments.get('command', '')}"}
        return {"ok": True}


@dataclass
class _FakeHandle:
    container_name: str
    workspace: _FakeWorkspace

    def is_container_alive(self) -> bool:
        return True

    def compaction_snapshot(self) -> str:
        return "clean"


class _FakeRuntime:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.stopped_workers: list[tuple[str, bool]] = []

    def prepare(self, _worker_ids: tuple[str, ...]) -> None:
        return None

    def start_worker(self, wid: str) -> _FakeHandle:
        return _FakeHandle(container_name=f"fake-{wid}", workspace=_FakeWorkspace(wid))

    def workspace_prompt(self) -> str:
        return "Workspace: fake"

    def checkpoint_state(self) -> None:
        return None

    def export_trunk(self, dest: Path) -> None:
        dest.mkdir(parents=True, exist_ok=True)

    def stop_worker(self, wid: str, *, isolated: bool = False) -> None:
        self.stopped_workers.append((wid, isolated))

    def close(self) -> None:
        return None


def _patch_fake_runtimes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(orch_mod, "GitRuntime", _FakeRuntime)
    monkeypatch.setattr(orch_mod, "PFRuntime", _FakeRuntime)


def _workers_by_id(run_state: Any) -> dict[str, Any]:
    return {w.worker_id: w for w in run_state.workers}


def _read_checkpoint_user_message_count(run_dir: Path, worker_id: str) -> int:
    db_path = run_dir / WORKERS_DIRNAME / worker_id / SESSION_DB_FILENAME
    if not db_path.is_file():
        return 0
    conn = sqlite3.connect(str(db_path))
    try:
        row = conn.execute("SELECT state FROM checkpoint WHERE id=1").fetchone()
        if not row or not row[0]:
            return 0
        state = json.loads(str(row[0]))
        return sum(1 for msg in state.get("messages", []) if isinstance(msg, dict) and msg.get("role") == "user")
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 1. `pause == "configuration"` -> immediate FAILED + CONFIGURATION, zero spin
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_configuration_pause_stops_team_cleanly_without_spin_or_prompt_spam(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arm: Arm,
) -> None:
    """Real `run_session` returning `pause='configuration'` must fail the run once with zero spin."""
    _patch_fake_runtimes(monkeypatch)
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / f"run-config-{arm.value}"

    call_counts: dict[str, int] = {}
    lock = threading.Lock()

    def _transport_factory(wid: str):
        def _transport(_prov: Provider, _sid: str, _body: str, _obs: dict[str, Any]) -> dict[str, Any]:
            with lock:
                call_counts[wid] = call_counts.get(wid, 0) + 1
            raise ProviderError("configuration", "missing environment variable OPENAI_API_KEY")

        return _transport

    cfg = RunConfig(
        task_dir=task_dir,
        arm=arm,
        run_dir=run_dir,
        run_id=f"TB4-R1-CODEX-{arm.value}-001",
        provider=_mock_provider(),
        workers_count=2,
        wall_timeout_sec=30,
        cold_start_barrier_timeout_sec=0.2,
        watchdog_interval_sec=0.05,
        skip_verifier=True,
        transport_factory=_transport_factory,
        wait=lambda _s: None,
    )

    t0 = time.monotonic()
    res = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec)).run()
    elapsed = time.monotonic() - t0

    assert elapsed < 10.0
    assert res.run_state.status == RunStatus.FAILED
    assert res.run_state.pause_reason == PauseReason.CONFIGURATION

    persisted = json.loads((run_dir / RUN_STATE_FILENAME).read_text(encoding="utf-8"))
    assert persisted["status"] == str(RunStatus.FAILED)
    assert persisted["pause_reason"] == str(PauseReason.CONFIGURATION)

    # At most one provider call per worker (zero spin loop).
    assert call_counts.get("w1", 0) == 1
    assert call_counts.get("w2", 0) <= 1

    # Zero extra continuation prompts appended into session checkpoint.
    assert _read_checkpoint_user_message_count(run_dir, "w1") == 1
    assert _read_checkpoint_user_message_count(run_dir, "w2") <= 1

    # Worker snapshots: failing worker is FAILED(CONFIGURATION), peer is never left RUNNING.
    workers = _workers_by_id(res.run_state)
    w1 = workers["w1"]
    w2 = workers["w2"]
    assert w1.status == WorkerStatus.FAILED
    assert w1.pause_reason == PauseReason.CONFIGURATION
    assert w2.status in (WorkerStatus.WAITING, WorkerStatus.FAILED)
    assert w2.status != WorkerStatus.RUNNING
    assert w2.pause_reason == PauseReason.CONFIGURATION


def test_configuration_pause_single_worker_maps_to_configuration_not_worker_isolated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even when all 1 workers have status FAILED, PauseReason.CONFIGURATION must take precedence."""
    _patch_fake_runtimes(monkeypatch)
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-config-single"

    session_calls = 0

    def _fake_run_session(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        nonlocal session_calls
        session_calls += 1
        return {
            "turns": 0,
            "total_tokens": 0,
            "phase": "model",
            "pause": str(PauseReason.CONFIGURATION),
            "warnings": [],
        }

    monkeypatch.setattr(orch_mod, "run_session", _fake_run_session)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        run_id="TB4-R1-CODEX-PF-002",
        provider=_mock_provider(),
        workers_count=1,
        wall_timeout_sec=30,
        watchdog_interval_sec=0.05,
        skip_verifier=True,
    )
    res = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec)).run()

    assert session_calls == 1
    assert res.run_state.status == RunStatus.FAILED
    assert res.run_state.pause_reason == PauseReason.CONFIGURATION
    workers = _workers_by_id(res.run_state)
    assert workers["w1"].status == WorkerStatus.FAILED
    assert workers["w1"].pause_reason == PauseReason.CONFIGURATION


def test_configuration_pause_cancels_running_peer_as_waiting_not_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When w1 hits configuration error while w2 is running, w1 is FAILED and cancelled peer w2 is WAITING."""
    _patch_fake_runtimes(monkeypatch)
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-config-peer-cancel"

    w2_entered = threading.Event()
    calls: dict[str, int] = {"w1": 0, "w2": 0}
    lock = threading.Lock()

    def _fake_run_session(session_dir: Path, *_args: Any, **kwargs: Any) -> dict[str, Any]:
        wid = session_dir.name
        with lock:
            calls[wid] = calls.get(wid, 0) + 1
        if wid == "w2":
            w2_entered.set()
            pause_requested = kwargs["pause_requested"]
            pause_reason_fn = kwargs["pause_reason_fn"]
            deadline = time.monotonic() + 5.0
            while not pause_requested() and time.monotonic() < deadline:
                time.sleep(0.01)
            return {
                "turns": 0,
                "total_tokens": 0,
                "phase": "paused",
                "pause": pause_reason_fn() or "operator_stop",
                "warnings": [],
            }
        # w1 waits briefly for w2 to be inside run_session, then hits configuration error.
        w2_entered.wait(timeout=3.0)
        return {
            "turns": 0,
            "total_tokens": 0,
            "phase": "model",
            "pause": str(PauseReason.CONFIGURATION),
            "warnings": [],
        }

    monkeypatch.setattr(orch_mod, "run_session", _fake_run_session)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.GIT,
        run_dir=run_dir,
        run_id="TB4-R1-CODEX-Git-003",
        provider=_mock_provider(),
        workers_count=2,
        wall_timeout_sec=30,
        cold_start_barrier_timeout_sec=0.01,
        watchdog_interval_sec=0.05,
        skip_verifier=True,
    )
    res = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec)).run()

    assert calls == {"w1": 1, "w2": 1}
    assert res.run_state.status == RunStatus.FAILED
    assert res.run_state.pause_reason == PauseReason.CONFIGURATION
    workers = _workers_by_id(res.run_state)
    assert workers["w1"].status == WorkerStatus.FAILED
    assert workers["w1"].pause_reason == PauseReason.CONFIGURATION
    assert workers["w2"].status == WorkerStatus.WAITING
    assert workers["w2"].pause_reason == PauseReason.CONFIGURATION


# ---------------------------------------------------------------------------
# 2. `pause == "token_fuse"` -> immediate PAUSED + TOKEN_FUSE, zero spin
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_single_worker_token_fuse_stops_team_cleanly_without_spin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arm: Arm,
) -> None:
    """A single worker hitting `provider.token_fuse` (below global `max_total_tokens`) stops cleanly."""
    _patch_fake_runtimes(monkeypatch)
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / f"run-token-fuse-{arm.value}"

    session_calls: dict[str, int] = {}
    lock = threading.Lock()

    def _fake_run_session(session_dir: Path, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
        wid = session_dir.name
        with lock:
            session_calls[wid] = session_calls.get(wid, 0) + 1
        return {
            "turns": 1,
            "total_tokens": 500,
            "phase": "model",
            "pause": str(PauseReason.TOKEN_FUSE),
            "warnings": [],
        }

    monkeypatch.setattr(orch_mod, "run_session", _fake_run_session)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=arm,
        run_dir=run_dir,
        run_id=f"TB4-R1-CODEX-{arm.value}-004",
        provider=_mock_provider(token_fuse=500),
        workers_count=2,
        wall_timeout_sec=30,
        max_total_tokens=10_000_000,
        cold_start_barrier_timeout_sec=0.2,
        watchdog_interval_sec=0.05,
        skip_verifier=True,
    )
    res = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec)).run()

    assert res.run_state.status == RunStatus.PAUSED
    assert res.run_state.pause_reason == PauseReason.TOKEN_FUSE
    assert session_calls.get("w1", 0) == 1
    assert session_calls.get("w2", 0) <= 1

    workers = _workers_by_id(res.run_state)
    for wid in ("w1", "w2"):
        assert workers[wid].status == WorkerStatus.WAITING
        assert workers[wid].pause_reason == PauseReason.TOKEN_FUSE


def test_real_run_session_provider_token_fuse_does_not_spin_or_spam(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end with real `run_session`: provider.token_fuse pauses cleanly on first turn."""
    _patch_fake_runtimes(monkeypatch)
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-real-token-fuse"

    transport_calls = 0

    def _transport(_prov: Provider, _sid: str, _body: str, obs: dict[str, Any]) -> dict[str, Any]:
        nonlocal transport_calls
        transport_calls += 1
        obs["http_status"] = 200
        obs["done"] = True
        obs["finish"] = "tool_calls"
        obs["usage"] = {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150}
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "bash", "arguments": json.dumps({"command": "echo hi"})},
                }
            ],
        }

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        run_id="TB4-R1-CODEX-PF-005",
        provider=_mock_provider(token_fuse=100),
        workers_count=1,
        wall_timeout_sec=30,
        max_total_tokens=10_000_000,
        watchdog_interval_sec=0.05,
        skip_verifier=True,
        transport=_transport,
        wait=lambda _s: None,
    )
    res = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec)).run()

    assert transport_calls == 1
    assert res.run_state.status == RunStatus.PAUSED
    assert res.run_state.pause_reason == PauseReason.TOKEN_FUSE
    workers = _workers_by_id(res.run_state)
    assert workers["w1"].status == WorkerStatus.WAITING
    assert workers["w1"].pause_reason == PauseReason.TOKEN_FUSE
    assert _read_checkpoint_user_message_count(run_dir, "w1") == 1


# ---------------------------------------------------------------------------
# 3. `pause == "rejected"` / `"incomplete"` / other non-complete pauses ->
#    single-worker isolation (releasing claimed tasks) & all-isolated FAILED
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
@pytest.mark.parametrize("pause_kind", ["rejected", "incomplete"])
def test_single_worker_rejected_or_incomplete_isolates_and_releases_task_for_healthy_peer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arm: Arm,
    pause_kind: str,
) -> None:
    """When only w1 hits rejected/incomplete, w1 is isolated once and releases its task to w2."""
    _patch_fake_runtimes(monkeypatch)
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / f"run-isolate-one-{arm.value}-{pause_kind}"

    calls: dict[str, int] = {"w1": 0, "w2": 0}
    lock = threading.Lock()
    task_id_box: list[str] = []
    orch_box: list[MultiWorkerOrchestrator] = []

    def _fake_run_session(session_dir: Path, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
        wid = session_dir.name
        with lock:
            calls[wid] = calls.get(wid, 0) + 1
        board = orch_box[0]._board
        assert board is not None
        if wid == "w1":
            posted, _ = board.post_task("Subtask A", desc="Do subtask A", worker_id="w1", claim=True)
            task_id_box.append(posted.id)
            return {
                "turns": 1,
                "total_tokens": 100,
                "phase": "model",
                "pause": pause_kind,
                "warnings": [],
            }
        # Healthy peer w2 waits until T1 is released back to OPEN, then claims, completes, and finalizes.
        deadline = time.monotonic() + 5.0
        claimed = None
        while time.monotonic() < deadline:
            open_tasks = board.list_tasks(status=BoardTaskStatus.OPEN)
            if open_tasks:
                claimed = board.claim_task(open_tasks[0].id, worker_id="w2")
                break
            time.sleep(0.02)
        assert claimed is not None, "Expected released task from isolated w1 to become OPEN for w2"
        board.complete_task(claimed.id, worker_id="w2", summary="Completed by healthy peer w2")
        integ_tasks = [t for t in board.list_tasks(status=BoardTaskStatus.OPEN) if t.is_integration]
        assert integ_tasks, "Expected [INTEGRATION] task to unlock once all regular tasks are DONE"
        board.claim_task(integ_tasks[0].id, worker_id="w2")
        board.finalize(worker_id="w2", summary="All work finished by w2 after w1 isolation")
        return {
            "turns": 1,
            "total_tokens": 120,
            "phase": "complete",
            "pause": None,
            "warnings": [],
        }

    monkeypatch.setattr(orch_mod, "run_session", _fake_run_session)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=arm,
        run_dir=run_dir,
        run_id=f"TB4-R1-CODEX-{arm.value}-006",
        provider=_mock_provider(),
        workers_count=2,
        wall_timeout_sec=30,
        cold_start_barrier_timeout_sec=0.1,
        watchdog_interval_sec=0.05,
        skip_verifier=True,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec))
    orch_box.append(orch)
    res = orch.run()

    # w1 was called exactly once (no retry spin), isolated cleanly, and w2 completed the run.
    assert calls["w1"] == 1
    assert calls["w2"] == 1
    assert res.run_state.status == RunStatus.COMPLETED
    assert res.run_state.pause_reason is None
    workers = _workers_by_id(res.run_state)
    assert workers["w1"].status == WorkerStatus.ISOLATED
    assert workers["w1"].pause_reason == PauseReason.WORKER_ISOLATED
    assert workers["w2"].status == WorkerStatus.DONE
    assert any(
        w.code == "worker_isolated" and f"session_paused:{pause_kind}" in w.message
        for w in res.run_state.warnings
    )

    # Confirm the board recorded w1's task release before w2 claimed and finished it.
    board = BoardService(run_dir / BOARD_DB_FILENAME)
    try:
        release_events = [
            ev for ev in board.list_events(action=BoardEventAction.RELEASE) if ev.task_id == task_id_box[0]
        ]
        assert len(release_events) == 1
        assert f"session_paused:{pause_kind}" in release_events[0].detail
        task = board.get_task(task_id_box[0])
        assert task is not None and task.status == BoardTaskStatus.DONE
    finally:
        board.close()


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
@pytest.mark.parametrize("pause_kind", ["rejected", "incomplete"])
def test_all_workers_rejected_or_incomplete_real_run_session_fails_with_zero_prompt_spam(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arm: Arm,
    pause_kind: str,
) -> None:
    """End-to-end with real `run_session`: all workers failing on rejected/incomplete exit in 1 call each."""
    _patch_fake_runtimes(monkeypatch)
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / f"run-all-iso-{arm.value}-{pause_kind}"

    call_counts: dict[str, int] = {}
    lock = threading.Lock()

    def _transport_factory(wid: str):
        def _transport(_prov: Provider, _sid: str, _body: str, _obs: dict[str, Any]) -> dict[str, Any]:
            with lock:
                call_counts[wid] = call_counts.get(wid, 0) + 1
            if pause_kind == "rejected":
                raise ProviderError("rejected", "HTTP 400 invalid_request_error")
            raise ProviderError("incomplete", "response.incomplete: max_output_tokens", retryable=False)

        return _transport

    cfg = RunConfig(
        task_dir=task_dir,
        arm=arm,
        run_dir=run_dir,
        run_id=f"TB4-R1-CODEX-{arm.value}-007",
        provider=_mock_provider(max_retries=0, max_incomplete_retries=0),
        workers_count=2,
        wall_timeout_sec=30,
        cold_start_barrier_timeout_sec=0.1,
        watchdog_interval_sec=0.05,
        skip_verifier=True,
        transport_factory=_transport_factory,
        wait=lambda _s: None,
    )

    t0 = time.monotonic()
    res = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec)).run()
    elapsed = time.monotonic() - t0

    assert elapsed < 10.0
    assert res.run_state.status == RunStatus.FAILED
    assert res.run_state.pause_reason == PauseReason.WORKER_ISOLATED

    # Bounded attempts: exactly 1 provider call per worker, zero continuation prompt spam.
    assert call_counts == {"w1": 1, "w2": 1}
    workers = _workers_by_id(res.run_state)
    for wid in ("w1", "w2"):
        assert workers[wid].status == WorkerStatus.ISOLATED
        assert workers[wid].pause_reason == PauseReason.WORKER_ISOLATED
        assert _read_checkpoint_user_message_count(run_dir, wid) == 1

    iso_warnings = [w for w in res.run_state.warnings if w.code == "worker_isolated"]
    assert len(iso_warnings) == 2
    assert all(f"session_paused:{pause_kind}" in w.message for w in iso_warnings)


@pytest.mark.parametrize(
    ("pause_value", "phase_value", "expected_detail"),
    [
        ("context_length", "model", "session_paused:context_length"),
        ("incompatible_history", "model", "session_paused:incompatible_history"),
        ("transient", "model", "session_paused:transient"),
        (None, "model", "session_paused:model"),
    ],
)
def test_other_non_complete_session_pauses_isolate_without_spinning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pause_value: str | None,
    phase_value: str,
    expected_detail: str,
) -> None:
    """Any other non-complete `run_session` return must isolate immediately rather than spinning."""
    _patch_fake_runtimes(monkeypatch)
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / f"run-other-pause-{pause_value or 'none'}"

    session_calls = 0

    def _fake_run_session(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        nonlocal session_calls
        session_calls += 1
        return {
            "turns": 0,
            "total_tokens": 0,
            "phase": phase_value,
            "pause": pause_value,
            "warnings": [],
        }

    monkeypatch.setattr(orch_mod, "run_session", _fake_run_session)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.GIT,
        run_dir=run_dir,
        run_id="TB4-R1-CODEX-Git-008",
        provider=_mock_provider(),
        workers_count=1,
        wall_timeout_sec=30,
        watchdog_interval_sec=0.05,
        skip_verifier=True,
    )
    res = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec)).run()

    assert session_calls == 1
    assert res.run_state.status == RunStatus.FAILED
    assert res.run_state.pause_reason == PauseReason.WORKER_ISOLATED
    workers = _workers_by_id(res.run_state)
    assert workers["w1"].status == WorkerStatus.ISOLATED
    assert workers["w1"].pause_reason == PauseReason.WORKER_ISOLATED
    assert any(w.code == "worker_isolated" and expected_detail in w.message for w in res.run_state.warnings)
