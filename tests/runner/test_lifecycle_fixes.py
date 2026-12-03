"""Targeted unit tests for TB4-R1-4.1 lifecycle, cancellation, token-fuse, race, barrier, and CLI fixes."""

from __future__ import annotations

import contextlib
import json
import socket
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
from pf_runner.contracts import (
    RUN_STATE_FILENAME,
    SUMMARY_FILENAME,
    VERIFIER_DIRNAME,
    Arm,
    IntegrityWarning,
    OutcomeMetrics,
    PauseReason,
    RunMode,
    RunState,
    RunStatus,
    SummaryMetrics,
    utc_now_iso,
)
from pf_runner.host_provider import (
    Provider,
    ProviderError,
    RequestCancelled,
    read_responses_stream,
    read_stream,
    send,
    send_with_retry,
)
from pf_runner.orchestrator import (
    RUN_CONFIG_FILENAME,
    MultiWorkerOrchestrator,
    RunConfig,
    RunResult,
)

# ---------------------------------------------------------------------------
# Helpers for fast, deterministic orchestrator unit tests (no Docker needed)
# ---------------------------------------------------------------------------


def _local_provider(port: int = 9, *, protocol: str = "chat_completions") -> Provider:
    return Provider(
        provider="mock",
        endpoint=f"http://127.0.0.1:{port}/v1/chat/completions",
        model="deepseek-v4.1-flash",
        api_key_env="PF_TEST_API_KEY",
        reasoning_effort="high",
        context_window=200_000,
        protocol=protocol,
        allow_insecure_local=True,
        connect_timeout_seconds=15.0,
        timeout_seconds=30.0,
        max_request_seconds=60.0,
    )


def _make_fake_task_dir(tmp_path: Path) -> Path:
    task_dir = tmp_path / "fake-task"
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "task.toml").write_text('version = "1.0"\n', encoding="utf-8")
    (task_dir / "instruction.md").write_text("Solve the synthetic task.\n", encoding="utf-8")
    return task_dir


def _make_fake_spec(task_dir: Path) -> Any:
    return SimpleNamespace(
        slug="synthetic-task",
        task_dir=task_dir,
        instruction_text="Solve the synthetic task.",
        workdir="/app",
        artifacts=(),
    )


class _FakeAdapter:
    def __init__(
        self,
        spec: Any,
        *,
        on_verify: Callable[[], None] | None = None,
    ) -> None:
        self._spec = spec
        self._on_verify = on_verify

    def load_task(self, _task_dir: Path) -> Any:
        return self._spec

    def verify_workspace(self, *_args: Any, **_kwargs: Any) -> VerificationResult:
        if self._on_verify is not None:
            self._on_verify()
        return VerificationResult(
            exit_code=0,
            reward=1.0,
            verified=True,
            ctrf_passed=3,
            ctrf_failed=0,
            ctrf_skipped=0,
            ctrf_total=3,
        )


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

    def is_container_alive(self) -> bool:
        return True

    def compaction_snapshot(self) -> str:
        return "clean"


class _FakeRuntime:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.closed = False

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
        (dest / "out.txt").write_text("ok\n", encoding="utf-8")

    def stop_worker(self, _wid: str, *, isolated: bool = False) -> None:
        _ = isolated

    def close(self) -> None:
        self.closed = True


# ---------------------------------------------------------------------------
# 1. P0-1: In-flight HTTP send() / read_stream() / read_responses_stream() cancellation
# ---------------------------------------------------------------------------


def test_send_cancels_promptly_while_waiting_for_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PF_TEST_API_KEY", "test-secret")
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(1)

    release_srv = threading.Event()
    accepted = threading.Event()

    def _server() -> None:
        conn, _ = srv.accept()
        accepted.set()
        try:
            conn.recv(4096)
            # Deliberately hang before sending any HTTP headers (simulates stalled TTFB).
            release_srv.wait(timeout=10.0)
        finally:
            conn.close()
            srv.close()

    t = threading.Thread(target=_server, daemon=True)
    t.start()

    cancel_flag = threading.Event()

    def _trigger_cancel() -> None:
        accepted.wait(timeout=2.0)
        time.sleep(0.15)
        cancel_flag.set()

    threading.Thread(target=_trigger_cancel, daemon=True).start()

    t0 = time.monotonic()
    try:
        with pytest.raises(RequestCancelled, match="request cancelled"):
            send(_local_provider(port), "sess-1", '{"messages":[]}', {}, should_cancel=cancel_flag.is_set)
        elapsed = time.monotonic() - t0
        assert elapsed < 1.5, f"Expected prompt cancellation during TTFB wait, took {elapsed:.2f}s"
    finally:
        release_srv.set()
        t.join(timeout=2.0)


def test_send_cancels_promptly_mid_chunked_sse_stream_and_preserves_normal_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PF_TEST_API_KEY", "test-secret")

    # Part A: hanging mid-stream chunked SSE cancels promptly with partial response.
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(1)

    release_srv = threading.Event()
    sent_first = threading.Event()

    def _hanging_sse_server() -> None:
        conn, _ = srv.accept()
        try:
            conn.recv(4096)
            chunk = (
                b'data: {"id":"c1","choices":[{"index":0,"delta":{"content":"partial-"}}]}\n\n'
            )
            header = (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/event-stream\r\n"
                b"Transfer-Encoding: chunked\r\n"
                b"Connection: close\r\n\r\n"
            )
            conn.sendall(header + f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
            sent_first.set()
            release_srv.wait(timeout=10.0)
        finally:
            conn.close()
            srv.close()

    t = threading.Thread(target=_hanging_sse_server, daemon=True)
    t.start()

    cancel_flag = threading.Event()

    def _trigger_cancel() -> None:
        sent_first.wait(timeout=2.0)
        time.sleep(0.15)
        cancel_flag.set()

    threading.Thread(target=_trigger_cancel, daemon=True).start()

    t0 = time.monotonic()
    try:
        with pytest.raises(RequestCancelled) as exc_info:
            send(_local_provider(port), "sess-1", '{"messages":[]}', {}, should_cancel=cancel_flag.is_set)
        elapsed = time.monotonic() - t0
        assert elapsed < 1.5, f"Expected prompt cancellation mid-SSE, took {elapsed:.2f}s"
        assert exc_info.value.kind == "interrupted"
        assert exc_info.value.retryable is False
        assert exc_info.value.partial_response is not None
        assert exc_info.value.partial_response["content"] == "partial-"
    finally:
        release_srv.set()
        t.join(timeout=2.0)

    # Part B: normal chunked SSE stream with should_cancel=False completes cleanly without corruption.
    srv2 = socket.socket()
    srv2.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv2.bind(("127.0.0.1", 0))
    port2 = srv2.getsockname()[1]
    srv2.listen(1)

    def _ok_sse_server() -> None:
        conn, _ = srv2.accept()
        try:
            conn.recv(4096)
            body1 = b'data: {"choices":[{"index":0,"delta":{"content":"hello "}}]}\n\n'
            body2 = (
                b'data: {"choices":[{"index":0,"delta":{"content":"world"},"finish_reason":"stop"}],'
                b'"usage":{"prompt_tokens":10,"completion_tokens":5}}\n\n'
                b"data: [DONE]\n\n"
            )
            header = (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/event-stream\r\n"
                b"Transfer-Encoding: chunked\r\n"
                b"Connection: close\r\n\r\n"
            )
            conn.sendall(header)
            conn.sendall(f"{len(body1):x}\r\n".encode() + body1 + b"\r\n")
            time.sleep(0.05)
            conn.sendall(f"{len(body2):x}\r\n".encode() + body2 + b"\r\n0\r\n\r\n")
        finally:
            conn.close()
            srv2.close()

    t2 = threading.Thread(target=_ok_sse_server, daemon=True)
    t2.start()
    try:
        observed: dict[str, Any] = {}
        msg = send(_local_provider(port2), "sess-ok", '{"messages":[]}', observed, should_cancel=lambda: False)
        assert msg["content"] == "hello world"
        assert observed["done"] is True
        assert observed["finish"] == "stop"
    finally:
        t2.join(timeout=2.0)


def test_read_stream_and_responses_stream_and_retry_cancellation() -> None:
    cancel = {"flag": False}

    def _chat_gen():
        yield b'data: {"choices":[{"index":0,"delta":{"content":"abc"}}]}\n'
        yield b"\n"
        cancel["flag"] = True
        yield b'data: {"choices":[{"index":0,"delta":{"content":"def"}}]}\n'

    with pytest.raises(RequestCancelled) as exc_chat:
        read_stream(_chat_gen(), {}, should_cancel=lambda: cancel["flag"])
    assert exc_chat.value.partial_response is not None
    assert exc_chat.value.partial_response["content"] == "abc"

    cancel["flag"] = False

    def _resp_gen():
        yield b"event: response.output_text.delta\n"
        yield b'data: {"type":"response.output_text.delta","delta":"xyz"}\n'
        yield b"\n"
        cancel["flag"] = True
        yield b"event: response.output_text.delta\n"

    with pytest.raises(RequestCancelled) as exc_resp:
        read_responses_stream(_resp_gen(), {}, should_cancel=lambda: cancel["flag"])
    assert exc_resp.value.partial_response is not None
    assert exc_resp.value.partial_response["content"] == "xyz"

    # send_with_retry must NOT retry RequestCancelled and must forward should_cancel.
    calls = 0
    seen_cancel_arg = False

    def _cancellable_transport(
        _p: Provider,
        _sid: str,
        _body: str,
        _obs: dict[str, Any],
        *,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        nonlocal calls, seen_cancel_arg
        calls += 1
        seen_cancel_arg = should_cancel is not None
        raise RequestCancelled("request cancelled")

    with pytest.raises(RequestCancelled):
        send_with_retry(
            _local_provider(),
            "sess-r",
            "{}",
            {},
            transport=_cancellable_transport,
            should_cancel=lambda: False,
        )
    assert calls == 1
    assert seen_cancel_arg is True

    # send_with_retry cancels during transient retry wait without extra attempts.
    retry_calls = 0
    cancel_after_first = {"flag": False}

    def _transient_then_cancel(_p: Provider, _sid: str, _body: str, _obs: dict[str, Any]) -> dict[str, Any]:
        nonlocal retry_calls
        retry_calls += 1
        raise ProviderError("transient", "503", retryable=True)

    def _wait_and_cancel(_delay: float) -> None:
        cancel_after_first["flag"] = True

    with pytest.raises(RequestCancelled):
        send_with_retry(
            _local_provider(),
            "sess-r2",
            "{}",
            {},
            transport=_transient_then_cancel,
            wait=_wait_and_cancel,
            should_cancel=lambda: cancel_after_first["flag"],
        )
    assert retry_calls == 1


# ---------------------------------------------------------------------------
# 2. P0-2: Live on_progress -> mid-session max_total_tokens fuse trigger
# ---------------------------------------------------------------------------


def test_orchestrator_live_on_progress_triggers_mid_session_token_fuse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-fuse"

    monkeypatch.setattr(orch_mod, "GitRuntime", _FakeRuntime)

    mid_session_stopped = threading.Event()
    observed_on_progress_passed = False

    def _fake_run_session(
        _directory: Any,
        _provider: Provider,
        _workspace: Any,
        task: str | None = None,
        *,
        pause_requested: Callable[[], bool] | None = None,
        on_progress: Callable[[int, int], None] | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        nonlocal observed_on_progress_passed
        _ = task
        observed_on_progress_passed = on_progress is not None
        assert on_progress is not None
        assert pause_requested is not None
        # Turn 1: below ceiling (10_000).
        on_progress(1, 4_000)
        assert not pause_requested()
        # Turn 2: crosses max_total_tokens=10_000 mid-session!
        on_progress(2, 12_000)
        # Orchestrator must trip TOKEN_FUSE immediately while still inside run_session!
        if pause_requested():
            mid_session_stopped.set()
        return {
            "turns": 2,
            "total_tokens": 12_000,
            "phase": "model",
            "pause": str(PauseReason.OPERATOR_STOP),
            "warnings": [
                IntegrityWarning(
                    code="session_test_warning",
                    message="Synthetic session warning",
                    expected="a",
                    actual="b",
                ).to_dict()
            ],
        }

    monkeypatch.setattr(orch_mod, "run_session", _fake_run_session)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.GIT,
        run_dir=run_dir,
        run_id="TB4-R1-4.1-Git-001",
        provider=_local_provider(),
        workers_count=1,
        wall_timeout_sec=30,
        max_total_tokens=10_000,
        skip_verifier=True,
        watchdog_interval_sec=0.05,
    )
    res = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec)).run()

    assert observed_on_progress_passed is True
    assert mid_session_stopped.is_set()
    assert res.run_state.status == RunStatus.PAUSED
    assert res.run_state.pause_reason == PauseReason.TOKEN_FUSE
    assert res.run_state.workers[0].turns == 2
    assert res.run_state.workers[0].total_tokens == 12_000
    # P2-1: session warnings propagated into run_state.json (deduplicated).
    codes = [w.code for w in res.run_state.warnings]
    assert codes.count("session_test_warning") == 1


# ---------------------------------------------------------------------------
# 3. P0-3: summary.json & verification.json exist on disk BEFORE terminal run_state.json
# ---------------------------------------------------------------------------


def test_terminal_run_state_written_only_after_verification_and_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-order"

    monkeypatch.setattr(orch_mod, "GitRuntime", _FakeRuntime)

    def _fake_run_session(
        _directory: Any,
        _provider: Provider,
        _workspace: Any,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        # Let worker exit on wall timeout -> CAP_REACHED triggers verifier + summary!
        time.sleep(0.25)
        return {"turns": 1, "total_tokens": 500, "phase": "model", "pause": str(PauseReason.WALL_TIMEOUT), "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _fake_run_session)

    status_during_verify: list[str] = []
    files_when_terminal_state_written: dict[str, bool] = {}

    def _on_verify() -> None:
        raw = json.loads((run_dir / RUN_STATE_FILENAME).read_text(encoding="utf-8"))
        status_during_verify.append(str(raw["status"]))

    orig_atomic_write = orch_mod._atomic_write_text

    def _spy_atomic_write(path: Path, text: str) -> None:
        if path == run_dir / RUN_STATE_FILENAME:
            parsed = json.loads(text)
            if parsed.get("status") in (str(RunStatus.COMPLETED), str(RunStatus.CAP_REACHED)):
                files_when_terminal_state_written["verification_exists"] = (
                    run_dir / VERIFIER_DIRNAME / "verification.json"
                ).is_file()
                files_when_terminal_state_written["summary_exists"] = (run_dir / SUMMARY_FILENAME).is_file()
        orig_atomic_write(path, text)

    monkeypatch.setattr(orch_mod, "_atomic_write_text", _spy_atomic_write)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.GIT,
        run_dir=run_dir,
        run_id="TB4-R1-4.1-Git-002",
        provider=_local_provider(),
        workers_count=1,
        wall_timeout_sec=1,
        skip_verifier=False,
        watchdog_interval_sec=0.05,
    )
    res = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec, on_verify=_on_verify)).run()

    assert res.run_state.status == RunStatus.CAP_REACHED
    # During Harbor verification, run_state.json MUST still be "running" (never premature cap_reached).
    assert status_during_verify == [str(RunStatus.RUNNING)]
    # At the exact instant terminal run_state.json is atomically written, BOTH files ALREADY exist on disk!
    assert files_when_terminal_state_written == {
        "verification_exists": True,
        "summary_exists": True,
    }


# ---------------------------------------------------------------------------
# 4. P1-4: Cold-start barrier timeout releases w2 with guidance prompt
# ---------------------------------------------------------------------------


def test_cold_start_barrier_timeout_releases_peer_worker_with_guidance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-barrier"

    monkeypatch.setattr(orch_mod, "GitRuntime", _FakeRuntime)

    w1_started = threading.Event()
    w2_started = threading.Event()
    captured_prompts: dict[str, str] = {}
    lock = threading.Lock()

    def _fake_run_session(
        directory: Any,
        _provider: Provider,
        _workspace: Any,
        task: str | None = None,
        *,
        pause_requested: Callable[[], bool] | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        wid = Path(directory).name
        with lock:
            if wid not in captured_prompts and task is not None:
                captured_prompts[wid] = task
        if wid == "w1":
            w1_started.set()
            # Simulate w1 taking a long time without posting any board tasks yet.
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not w2_started.is_set():
                if pause_requested is not None and pause_requested():
                    break
                time.sleep(0.02)
            return {"turns": 1, "total_tokens": 100, "phase": "complete", "pause": None, "warnings": []}
        # w2 should be released after cold_start_barrier_timeout_sec=0.3s!
        w2_started.set()
        return {"turns": 1, "total_tokens": 100, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _fake_run_session)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.GIT,
        run_dir=run_dir,
        run_id="TB4-R1-4.1-Git-003",
        provider=_local_provider(),
        workers_count=2,
        wall_timeout_sec=3,
        cold_start_barrier_timeout_sec=0.3,
        max_idle_completions=0,
        skip_verifier=True,
        watchdog_interval_sec=0.05,
    )
    t0 = time.monotonic()
    MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec)).run()
    elapsed = time.monotonic() - t0

    assert w1_started.is_set()
    assert w2_started.is_set(), "w2 should have been released when cold-start barrier elapsed"
    assert elapsed < 2.8, f"Expected w2 release well before wall_timeout, took {elapsed:.2f}s"
    assert "first 1-2 quick exploration turns" in captured_prompts["w1"]
    assert "cold-start wait elapsed" in captured_prompts["w2"]
    assert "board list" in captured_prompts["w2"]
    assert "without duplicating Worker 1's work" in captured_prompts["w2"]


# ---------------------------------------------------------------------------
# 5. P2-1: --resume --wall-timeout-sec preserves original wall_timeout_sec
# ---------------------------------------------------------------------------


def test_resume_wall_timeout_override_preserves_original_run_config_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-resume-timeout"

    monkeypatch.setattr(orch_mod, "GitRuntime", _FakeRuntime)

    def _instant_session(
        _directory: Any,
        _provider: Provider,
        _workspace: Any,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        return {"turns": 1, "total_tokens": 100, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _instant_session)

    # Initial run with wall_timeout_sec=1200.
    cfg1 = RunConfig(
        task_dir=task_dir,
        arm=Arm.GIT,
        run_dir=run_dir,
        run_id="TB4-R1-4.1-Git-004",
        provider=_local_provider(),
        workers_count=1,
        wall_timeout_sec=1200,
        max_idle_completions=0,
        skip_verifier=True,
        watchdog_interval_sec=0.05,
    )
    MultiWorkerOrchestrator(cfg1, adapter=_FakeAdapter(spec)).run()
    saved_cfg_1 = json.loads((run_dir / RUN_CONFIG_FILENAME).read_text(encoding="utf-8"))
    assert saved_cfg_1["wall_timeout_sec"] == 1200

    # Short smoke resume with --wall-timeout-sec 10 MUST NOT clobber original 1200!
    cfg2 = RunConfig(
        task_dir=task_dir,
        arm=Arm.GIT,
        run_dir=run_dir,
        run_id="TB4-R1-4.1-Git-004",
        provider=_local_provider(),
        workers_count=1,
        wall_timeout_sec=10,
        max_idle_completions=0,
        resume=True,
        skip_verifier=True,
        watchdog_interval_sec=0.05,
    )
    MultiWorkerOrchestrator(cfg2, adapter=_FakeAdapter(spec)).run()
    saved_cfg_2 = json.loads((run_dir / RUN_CONFIG_FILENAME).read_text(encoding="utf-8"))
    assert saved_cfg_2["wall_timeout_sec"] == 1200
    assert saved_cfg_2["last_resume_wall_timeout_sec"] == 10

    # Subsequent CLI `--resume <run_dir>` without `--wall-timeout-sec` recovers original 1200!
    seen_cfgs: list[RunConfig] = []

    def _fake_run_multi_worker(c: RunConfig) -> RunResult:
        seen_cfgs.append(c)
        rs = RunState(
            run_id=c.run_id,
            task_slug="synthetic-task",
            arm=c.arm,
            mode=RunMode.TRACK_A,
            status=RunStatus.COMPLETED,
            workers_count=c.workers_count,
            model=c.provider.model,
            provider=c.provider.provider,
            git_commit_short="1234567",
            wall_timeout_sec=c.wall_timeout_sec,
        )
        sm = SummaryMetrics(
            run_id=c.run_id,
            task_slug="synthetic-task",
            arm=c.arm,
            mode=RunMode.TRACK_A,
            status=RunStatus.COMPLETED,
            workers_count=c.workers_count,
            model=c.provider.model,
            provider=c.provider.provider,
            git_commit_short="1234567",
            started_at=utc_now_iso(),
            outcome=OutcomeMetrics(reward=1.0, verified=True, cap_reached=False),
        )
        return RunResult(run_dir=c.run_dir, run_state=rs, summary=sm, summary_path=c.run_dir / SUMMARY_FILENAME)

    monkeypatch.setattr(cli_mod, "run_multi_worker", _fake_run_multi_worker)
    rc = cli_mod.main(["--resume", str(run_dir), "--json"])
    assert rc == 0
    assert len(seen_cfgs) == 1
    assert seen_cfgs[0].wall_timeout_sec == 1200


# ---------------------------------------------------------------------------
# 6. P2-3: CLI exit code returns 0 on COMPLETED and CAP_REACHED, 2 otherwise
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "pause_reason", "expected_rc"),
    [
        (RunStatus.COMPLETED, None, 0),
        (RunStatus.CAP_REACHED, PauseReason.WALL_TIMEOUT, 0),
        (RunStatus.FAILED, PauseReason.WORKSPACE_ERROR, 2),
        (RunStatus.HOLD, PauseReason.USAGE_LIMIT, 2),
        (RunStatus.PAUSED, PauseReason.OPERATOR_STOP, 2),
    ],
)
def test_cli_exit_codes_for_terminal_and_paused_statuses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status: RunStatus,
    pause_reason: PauseReason | None,
    expected_rc: int,
) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    run_dir = tmp_path / f"run-{status}"

    def _fake_run_multi_worker(c: RunConfig) -> RunResult:
        rs = RunState(
            run_id=c.run_id,
            task_slug="synthetic-task",
            arm=c.arm,
            mode=RunMode.TRACK_A,
            status=status,
            pause_reason=pause_reason,
            workers_count=c.workers_count,
            model=c.provider.model,
            provider=c.provider.provider,
            git_commit_short="1234567",
            wall_timeout_sec=c.wall_timeout_sec,
        )
        sm = SummaryMetrics(
            run_id=c.run_id,
            task_slug="synthetic-task",
            arm=c.arm,
            mode=RunMode.TRACK_A,
            status=status,
            workers_count=c.workers_count,
            model=c.provider.model,
            provider=c.provider.provider,
            git_commit_short="1234567",
            started_at=utc_now_iso(),
            outcome=OutcomeMetrics(
                reward=1.0 if status == RunStatus.COMPLETED else 0.0,
                verified=status in (RunStatus.COMPLETED, RunStatus.CAP_REACHED),
                cap_reached=(status == RunStatus.CAP_REACHED),
            ),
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
            "TB4-R1-4.1-PF-001",
            "--json",
        ]
    )
    assert rc == expected_rc


def test_orchestrator_cancels_in_flight_http_request_on_wall_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end check: real send() blocked on hanging server cancels cleanly on wall_timeout."""
    import sqlite3

    monkeypatch.setenv("PF_TEST_API_KEY", "test-secret")
    monkeypatch.setattr(orch_mod, "GitRuntime", _FakeRuntime)

    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(2)

    release_srv = threading.Event()
    conns: list[socket.socket] = []

    def _hanging_server() -> None:
        srv.settimeout(0.2)
        while not release_srv.is_set():
            try:
                c, _ = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            conns.append(c)
            with contextlib.suppress(OSError):
                c.recv(4096)
        for c in conns:
            c.close()
        srv.close()

    t = threading.Thread(target=_hanging_server, daemon=True)
    t.start()

    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-cancel-e2e"

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.GIT,
        run_dir=run_dir,
        run_id="TB4-R1-4.1-Git-005",
        provider=_local_provider(port),
        workers_count=1,
        wall_timeout_sec=1,
        shutdown_grace_sec=5.0,
        skip_verifier=True,
        watchdog_interval_sec=0.05,
    )
    t0 = time.monotonic()
    try:
        res = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec)).run()
    finally:
        release_srv.set()
        t.join(timeout=2.0)

    elapsed = time.monotonic() - t0
    assert elapsed < 4.0, f"Orchestrator failed to cancel in-flight HTTP request promptly ({elapsed:.2f}s)"
    assert res.run_state.status == RunStatus.CAP_REACHED
    assert res.run_state.pause_reason == PauseReason.WALL_TIMEOUT
    assert (run_dir / SUMMARY_FILENAME).is_file()
    persisted_state = RunState.from_json((run_dir / RUN_STATE_FILENAME).read_text(encoding="utf-8"))
    assert persisted_state.status == RunStatus.CAP_REACHED

    # Ensure zero attempts remain stuck in 'in_flight'.
    sdb = run_dir / "workers" / "w1" / "session.sqlite3"
    assert sdb.is_file()
    conn = sqlite3.connect(str(sdb))
    try:
        in_flight = conn.execute("SELECT COUNT(*) FROM attempts WHERE status = 'in_flight'").fetchone()[0]
        interrupted = conn.execute("SELECT COUNT(*) FROM attempts WHERE status = 'interrupted'").fetchone()[0]
    finally:
        conn.close()
    assert in_flight == 0
    assert interrupted >= 1

