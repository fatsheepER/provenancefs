"""Regression tests for TB4-R1-4.1-002 orchestrator, host_loop, and metrics fixes."""

from __future__ import annotations

import json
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
from pf_core.contracts import STORE_DB_FILENAME
from pf_core.store import Store
from pf_runner.contracts import (
    PF_STATE_DIRNAME,
    RUN_STATE_FILENAME,
    SESSION_DB_FILENAME,
    WORKERS_DIRNAME,
    Arm,
    PauseReason,
    RunMode,
    RunState,
    RunStatus,
)
from pf_runner.host_archive import archive, encode, event, save
from pf_runner.host_loop import _record_tool, _sleep_interruptible, run_session
from pf_runner.host_provider import Provider, ProviderError, RequestCancelled
from pf_runner.metrics import (
    _canonicalize_build_sim_cmd,
    _count_stale_mentions,
    _is_build_or_sim_cmd,
    collect_summary_metrics,
)
from pf_runner.orchestrator import (
    DEFAULT_COLD_START_BARRIER_TIMEOUT_SEC,
    RUN_CONFIG_FILENAME,
    MultiWorkerOrchestrator,
    RunConfig,
    _build_peer_kickoff_prompt,
    _build_worker_initial_prompt,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mock_provider() -> Provider:
    return Provider(
        provider="mock",
        endpoint="http://127.0.0.1:9/v1/chat/completions",
        model="deepseek-v4.1-flash",
        api_key_env="PF_TEST_API_KEY",
        reasoning_effort="high",
        context_window=200_000,
        protocol="chat_completions",
        allow_insecure_local=True,
    )


def _make_fake_task_dir(tmp_path: Path) -> Path:
    task_dir = tmp_path / "fake-task"
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "task.toml").write_text('version = "1.0"\n', encoding="utf-8")
    (task_dir / "instruction.md").write_text("Solve the benchmark task.\n", encoding="utf-8")
    return task_dir


def _make_fake_spec(task_dir: Path, *, workdir: str = "/app") -> Any:
    return SimpleNamespace(
        slug="synthetic-task",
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
    def __init__(self, wid: str = "w1", *, outputs: dict[str, dict[str, Any]] | None = None) -> None:
        self.identity = {"kind": "fake", "worker": wid}
        self._outputs = outputs or {}

    def compaction_status(self) -> str:
        return "clean"

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "bash":
            cmd = str(arguments.get("command") or "")
            if cmd in self._outputs:
                return dict(self._outputs[cmd])
            return {"exit_code": 0, "output": f"ran:{cmd}"}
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

    def stop_worker(self, _wid: str, *, isolated: bool = False) -> None:
        _ = isolated

    def close(self) -> None:
        return None


def _make_tool_call(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": encode(args)},
    }


def _insert_receipt(
    db: Any,
    logical_id: str,
    call_id: str,
    name: str,
    args: dict[str, Any],
    result: dict[str, Any],
) -> None:
    db.execute(
        "INSERT INTO receipts(logical_id, call_id, name, arguments, result) VALUES(?, ?, ?, ?, ?)",
        (logical_id, call_id, name, json.dumps(args), json.dumps(result)),
    )


# ---------------------------------------------------------------------------
# 1. Cold-start barrier default (300s), tightened peer prompt, workspace storage hint
# ---------------------------------------------------------------------------


def test_cold_start_barrier_default_and_prompts(tmp_path: Path) -> None:
    assert DEFAULT_COLD_START_BARRIER_TIMEOUT_SEC == 300.0

    cfg = RunConfig(
        task_dir=tmp_path,
        arm=Arm.PF,
        run_dir=tmp_path / "run",
        run_id="TB4-R1-4.1-PF-003",
        provider=_mock_provider(),
    )
    assert cfg.cold_start_barrier_timeout_sec == 300.0

    parser = cli_mod.build_parser()
    parsed = parser.parse_args(["--task", "dummy", "--arm", "pf", "--run-dir", str(tmp_path / "run")])
    assert parsed.cold_start_barrier_timeout_sec == 300.0

    peer_timeout_prompt = _build_peer_kickoff_prompt(worker_index=2, workers_count=3, barrier_timed_out=True)
    assert "cold-start wait elapsed" in peer_timeout_prompt
    assert "MUST run `board list` immediately before posting" in peer_timeout_prompt
    assert "claim an open subtask if any exist" in peer_timeout_prompt
    assert "Do NOT post a monolithic ticket covering the whole task" in peer_timeout_prompt
    assert "without duplicating Worker 1's work" in peer_timeout_prompt

    spec = _make_fake_spec(tmp_path, workdir="/workspace")
    for ws_prompt in ("Git Workspace", "ProvenanceFS Workspace"):
        for widx in (1, 2):
            prompt = _build_worker_initial_prompt(
                spec,
                worker_index=widx,
                workers_count=3,
                workspace_prompt=ws_prompt,
                barrier_timed_out=(widx == 2),
            )
            assert "inside `/workspace` (NOT `/tmp`)" in prompt
            assert "ephemeral paths outside `/workspace` are lost if the container is recreated on resume" in prompt


# ---------------------------------------------------------------------------
# 2. `--resume` preserves original `wall_timeout_sec` in BOTH run_state.json & run_config.json
# ---------------------------------------------------------------------------


def test_resume_preserves_original_wall_timeout_in_run_state_and_run_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-resume-state-timeout"
    monkeypatch.setattr(orch_mod, "GitRuntime", _FakeRuntime)

    def _instant_session(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"turns": 1, "total_tokens": 50, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _instant_session)

    # Initial run with 1200s wall timeout.
    cfg1 = RunConfig(
        task_dir=task_dir,
        arm=Arm.GIT,
        run_dir=run_dir,
        run_id="TB4-R1-4.1-Git-003",
        provider=_mock_provider(),
        workers_count=1,
        wall_timeout_sec=1200,
        max_idle_completions=0,
        skip_verifier=True,
        watchdog_interval_sec=0.05,
    )
    res1 = MultiWorkerOrchestrator(cfg1, adapter=_FakeAdapter(spec)).run()
    assert res1.run_state.wall_timeout_sec == 1200

    # Short smoke resume (`--wall-timeout-sec 10`) must NOT clobber run_state.json:wall_timeout_sec!
    cfg2 = RunConfig(
        task_dir=task_dir,
        arm=Arm.GIT,
        run_dir=run_dir,
        run_id="TB4-R1-4.1-Git-003",
        provider=_mock_provider(),
        workers_count=1,
        wall_timeout_sec=10,
        max_idle_completions=0,
        resume=True,
        skip_verifier=True,
        watchdog_interval_sec=0.05,
    )
    res2 = MultiWorkerOrchestrator(cfg2, adapter=_FakeAdapter(spec)).run()
    saved_state = json.loads((run_dir / RUN_STATE_FILENAME).read_text(encoding="utf-8"))
    saved_cfg = json.loads((run_dir / RUN_CONFIG_FILENAME).read_text(encoding="utf-8"))

    assert res2.run_state.wall_timeout_sec == 1200
    assert saved_state["wall_timeout_sec"] == 1200
    assert saved_cfg["wall_timeout_sec"] == 1200
    assert saved_cfg["last_resume_wall_timeout_sec"] == 10

    # Even if run_config.json is absent on resume, original wall_timeout_sec is recovered from run_state.json.
    (run_dir / RUN_CONFIG_FILENAME).unlink()
    cfg3 = RunConfig(
        task_dir=task_dir,
        arm=Arm.GIT,
        run_dir=run_dir,
        run_id="TB4-R1-4.1-Git-003",
        provider=_mock_provider(),
        workers_count=1,
        wall_timeout_sec=5,
        max_idle_completions=0,
        resume=True,
        skip_verifier=True,
        watchdog_interval_sec=0.05,
    )
    res3 = MultiWorkerOrchestrator(cfg3, adapter=_FakeAdapter(spec)).run()
    saved_state_3 = json.loads((run_dir / RUN_STATE_FILENAME).read_text(encoding="utf-8"))
    saved_cfg_3 = json.loads((run_dir / RUN_CONFIG_FILENAME).read_text(encoding="utf-8"))
    assert res3.run_state.wall_timeout_sec == 1200
    assert saved_state_3["wall_timeout_sec"] == 1200
    assert saved_cfg_3["wall_timeout_sec"] == 1200
    assert saved_cfg_3["last_resume_wall_timeout_sec"] == 5


# ---------------------------------------------------------------------------
# 3. Wall-timeout precedence & actual pause reason attribution in host_loop & orchestrator
# ---------------------------------------------------------------------------


def test_host_loop_wall_timeout_takes_precedence_over_pause_requested(tmp_path: Path) -> None:
    provider = _mock_provider()
    ws = _FakeWorkspace()
    sess_dir = tmp_path / "sess-wall-first"

    def _never_called(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise AssertionError("transport should not be invoked after wall_timeout")

    # Both wall_deadline (0.0s) and pause_requested() (True) are tripped simultaneously.
    state = run_session(
        sess_dir,
        provider,
        ws,
        task="test wall precedence",
        transport=_never_called,
        wait=lambda _s: None,
        wall_timeout_sec=0.0,
        pause_requested=lambda: True,
    )
    assert state["pause"] == str(PauseReason.WALL_TIMEOUT)
    with archive(sess_dir) as db:
        kinds = [r["kind"] for r in db.execute("SELECT kind FROM events ORDER BY id ASC").fetchall()]
    assert "wall_timeout" in kinds
    assert "operator_stop" not in kinds


def test_host_loop_pause_reason_fn_records_actual_reason_across_paths(tmp_path: Path) -> None:
    provider = _mock_provider()
    ws = _FakeWorkspace()

    # Path A: loop-top pause_requested with TOKEN_FUSE reason.
    sess_a = tmp_path / "sess-token-fuse"
    st_a = run_session(
        sess_a,
        provider,
        ws,
        task="token fuse check",
        transport=lambda *_a, **_k: {"role": "assistant", "content": "x"},
        wait=lambda _s: None,
        wall_timeout_sec=60.0,
        pause_requested=lambda: True,
        pause_reason_fn=lambda: str(PauseReason.TOKEN_FUSE),
    )
    assert st_a["pause"] == str(PauseReason.TOKEN_FUSE)
    with archive(sess_a) as db:
        kinds_a = [r["kind"] for r in db.execute("SELECT kind FROM events ORDER BY id ASC").fetchall()]
    assert "token_fuse" in kinds_a
    assert "operator_stop" not in kinds_a

    # Path B: RequestCancelled during transport records USAGE_LIMIT via pause_reason_fn.
    sess_b = tmp_path / "sess-cancel-usage"
    cancel_flag = {"set": False}

    def _cancel_transport(
        _prov: Provider,
        _sid: str,
        _body: str,
        _obs: dict[str, Any],
        *,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        _ = should_cancel
        cancel_flag["set"] = True
        raise RequestCancelled("cancelled due to team hold")

    st_b = run_session(
        sess_b,
        provider,
        ws,
        task="cancel check",
        transport=_cancel_transport,
        wait=lambda _s: None,
        wall_timeout_sec=60.0,
        pause_requested=lambda: cancel_flag["set"],
        pause_reason_fn=lambda: str(PauseReason.USAGE_LIMIT),
    )
    assert st_b["pause"] == str(PauseReason.USAGE_LIMIT)
    with archive(sess_b) as db:
        ev_b = db.execute("SELECT detail FROM events WHERE kind='request_cancelled'").fetchone()
    assert ev_b is not None
    assert json.loads(ev_b["detail"])["pause"] == str(PauseReason.USAGE_LIMIT)

    # Path C: _sleep_interruptible checks wall_deadline BEFORE pause_requested and uses pause_reason_fn.
    past_deadline = time.monotonic() - 1.0
    future_deadline = time.monotonic() + 60.0
    assert (
        _sleep_interruptible(
            1.0,
            wait=time.sleep,
            wall_deadline=past_deadline,
            pause_requested=lambda: True,
            pause_reason_fn=lambda: str(PauseReason.OPERATOR_STOP),
        )
        == str(PauseReason.WALL_TIMEOUT)
    )
    assert (
        _sleep_interruptible(
            1.0,
            wait=time.sleep,
            wall_deadline=future_deadline,
            pause_requested=lambda: True,
            pause_reason_fn=lambda: str(PauseReason.TOKEN_FUSE),
        )
        == str(PauseReason.TOKEN_FUSE)
    )
    assert (
        _sleep_interruptible(
            1.0,
            wait=lambda _s: None,
            wall_deadline=future_deadline,
            pause_requested=lambda: True,
            pause_reason_fn=lambda: str(PauseReason.USAGE_LIMIT),
        )
        == str(PauseReason.USAGE_LIMIT)
    )

    # Path D: transient retry backoff sleep attributes TOKEN_FUSE cleanly.
    sess_d = tmp_path / "sess-backoff"
    backoff_pause = {"flag": False}

    def _transient_transport(*_a: Any, **_k: Any) -> dict[str, Any]:
        # Raise transient error BEFORE pause triggers; pause fires during the backoff wait!
        raise ProviderError("transient", "502", retryable=True)

    def _trigger_pause_during_backoff() -> None:
        time.sleep(0.05)
        backoff_pause["flag"] = True

    threading.Thread(target=_trigger_pause_during_backoff, daemon=True).start()
    st_d = run_session(
        sess_d,
        provider,
        ws,
        task="backoff check",
        transport=_transient_transport,
        wait=time.sleep,
        wall_timeout_sec=60.0,
        pause_requested=lambda: backoff_pause["flag"],
        pause_reason_fn=lambda: str(PauseReason.TOKEN_FUSE),
    )
    assert st_d["pause"] == str(PauseReason.TOKEN_FUSE)
    with archive(sess_d) as db:
        kinds_d = [r["kind"] for r in db.execute("SELECT kind FROM events ORDER BY id ASC").fetchall()]
    assert "retry_wait" in kinds_d
    assert "token_fuse" in kinds_d
    assert "operator_stop" not in kinds_d


def test_host_loop_post_compaction_check_prefers_wall_timeout_and_pause_reason_fn(tmp_path: Path) -> None:
    provider = _mock_provider()
    ws = _FakeWorkspace()
    sess_dir = tmp_path / "sess-post-comp"

    # Seed a checkpoint with >4 messages so Tier-2 compaction triggers on resume.
    with archive(sess_dir) as db, db:
        save(
            db,
            {
                "id": "s-post-comp",
                "origin": provider.identity,
                "provider": provider.identity,
                "workspace": ws.identity,
                "git_commit_short": None,
                "phase": "model",
                "tasks": ["t"],
                "draft_paths": [],
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "u1 " + ("x" * 2000)},
                    {"role": "assistant", "content": "a1 " + ("y" * 2000)},
                    {"role": "user", "content": "u2 " + ("z" * 2000)},
                    {"role": "assistant", "content": "a2 " + ("w" * 2000)},
                ],
                "pending_hash": None,
                "last_prompt_tokens": 5000,
                "last_prompt_msg_count": 5,
                "active_tool": None,
                "queue": [],
                "answer": None,
                "logical_id": "L0",
                "portable_for": None,
                "pause": None,
                "turns": 2,
                "compaction_tier1_count": 0,
                "compaction_tier2_count": 0,
                "compaction_tokens": 0,
                "total_tokens": 5000,
                "warnings": [],
            },
        )

    pause_after_comp = {"flag": False}

    def _comp_transport(_prov: Provider, _sid: str, _body: str, observed: dict[str, Any]) -> dict[str, Any]:
        observed["http_status"] = 200
        observed["done"] = True
        observed["finish"] = "stop"
        observed["usage"] = {"prompt_tokens": 400, "completion_tokens": 100}
        pause_after_comp["flag"] = True
        return {
            "role": "assistant",
            "content": (
                "## 当前目标与子单\na\n"
                "## 已完成改动与产物\nb\n"
                "## 已验证通过与失败项\nc\n"
                "## 已排除的死胡同与约束\nd\n"
                "## 未决问题与下一步\ne\n"
            ),
        }

    st = run_session(
        sess_dir,
        provider,
        ws,
        task=None,
        transport=_comp_transport,
        wait=lambda _s: None,
        compact_threshold_tokens=1_000,
        compact_tail_tokens=200,
        wall_timeout_sec=60.0,
        pause_requested=lambda: pause_after_comp["flag"],
        pause_reason_fn=lambda: str(PauseReason.TOKEN_FUSE),
    )
    assert st["pause"] == str(PauseReason.TOKEN_FUSE)
    with archive(sess_dir) as db:
        ev = db.execute("SELECT kind, detail FROM events WHERE kind='token_fuse'").fetchone()
    assert ev is not None
    assert json.loads(ev["detail"]).get("after") == "compaction"


def test_orchestrator_wall_timeout_records_wall_timeout_not_operator_stop_in_session_db(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-wall-attribution"
    monkeypatch.setattr(orch_mod, "GitRuntime", _FakeRuntime)

    def _slow_transport(
        _prov: Provider,
        _sid: str,
        _body: str,
        observed: dict[str, Any],
        *,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if should_cancel is not None and should_cancel():
                raise RequestCancelled("wall deadline hit")
            time.sleep(0.02)
        observed["http_status"] = 200
        observed["done"] = True
        observed["finish"] = "stop"
        observed["usage"] = {"prompt_tokens": 50, "completion_tokens": 10}
        return {"role": "assistant", "content": "done"}

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.GIT,
        run_dir=run_dir,
        run_id="TB4-R1-4.1-Git-005",
        provider=_mock_provider(),
        workers_count=2,
        wall_timeout_sec=1,
        cold_start_barrier_timeout_sec=0.1,
        skip_verifier=True,
        watchdog_interval_sec=0.05,
        transport=_slow_transport,
        wait=lambda _s: None,
    )
    res = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec)).run()
    assert res.run_state.status == RunStatus.CAP_REACHED
    assert res.run_state.pause_reason == PauseReason.WALL_TIMEOUT

    for wid in ("w1", "w2"):
        sdb = run_dir / WORKERS_DIRNAME / wid / SESSION_DB_FILENAME
        assert sdb.is_file()
        with archive(sdb.parent) as db:
            row = db.execute("SELECT state FROM checkpoint WHERE id=1").fetchone()
            assert row is not None
            ckpt = json.loads(row["state"])
            kinds = [r["kind"] for r in db.execute("SELECT kind FROM events ORDER BY id ASC").fetchall()]
        assert ckpt["pause"] == str(PauseReason.WALL_TIMEOUT), f"{wid} recorded wrong pause: {ckpt['pause']}"
        assert "operator_stop" not in kinds


def test_orchestrator_guards_non_positive_remaining_wall_before_run_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-zero-wall"

    class _SlowPromptRuntime(_FakeRuntime):
        def workspace_prompt(self) -> str:
            # Delay past the 1s wall_deadline right before the `remaining_wall <= 0.0` guard.
            time.sleep(1.1)
            return "Workspace: slow-prompt"

    monkeypatch.setattr(orch_mod, "GitRuntime", _SlowPromptRuntime)

    called = {"count": 0}

    def _spy_run_session(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        called["count"] += 1
        return {"turns": 0, "total_tokens": 0, "phase": "complete", "pause": None, "warnings": []}

    monkeypatch.setattr(orch_mod, "run_session", _spy_run_session)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.GIT,
        run_dir=run_dir,
        run_id="TB4-R1-4.1-Git-006",
        provider=_mock_provider(),
        workers_count=1,
        wall_timeout_sec=1,
        skip_verifier=True,
        watchdog_interval_sec=0.05,
    )
    res = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec)).run()
    assert called["count"] == 0
    assert res.run_state.status == RunStatus.CAP_REACHED
    assert res.run_state.pause_reason == PauseReason.WALL_TIMEOUT


# ---------------------------------------------------------------------------
# 4. Metrics accuracy: stale mentions, compaction_tier1_count, repeated_builds_or_sims, draft_paths
# ---------------------------------------------------------------------------


def test_count_stale_mentions_detects_header_summary_without_double_counting() -> None:
    # Truncated `pf status` header only -> detected!
    header_only = "session: w1 | basis: #2 | head: #3\ndrafts: 1 | stale_artifacts: 2 | stale_commands: 3\n"
    assert _count_stale_mentions(header_only) == (1, 1)

    # Clean `pf status` with zeros -> (0, 0).
    clean_status = (
        "session: w1 | basis: #2 | head: #2\n"
        "drafts: 0 | stale_artifacts: 0 | stale_commands: 0\n"
        "DRAFTS: none\n"
        "STALE ARTIFACTS: none\n"
        "STALE COMMANDS: none\n"
    )
    assert _count_stale_mentions(clean_status) == (0, 0)

    # Full `pf status` with BOTH header summary AND section headers -> NOT double-counted!
    full_status = (
        "session: w1 | basis: #2 | head: #3\n"
        "drafts: 1 | stale_artifacts: 2 | stale_commands: 1\n"
        "STALE ARTIFACTS (2):\n"
        "  results/a.npz@v1\n"
        "  results/b.npz@v1\n"
        "STALE COMMANDS: act_1: python3 sim.py\n"
    )
    assert _count_stale_mentions(full_status) == (1, 1)

    # Full `pf status` with stale_commands + stale_tests in both header and sections -> (0, 2), no double-count.
    with_tests = (
        "drafts: 0 | stale_artifacts: 0 | stale_commands: 1 | stale_tests: 1\n"
        "STALE ARTIFACTS: none\n"
        "STALE COMMANDS: act_1: make\n"
        "STALE TESTS: act_2: pytest\n"
    )
    assert _count_stale_mentions(with_tests) == (0, 2)


def test_compaction_tier1_count_counts_passes_consistently(tmp_path: Path) -> None:
    provider = _mock_provider()
    outputs = {
        "huge": {"exit_code": 0, "output": "H" * 10_000},
        **{f"b{i}": {"exit_code": 0, "output": f"body_{i}_" + ("X" * 2_200)} for i in range(1, 7)},
    }
    ws = _FakeWorkspace(outputs=outputs)
    turn = 0

    def _transport(_prov: Provider, _sid: str, _body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal turn
        turn += 1
        observed["http_status"] = 200
        observed["done"] = True
        if turn == 1:
            observed["finish"] = "tool_calls"
            observed["usage"] = {"prompt_tokens": 42_000, "completion_tokens": 20}
            return {
                "role": "assistant",
                "content": "huge",
                "tool_calls": [_make_tool_call("c0", "bash", {"command": "huge"})],
            }
        if turn <= 7:
            observed["finish"] = "tool_calls"
            observed["usage"] = {"prompt_tokens": 45_000, "completion_tokens": 20}
            return {
                "role": "assistant",
                "content": f"b{turn - 1}",
                "tool_calls": [_make_tool_call(f"c{turn}", "bash", {"command": f"b{turn - 1}"})],
            }
        observed["finish"] = "stop"
        observed["usage"] = {"prompt_tokens": 46_000, "completion_tokens": 20}
        return {"role": "assistant", "content": "done"}

    run_dir = tmp_path / "run-t1"
    w1_dir = run_dir / WORKERS_DIRNAME / "w1"
    st = run_session(
        w1_dir,
        provider,
        ws,
        task="test tier1 pass counting",
        transport=_transport,
        wait=lambda _s: None,
        compact_threshold_tokens=200_000,
        tier1_max_tool_chars=6_000,
        tier1_fold_min_chars=800,
        tier1_keep_recent_tools=2,
        tier1_fold_trigger_tokens=40_000,
        tier1_fold_min_batch_chars=8_000,
    )
    with archive(w1_dir) as db:
        t1_events = db.execute("SELECT detail FROM events WHERE kind='compaction_tier1' ORDER BY id").fetchall()
    # 1 single-tool truncation event (turn 1 `huge`) + 1 batch fold event == 2 (1:1 with compaction_tier1_count)!
    assert len(t1_events) == 2
    ev_details = [json.loads(r["detail"]) for r in t1_events]
    assert ev_details[0]["mode"] == "single_tool_truncation"
    assert ev_details[1]["mode"] == "batch_fold"
    assert ev_details[1]["folded_count"] >= 2
    assert st["compaction_tier1_count"] == 2

    # Verify metrics.py reports the exact same pass count (and respects event fallback when checkpoint is lower).
    rs = RunState(
        run_id="TB4-R1-4.1-Git-007",
        task_slug="synthetic-task",
        arm=Arm.GIT,
        mode=RunMode.TRACK_A,
        status=RunStatus.COMPLETED,
        workers_count=1,
        model=provider.model,
        provider=provider.provider,
        git_commit_short="abcdef1",
    )
    (run_dir / RUN_STATE_FILENAME).write_text(rs.to_json(), encoding="utf-8")
    summary = collect_summary_metrics(run_dir, run_state=rs, wall_clock_ms=100)
    assert summary.negative_exp_compaction.compaction_tier1_count == 2

    # If events table has more `compaction_tier1` events than checkpoint counter, max() picks events count.
    with archive(w1_dir) as db, db:
        event(db, "compaction_tier1", {"folded_count": 3})
        event(db, "compaction_tier1", {"folded_count": 2})
    summary2 = collect_summary_metrics(run_dir, run_state=rs, wall_clock_ms=100)
    assert summary2.negative_exp_compaction.compaction_tier1_count == 4


def test_repeated_builds_or_sims_normalizes_cd_and_timeout_wrappers(tmp_path: Path) -> None:
    assert _canonicalize_build_sim_cmd("cd /app && timeout 60 python3 solve.py") == "python3 solve.py"
    assert _canonicalize_build_sim_cmd('cd "/app/sub" && timeout -k 5 120s python3 solve.py') == "python3 solve.py"
    assert (
        _canonicalize_build_sim_cmd("/usr/bin/timeout --signal=TERM -- 30 python3 solve.py") == "python3 solve.py"
    )
    assert _is_build_or_sim_cmd("timeout 60 python3 solve.py") is True
    assert _is_build_or_sim_cmd("cd /app && timeout 30 pytest -q") is True
    assert _is_build_or_sim_cmd("cd /app && git commit -m 'fix pytest'") is False
    assert _is_build_or_sim_cmd("cd /app && board post 'run python3'") is False
    assert _is_build_or_sim_cmd("cd /app && pf status") is False

    # Distinct scripts / heredocs remain distinct.
    h1 = "cd /app && timeout 60 python3 - <<'EOF'\nx = 1\nprint(x)\nEOF"
    h2 = "timeout 30 python3 - <<'EOF'\nx = 2\nprint(x)\nEOF"
    h1_same = "timeout 120 python3 - <<'EOF'\nx = 1\nprint(x)\nEOF"
    assert _canonicalize_build_sim_cmd(h1) == _canonicalize_build_sim_cmd(h1_same)
    assert _canonicalize_build_sim_cmd(h1) != _canonicalize_build_sim_cmd(h2)

    # End-to-end summary.json check on Git arm (receipts) and PF arm (activities).
    run_git = tmp_path / "run-git-norm"
    w1_git = run_git / WORKERS_DIRNAME / "w1"
    with archive(w1_git) as db, db:
        _insert_receipt(db, "L1", "c1", "bash", {"command": "python3 solve.py"}, {"exit_code": 0, "output": "ok"})
        _insert_receipt(
            db, "L1", "c2", "bash", {"command": "cd /app && python3 solve.py"}, {"exit_code": 0, "output": "ok"}
        )
        _insert_receipt(
            db,
            "L1",
            "c3",
            "bash",
            {"command": "cd /app && timeout 60 python3 solve.py"},
            {"exit_code": 0, "output": "ok"},
        )
        _insert_receipt(db, "L1", "c4", "bash", {"command": h1}, {"exit_code": 0, "output": "1"})
        _insert_receipt(db, "L1", "c5", "bash", {"command": h2}, {"exit_code": 0, "output": "2"})
        _insert_receipt(db, "L1", "c6", "bash", {"command": h1_same}, {"exit_code": 0, "output": "1"})

    rs_git = RunState(
        run_id="TB4-R1-4.1-Git-008",
        task_slug="synthetic-task",
        arm=Arm.GIT,
        mode=RunMode.TRACK_A,
        status=RunStatus.COMPLETED,
        workers_count=1,
        model="m",
        provider="p",
        git_commit_short="abcdef1",
    )
    (run_git / RUN_STATE_FILENAME).write_text(rs_git.to_json(), encoding="utf-8")
    summary_git = collect_summary_metrics(run_git, run_state=rs_git, wall_clock_ms=100)
    # 3x `python3 solve.py` -> 2 repeats; 2x h1 + 1x h2 -> 1 repeat => total 3.
    assert summary_git.artifact_freshness.repeated_builds_or_sims == 3

    # PF arm activities table canonicalization.
    run_pf = tmp_path / "run-pf-norm"
    seed = tmp_path / "seed-pf-norm"
    seed.mkdir()
    (seed / "solve.py").write_text("print(1)\n", encoding="utf-8")
    store = Store.initialize(run_pf / PF_STATE_DIRNAME / STORE_DB_FILENAME, seed, origin="norm-test")
    try:
        store.dispatch("w1", worker_id="w1")
        with store.transaction():
            for idx, cmd in enumerate(
                ("cd /app && timeout 30 python3 solve.py", "python3 solve.py", h1, h2),
                start=1,
            ):
                store.db.execute(
                    """
                    INSERT INTO activities(act_id, session_id, cmd, cwd, exit_code, duration_ms, started_ns, ended_ns)
                    VALUES(?, 'w1', ?, '/app', 0, 10, ?, ?)
                    """,
                    (f"act_{idx}", cmd, idx * 1000, idx * 1000 + 500),
                )
    finally:
        store.close()
    rs_pf = RunState(
        run_id="TB4-R1-4.1-PF-008",
        task_slug="synthetic-task",
        arm=Arm.PF,
        mode=RunMode.TRACK_A,
        status=RunStatus.COMPLETED,
        workers_count=1,
        model="m",
        provider="p",
        git_commit_short="abcdef1",
    )
    (run_pf / RUN_STATE_FILENAME).write_text(rs_pf.to_json(), encoding="utf-8")
    summary_pf = collect_summary_metrics(run_pf, run_state=rs_pf, wall_clock_ms=100)
    assert summary_pf.artifact_freshness.repeated_builds_or_sims == 1


def test_record_tool_draft_paths_handles_missing_key_and_errors(tmp_path: Path) -> None:
    sess_dir = tmp_path / "sess-draft-paths"
    with archive(sess_dir) as db:
        state: dict[str, Any] = {
            "messages": [],
            "active_tool": _make_tool_call("c1", "write_file", {"path": "a.py", "content": "x"}),
            "queue": [_make_tool_call("c1", "write_file", {"path": "a.py", "content": "x"})],
            "logical_id": "L1",
            "phase": "tools",
        }
        _record_tool(db, state, {"path": "a.py", "bytes_written": 1}, None)
        assert state["draft_paths"] == ["a.py"]

        # Error result containing path should not be added to draft_paths.
        state["active_tool"] = _make_tool_call("c2", "edit_file", {"path": "b.py"})
        state["queue"] = [state["active_tool"]]
        _record_tool(db, state, {"error": "not found", "path": "b.py"}, None)
        assert state["draft_paths"] == ["a.py"]
