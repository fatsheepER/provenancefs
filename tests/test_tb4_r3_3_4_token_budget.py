"""Tests for TB4-R3-3.4 token-budget & N=1 parity fixes.

Covers:
1. Removal of the hidden 25M per-worker `Provider.token_fuse` cap (`None` default; `0`/`None` disables; `< 0` raises).
2. `host_loop.run_session` skipping per-worker fuse when `token_fuse` is `None` or `0`, while honoring positive values.
3. `--max-total-tokens 0` (unlimited) across `contracts.RunState`, `cli.py` (fresh + `--resume` + drift), and `single_agent.py`.
4. `single_agent.py` capturing both `ended_at` and `wall_clock_ms` BEFORE Harbor verifier runs (N=1 / N=3 parity).
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import pf_runner.cli as cli_mod
from pf_plugins.harbor.results import VerificationResult
from pf_runner.contracts import (
    Arm,
    CostTimingMetrics,
    OutcomeMetrics,
    PauseReason,
    RunMode,
    RunState,
    RunStatus,
    SummaryMetrics,
    WorkerStateSnapshot,
    WorkerStatus,
    load_run_config,
    write_run_config,
)
from pf_runner.host_loop import run_session
from pf_runner.host_provider import Provider
from pf_runner.metrics import collect_summary_metrics
from pf_runner.orchestrator import RepoMetadata
from pf_runner.single_agent import (
    SingleAgentConfig,
    SingleAgentResult,
    _resolve_single_provider,
    _SingleAgentRunner,
    run_single_agent,
)


def _make_provider(*, token_fuse: int | None = None) -> Provider:
    return Provider(
        provider="mock",
        endpoint="http://127.0.0.1:9/v1/chat/completions",
        model="mock-model",
        api_key_env="MOCK_API_KEY",
        allow_insecure_local=True,
        max_retries=0,
        token_fuse=token_fuse,
    )


class _DummyWorkspace:
    identity: dict[str, Any] = {"kind": "dummy"}

    def compaction_status(self) -> str:
        return ""

    def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        return {"exit_code": 0, "stdout": f"{name}:{args}", "stderr": ""}


def _make_fake_task_dir(base: Path, slug: str = "budget-demo") -> Path:
    task_dir = base / slug
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "task.toml").write_text('version = "1.0"\n', encoding="utf-8")
    (task_dir / "instruction.md").write_text("Solve task.\n", encoding="utf-8")
    return task_dir


# ---------------------------------------------------------------------------
# 1. Provider.token_fuse defaults, presets, and validation
# ---------------------------------------------------------------------------


def test_provider_token_fuse_defaults_and_validation() -> None:
    p_default = Provider(
        provider="mock",
        endpoint="https://example.com/v1/chat/completions",
        model="mock-model",
        api_key_env="MOCK_KEY",
    )
    assert p_default.token_fuse is None

    ds = Provider.opencode_deepseek_v41_flash()
    assert ds.token_fuse is None

    gpt = Provider.openai_gpt_62_sol()
    assert gpt.token_fuse is None

    assert cli_mod.resolve_provider(model="deepseek-v4.1-flash").token_fuse is None
    assert cli_mod.resolve_provider(model="gpt-6.2-sol").token_fuse is None
    assert _resolve_single_provider(model="deepseek-v4.1-flash").token_fuse is None
    assert _resolve_single_provider(model="gpt-6.2-sol").token_fuse is None

    # 0 and positive ints are accepted
    assert _make_provider(token_fuse=0).token_fuse == 0
    assert _make_provider(token_fuse=1234).token_fuse == 1234

    # Negative ints and booleans raise ValueError
    with pytest.raises(ValueError, match="Invalid host-loop provider limits"):
        _make_provider(token_fuse=-1)
    with pytest.raises(ValueError, match="Invalid host-loop provider limits"):
        _make_provider(token_fuse=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Invalid host-loop provider limits"):
        _make_provider(token_fuse=False)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. host_loop.run_session skips per-worker fuse when None/0, honors positive
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("token_fuse", [None, 0])
def test_host_loop_skips_token_fuse_above_25m_when_disabled(
    tmp_path: Path,
    token_fuse: int | None,
) -> None:
    """When `provider.token_fuse` is None or 0, exceeding 25M fuse charge does NOT pause."""
    turn_idx = 0

    def _transport(_p: Provider, _sid: str, _body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal turn_idx
        turn_idx += 1
        observed["http_status"] = 200
        observed["done"] = True
        observed["model"] = "mock-model"
        # Charge 26M uncached tokens on turn 1 (above the old hidden 25M cap!)
        observed["usage"] = {"prompt_tokens": 26_000_000, "completion_tokens": 1_000}
        if turn_idx == 1:
            observed["finish"] = "tool_calls"
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "bash", "arguments": '{"command": "echo hi"}'},
                    }
                ],
            }
        observed["finish"] = "stop"
        return {"role": "assistant", "content": "all done"}

    state = run_session(
        tmp_path / f"sess-{token_fuse}",
        _make_provider(token_fuse=token_fuse),
        _DummyWorkspace(),
        task="Do work",
        transport=_transport,
        wait=lambda _: None,
    )
    assert turn_idx == 2
    assert state["phase"] == "complete"
    assert state["pause"] is None
    assert state["total_tokens"] == 52_002_000


def test_host_loop_honors_explicit_positive_token_fuse(tmp_path: Path) -> None:
    turn_idx = 0

    def _transport(_p: Provider, _sid: str, _body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal turn_idx
        turn_idx += 1
        observed["http_status"] = 200
        observed["done"] = True
        observed["model"] = "mock-model"
        observed["finish"] = "tool_calls"
        observed["usage"] = {"prompt_tokens": 200, "completion_tokens": 50}
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": f"call_{turn_idx}",
                    "type": "function",
                    "function": {"name": "bash", "arguments": '{"command": "echo hi"}'},
                }
            ],
        }

    state = run_session(
        tmp_path / "sess-pos",
        _make_provider(token_fuse=100),
        _DummyWorkspace(),
        task="Do work",
        transport=_transport,
        wait=lambda _: None,
    )
    assert turn_idx == 1
    assert state["pause"] == str(PauseReason.TOKEN_FUSE)


# ---------------------------------------------------------------------------
# 3. contracts.RunState supports max_total_tokens == 0
# ---------------------------------------------------------------------------


def test_run_state_allows_zero_max_total_tokens_and_rejects_negative() -> None:
    rs = RunState(
        run_id="TB4-R3-3.4-demo-n3-PF-001",
        task_slug="demo-task",
        arm=Arm.PF,
        mode=RunMode.FREE_COLLAB,
        status=RunStatus.RUNNING,
        workers_count=3,
        model="deepseek-v4.1-flash",
        provider="opencode",
        git_commit_short="abc1234",
        wall_timeout_sec=3600,
        max_total_tokens=0,
    )
    assert rs.max_total_tokens == 0
    rt = RunState.from_json(rs.to_json())
    assert rt.max_total_tokens == 0
    assert rt.to_dict()["max_total_tokens"] == 0

    with pytest.raises(ValueError, match="max_total_tokens"):
        RunState(
            run_id="TB4-R3-3.4-demo-n3-PF-002",
            task_slug="demo-task",
            arm=Arm.PF,
            mode=RunMode.FREE_COLLAB,
            status=RunStatus.RUNNING,
            workers_count=3,
            model="deepseek-v4.1-flash",
            provider="opencode",
            git_commit_short="abc1234",
            wall_timeout_sec=3600,
            max_total_tokens=-1,
        )


# ---------------------------------------------------------------------------
# 4. cli.py supports --max-total-tokens 0 (fresh, --resume, drift warnings)
# ---------------------------------------------------------------------------


def _make_fake_single_result(run_dir: Path, run_id: str, max_total_tokens: int) -> SingleAgentResult:
    rs = RunState(
        run_id=run_id,
        task_slug="budget-demo",
        arm=Arm.PF,
        mode=RunMode.SINGLE,
        status=RunStatus.COMPLETED,
        workers_count=1,
        model="deepseek-v4.1-flash",
        provider="opencode",
        git_commit_short="abc1234",
        wall_timeout_sec=3600,
        max_total_tokens=max_total_tokens,
        workers=(WorkerStateSnapshot(worker_id="w1", session_id="w1", status=WorkerStatus.DONE),),
    )
    summary = SummaryMetrics(
        run_id=run_id,
        task_slug="budget-demo",
        arm=Arm.PF,
        mode=RunMode.SINGLE,
        status=RunStatus.COMPLETED,
        workers_count=1,
        model="deepseek-v4.1-flash",
        provider="opencode",
        git_commit_short="abc1234",
        started_at=rs.started_at,
        ended_at=rs.updated_at,
        outcome=OutcomeMetrics(reward=1.0, verified=True),
        cost_timing=CostTimingMetrics(wall_clock_ms=100),
    )
    return SingleAgentResult(
        run_id=run_id,
        task_slug="budget-demo",
        arm=Arm.PF,
        run_dir=run_dir,
        run_state=rs,
        summary=summary,
        summary_path=run_dir / "summary.json",
        final_workspace_dir=run_dir / "final-workspace",
        verification=VerificationResult(reward=1.0, verified=True, exit_code=0),
        warnings=(),
        turns=1,
        total_tokens=1000,
        wall_clock_ms=100,
    )


def test_cli_max_total_tokens_zero_help_reject_negative_and_resume_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    parser = cli_mod.build_parser()
    help_text = " ".join(parser.format_help().split())
    assert "0 = unlimited" in help_text

    # Negative value rejected cleanly by CLI parser
    with pytest.raises(SystemExit) as exc_info:
        cli_mod.main(["--max-total-tokens", "-5"])
    assert exc_info.value.code == 2

    task_dir = _make_fake_task_dir(tmp_path)
    run_dir = tmp_path / "run-zero"
    run_dir.mkdir()

    captured: list[dict[str, Any]] = []

    def _fake_single(**kwargs: Any) -> SingleAgentResult:
        captured.append(kwargs)
        return _make_fake_single_result(
            run_dir=Path(kwargs["run_dir"]),
            run_id=kwargs["run_id"],
            max_total_tokens=kwargs["max_total_tokens"],
        )

    monkeypatch.setattr(cli_mod, "run_single_agent", _fake_single)
    monkeypatch.setattr(
        cli_mod,
        "collect_repo_metadata",
        lambda: RepoMetadata(repo_root="/repo", git_commit_short="abc1234", git_dirty=False),
    )

    # Fresh single launch with --max-total-tokens 0
    rc = cli_mod.main(
        [
            "--mode",
            "single",
            "--task",
            str(task_dir),
            "--arm",
            "pf",
            "--run-id",
            "TB4-R3-3.4-demo-n1-PF-001",
            "--run-dir",
            str(run_dir),
            "--max-total-tokens",
            "0",
            "--json",
        ]
    )
    assert rc == 0
    assert captured[-1]["max_total_tokens"] == 0
    assert captured[-1]["provider"].token_fuse is None

    # Resume preserving saved max_total_tokens=0 (must NOT fall back to 300M!)
    write_run_config(
        run_dir,
        {
            "mode": "single",
            "run_id": "TB4-R3-3.4-demo-n1-PF-001",
            "task_slug": "budget-demo",
            "task_dir": str(task_dir),
            "arm": "pf",
            "model": "deepseek-v4.1-flash",
            "wall_timeout_sec": 1800,
            "max_total_tokens": 0,
            "repo_root": "/repo",
            "git_commit_short": "abc1234",
            "git_dirty": False,
        },
    )
    (run_dir / "run_state.json").write_text(
        json.dumps(
            {
                "schema_version": "pf.run_state.v1",
                "run_id": "TB4-R3-3.4-demo-n1-PF-001",
                "task_slug": "budget-demo",
                "arm": "pf",
                "mode": "single",
                "status": "paused",
                "workers_count": 1,
                "model": "deepseek-v4.1-flash",
                "provider": "opencode",
                "git_commit_short": "abc1234",
                "wall_timeout_sec": 1800,
                "max_total_tokens": 0,
                "workers": [],
            }
        ),
        encoding="utf-8",
    )

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=cli_mod.logger.name):
        rc_res = cli_mod.main(["--resume", str(run_dir), "--json"])
    assert rc_res == 0
    assert captured[-1]["max_total_tokens"] == 0
    assert not any("max_total_tokens" in r.message for r in caplog.records)

    # Resume overriding saved 0 -> 50_000_000 emits drift warning cleanly
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=cli_mod.logger.name):
        rc_ov = cli_mod.main(["--resume", str(run_dir), "--max-total-tokens", "50000000", "--json"])
    assert rc_ov == 0
    assert captured[-1]["max_total_tokens"] == 50_000_000
    assert any("max_total_tokens saved=0 override=50000000" in r.message for r in caplog.records)

    # Resume overriding saved 50_000_000 -> 0 emits drift warning and passes 0
    write_run_config(
        run_dir,
        {
            "mode": "single",
            "run_id": "TB4-R3-3.4-demo-n1-PF-001",
            "task_slug": "budget-demo",
            "task_dir": str(task_dir),
            "arm": "pf",
            "model": "deepseek-v4.1-flash",
            "wall_timeout_sec": 1800,
            "max_total_tokens": 50_000_000,
            "repo_root": "/repo",
            "git_commit_short": "abc1234",
            "git_dirty": False,
        },
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=cli_mod.logger.name):
        rc_ov2 = cli_mod.main(["--resume", str(run_dir), "--max-total-tokens", "0", "--json"])
    assert rc_ov2 == 0
    assert captured[-1]["max_total_tokens"] == 0
    assert any("max_total_tokens saved=50000000 override=0" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# 5. single_agent.py unlimited max_total_tokens=0 & ended_at/wall_clock parity
# ---------------------------------------------------------------------------


def test_single_agent_unlimited_tokens_and_ended_at_before_verifier(tmp_path: Path) -> None:
    """N=1 with max_total_tokens=0 completes past 25M tokens, and captures ended_at & wall_clock_ms before verifier."""
    task_dir = _make_fake_task_dir(tmp_path)
    seed_dir = tmp_path / "seed"
    seed_dir.mkdir()
    (seed_dir / "app.py").write_text("x = 1\n", encoding="utf-8")

    spec = SimpleNamespace(
        slug="budget-demo",
        task_dir=task_dir,
        instruction_text="Solve task.",
        workdir="/workspace",
        artifacts=(),
    )

    class _StubAdapter:
        docker_bin = "docker"

        def load_task(self, _path: Path) -> Any:
            return spec

    turn_idx = 0

    def _big_token_transport(_p: Provider, _sid: str, _body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal turn_idx
        turn_idx += 1
        observed["http_status"] = 200
        observed["done"] = True
        observed["model"] = "mock-model"
        # Exceed old 25M per-worker cap on turn 1
        observed["usage"] = {"prompt_tokens": 26_000_000, "completion_tokens": 1_000}
        if turn_idx == 1:
            observed["finish"] = "tool_calls"
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "bash", "arguments": '{"command": "echo ok"}'},
                    }
                ],
            }
        observed["finish"] = "stop"
        return {"role": "assistant", "content": "done"}

    verifier_enter_ts: list[float] = []

    def _slow_verifier(_ws: Path) -> VerificationResult:
        verifier_enter_ts.append(time.time())
        time.sleep(1.1)
        return VerificationResult(reward=1.0, verified=True, exit_code=0, duration_ms=1100)

    run_dir = tmp_path / "single-unlimited"
    res = run_single_agent(
        task_dir=task_dir,
        arm=Arm.GIT,
        run_dir=run_dir,
        run_id="TB4-R3-3.4-demo-n1-Git-001",
        provider=_make_provider(token_fuse=None),
        max_total_tokens=0,
        use_local_workspace=True,
        seed_dir_override=seed_dir,
        transport=_big_token_transport,
        wait=lambda _: None,
        adapter=_StubAdapter(),  # type: ignore[arg-type]
        spec=spec,  # type: ignore[arg-type]
        verifier_fn=_slow_verifier,
    )

    assert turn_idx == 2
    assert res.run_state.status == RunStatus.COMPLETED
    assert res.run_state.pause_reason is None
    assert res.run_state.max_total_tokens == 0
    assert res.total_tokens == 52_002_000

    # Both wall_clock_ms AND ended_at were captured BEFORE the 1.1s verifier sleep
    assert verifier_enter_ts
    assert res.run_state.ended_at is not None
    ended_epoch = datetime.fromisoformat(res.run_state.ended_at.replace("Z", "+00:00")).timestamp()
    # Allow 1s ISO second-truncation granularity; ended_at must be before verifier finished (enter + 1.1s)
    assert ended_epoch <= verifier_enter_ts[0] + 0.5
    assert res.summary.cost_timing.wall_clock_ms < 900
    assert res.summary.cost_timing.active_wall_clock_ms < 900
    assert res.summary.cost_timing.calendar_span_ms is not None
    assert res.summary.cost_timing.calendar_span_ms <= 1000

    saved_cfg = load_run_config(run_dir)
    assert saved_cfg is not None
    assert saved_cfg["max_total_tokens"] == 0
    assert saved_cfg["accumulated_wall_ms"] == res.summary.cost_timing.wall_clock_ms

    offline = collect_summary_metrics(run_dir)
    assert offline.cost_timing.wall_clock_ms == res.summary.cost_timing.wall_clock_ms
    assert offline.cost_timing.calendar_span_ms == res.summary.cost_timing.calendar_span_ms

    # Also verify _resolve_terminal_status does not misclassify max_total_tokens=0 as TOKEN_FUSE
    runner = _SingleAgentRunner(
        SingleAgentConfig(
            task_dir=task_dir,
            arm=Arm.GIT,
            run_dir=tmp_path / "r-status",
            run_id="TB4-R3-3.4-demo-n1-Git-002",
            provider=_make_provider(token_fuse=None),
            max_total_tokens=0,
        ),
        adapter=_StubAdapter(),  # type: ignore[arg-type]
        spec=spec,  # type: ignore[arg-type]
    )
    assert runner._resolve_terminal_status({"phase": "model", "pause": None, "total_tokens": 999_999}) == (
        RunStatus.PAUSED,
        WorkerStatus.PAUSED,
        None,
    )
    assert runner._resolve_terminal_status({"phase": "paused", "pause": "token_fuse", "total_tokens": 10}) == (
        RunStatus.PAUSED,
        WorkerStatus.PAUSED,
        PauseReason.TOKEN_FUSE,
    )
