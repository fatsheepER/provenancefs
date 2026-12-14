"""Unit & integration tests for WP-1 (`--mode single`) and WP-6 (unified `--resume` across all 4 modes)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest

import pf_runner.cli as cli_mod
from pf_runner.contracts import (
    RUN_CONFIG_FILENAME,
    RUN_STATE_FILENAME,
    Arm,
    PauseReason,
    RecoveryTaxLedger,
    RunMode,
    RunState,
    RunStatus,
    SummaryMetrics,
    write_run_config,
)
from pf_runner.fork_protocol import (
    FORK_MANIFEST_FILENAME,
    ForkArmRunResult,
    ForkManifest,
    SilentPrefixResult,
    WorkspaceDigest,
)
from pf_runner.orchestrator import RepoMetadata, RunConfig, RunResult
from pf_runner.single_agent import SingleAgentResult, run_single_agent


def _make_fake_task_dir(base: Path, slug: str = "demo-task") -> Path:
    task_dir = base / slug
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "task.toml").write_text(
        'schema_version = "1.4"\nartifacts = []\n[metadata]\nname = "demo-task"\n[agent]\ntimeout_sec = 60\n',
        encoding="utf-8",
    )
    (task_dir / "instruction.md").write_text("Solve demo task.\n", encoding="utf-8")
    env_dir = task_dir / "environment"
    env_dir.mkdir(exist_ok=True)
    (env_dir / "Dockerfile").write_text("FROM scratch\nWORKDIR /app\n", encoding="utf-8")
    return task_dir


def _make_fake_track_a_result(cfg: RunConfig, *, status: RunStatus = RunStatus.COMPLETED) -> RunResult:
    commit = cfg.git_commit_short or "abc1234"
    state = RunState(
        run_id=cfg.run_id,
        task_slug=cfg.task_dir.name,
        arm=cfg.arm,
        mode=RunMode.TRACK_A,
        status=status,
        workers_count=cfg.workers_count,
        model=cfg.provider.model,
        provider=cfg.provider.provider,
        git_commit_short=commit,
        wall_timeout_sec=cfg.wall_timeout_sec,
        max_total_tokens=cfg.max_total_tokens,
    )
    summary = SummaryMetrics(
        run_id=cfg.run_id,
        task_slug=cfg.task_dir.name,
        arm=cfg.arm,
        mode=RunMode.TRACK_A,
        status=status,
        workers_count=cfg.workers_count,
        model=cfg.provider.model,
        provider=cfg.provider.provider,
        git_commit_short=commit,
        started_at="2026-12-11T00:00:00Z",
    )
    return RunResult(
        run_dir=cfg.run_dir,
        run_state=state,
        summary=summary,
        summary_path=cfg.run_dir / "summary.json",
    )


def _make_fake_single_result(
    *,
    run_id: str,
    task_slug: str,
    arm: Arm,
    run_dir: Path,
    model: str,
    provider_name: str,
    status: RunStatus = RunStatus.COMPLETED,
    pause_reason: PauseReason | None = None,
    git_commit_short: str = "abc1234",
) -> SingleAgentResult:
    state = RunState(
        run_id=run_id,
        task_slug=task_slug,
        arm=arm,
        mode=RunMode.SINGLE,
        status=status,
        workers_count=1,
        model=model,
        provider=provider_name,
        git_commit_short=git_commit_short,
        pause_reason=pause_reason,
    )
    summary = SummaryMetrics(
        run_id=run_id,
        task_slug=task_slug,
        arm=arm,
        mode=RunMode.SINGLE,
        status=status,
        workers_count=1,
        model=model,
        provider=provider_name,
        git_commit_short=git_commit_short,
        started_at="2026-12-11T00:00:00Z",
    )
    return SingleAgentResult(
        run_id=run_id,
        task_slug=task_slug,
        arm=arm,
        run_dir=run_dir,
        run_state=state,
        summary=summary,
        summary_path=run_dir / "summary.json",
        final_workspace_dir=run_dir / "final-workspace",
        verification=None,
        warnings=(),
        turns=3,
        total_tokens=420,
        wall_clock_ms=1500,
    )


def _make_fake_silent_prefix_result(
    checkpoint_dir: Path,
    *,
    stop_reason: str = "fork_checkpoint",
    fork_at_turns: int | None = 10,
    fork_at_tokens: int | None = None,
) -> SilentPrefixResult:
    manifest = ForkManifest(
        checkpoint_id="ckpt-test001",
        created_at="2026-12-11T00:00:00Z",
        mode=str(RunMode.SILENT_PREFIX),
        prefix_session_id="prefix_s1",
        fork_at_tokens=fork_at_tokens,
        fork_at_turns=fork_at_turns,
        actual_turns=fork_at_turns or 1,
        actual_total_tokens=1000,
        compaction_tokens=200,
        workspace_tree_sha256="a" * 64,
        workspace_file_count=1,
        workspace_total_bytes=12,
        store_filename="store.sqlite3",
        summary_filename="compacted_summary.json",
        prefix_session_db="prefix_session.sqlite3",
        provider_identity="openai/gpt-6.2-sol",
        zero_pf_leakage={"ok": True},
        git_commit_short="abc1234",
        stop_reason=stop_reason,
    )
    return SilentPrefixResult(
        checkpoint_dir=checkpoint_dir,
        manifest=manifest,
        summary_text="summary",
        sections={},
        workspace_digest=WorkspaceDigest(tree_sha256="a" * 64, file_count=1, total_bytes=12, files={}),
        prefix_state={"turns": 1},
        activities_captured=1,
        events_captured=1,
    )


def _make_fake_fork_arm_result(
    *,
    checkpoint_dir: Path,
    arm: Arm,
    run_dir: Path,
    run_id: str,
    task_slug: str,
    model: str,
    provider_name: str,
    status: RunStatus = RunStatus.COMPLETED,
) -> ForkArmRunResult:
    state = RunState(
        run_id=run_id,
        task_slug=task_slug,
        arm=arm,
        mode=RunMode.RESUME_FORK,
        status=status,
        workers_count=1,
        model=model,
        provider=provider_name,
        git_commit_short="abc1234",
    )
    summary = SummaryMetrics(
        run_id=run_id,
        task_slug=task_slug,
        arm=arm,
        mode=RunMode.RESUME_FORK,
        status=status,
        workers_count=1,
        model=model,
        provider=provider_name,
        git_commit_short="abc1234",
        started_at="2026-12-11T00:00:00Z",
    )
    ledger = RecoveryTaxLedger(
        run_id=run_id,
        task_slug=task_slug,
        arm=arm,
        checkpoint_id="ckpt-test001",
        fork_checkpoint_sha256="b" * 64,
    )
    return ForkArmRunResult(
        run_id=run_id,
        task_slug=task_slug,
        arm=arm,
        checkpoint_dir=checkpoint_dir,
        run_dir=run_dir,
        run_state=state,
        summary=summary,
        recovery_tax=ledger,
        recovery_tax_path=run_dir / "recovery_tax.json",
        summary_path=run_dir / "summary.json",
        fork_checkpoint_sha256="b" * 64,
        starting_workspace_sha256="b" * 64,
        recovery_snapshot="snapshot",
        initial_messages=[],
        session_state={"turns": 1},
        warnings=(),
    )


# ---------------------------------------------------------------------------
# 1. `--mode single` parsing, validation & routing (`--arm git` and `--arm pf`)
# ---------------------------------------------------------------------------


def test_parser_supports_single_mode_and_rejects_invalid_arm() -> None:
    parser = cli_mod.build_parser()
    parsed = parser.parse_args(
        [
            "--mode",
            "single",
            "--task",
            "biped-contact-dynamics",
            "--arm",
            "pf",
            "--model",
            "gpt-6.2-sol",
            "--reasoning-effort",
            "high",
            "--reasoning-summary",
            "detailed",
            "--wall-timeout-sec",
            "1800",
            "--max-total-tokens",
            "50000000",
            "--compact-threshold-tokens",
            "80000",
            "--compact-tail-tokens",
            "4096",
            "--allow-internet",
            "--host-user-fallback",
            "--run-id",
            "TB4-R2-1.1-PF-001",
            "--run-dir",
            "/tmp/single-pf",
            "--skip-verifier",
        ]
    )
    assert parsed.mode == "single"
    assert parsed.arm == "pf"
    assert parsed.model == "gpt-6.2-sol"
    assert parsed.reasoning_effort == "high"
    assert parsed.reasoning_summary == "detailed"
    assert parsed.wall_timeout_sec == 1800
    assert parsed.max_total_tokens == 50_000_000
    assert parsed.compact_threshold_tokens == 80_000
    assert parsed.compact_tail_tokens == 4096
    assert parsed.allow_internet is True
    assert parsed.host_user_fallback is True
    assert parsed.skip_verifier is True

    # `--arm both` must be cleanly rejected.
    with pytest.raises(SystemExit) as exc_both:
        parser.parse_args(["--mode", "single", "--task", "demo", "--arm", "both"])
    assert exc_both.value.code == 2

    # Missing `--arm` or `--task` for `--mode single` must error cleanly.
    with pytest.raises(SystemExit) as exc_no_arm:
        cli_mod.main(["--mode", "single", "--task", "demo"])
    assert exc_no_arm.value.code == 2

    with pytest.raises(SystemExit) as exc_no_task:
        cli_mod.main(["--mode", "single", "--arm", "git"])
    assert exc_no_task.value.code == 2


@pytest.mark.parametrize("arm_str", ["git", "pf"])
def test_cli_mode_single_routes_git_and_pf_arms(
    arm_str: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    task_dir = _make_fake_task_dir(tmp_path, slug="single-demo")
    run_dir = tmp_path / f"run-single-{arm_str}"
    policy_file = tmp_path / "pf.toml"
    policy_file.write_text("# test policy\n", encoding="utf-8")

    captured: list[dict[str, Any]] = []

    def _fake_single(**kwargs: Any) -> SingleAgentResult:
        captured.append(kwargs)
        return _make_fake_single_result(
            run_id=kwargs["run_id"],
            task_slug=Path(kwargs["task_dir"]).name,
            arm=kwargs["arm"],
            run_dir=Path(kwargs["run_dir"]),
            model=kwargs["provider"].model,
            provider_name=kwargs["provider"].provider,
            git_commit_short=kwargs["git_commit_short"],
        )

    monkeypatch.setattr(cli_mod, "run_single_agent", _fake_single)
    monkeypatch.setattr(
        cli_mod,
        "collect_repo_metadata",
        lambda: RepoMetadata(repo_root="/repo/pf", git_commit_short="1234567", git_dirty=False),
    )

    rc = cli_mod.main(
        [
            "--mode",
            "single",
            "--task",
            str(task_dir),
            "--arm",
            arm_str,
            "--model",
            "gpt-6.2-sol",
            "--reasoning-effort",
            "high",
            "--reasoning-summary",
            "none",
            "--wall-timeout-sec",
            "2400",
            "--max-total-tokens",
            "80000000",
            "--compact-threshold-tokens",
            "90000",
            "--compact-tail-tokens",
            "0",
            "--allow-internet",
            "--no-host-user-fallback",
            "--policy",
            str(policy_file),
            "--run-id",
            f"TB4-R2-1.1-{arm_str.upper()}-001",
            "--run-dir",
            str(run_dir),
            "--skip-verifier",
            "--json",
        ]
    )
    assert rc == 0
    assert len(captured) == 1
    kw = captured[0]
    assert kw["task_dir"] == task_dir.resolve()
    assert kw["arm"] == Arm(arm_str)
    assert kw["run_dir"] == run_dir.resolve()
    assert kw["run_id"] == f"TB4-R2-1.1-{arm_str.upper()}-001"
    assert kw["model"] == "gpt-6.2-sol"
    assert kw["provider"].model == "gpt-6.2-sol"
    assert kw["provider"].reasoning_effort == "high"
    assert kw["provider"].reasoning_summary is None
    assert kw["compact_threshold_tokens"] == 90_000
    assert kw["compact_tail_tokens"] == 0
    assert kw["wall_timeout_sec"] == 2400
    assert kw["max_total_tokens"] == 80_000_000
    assert kw["allow_internet"] is True
    assert kw["host_user_fallback"] is False
    assert kw["host_task_policy_path"] == policy_file.resolve()
    assert kw["skip_verifier"] is True
    assert kw["resume"] is False
    assert kw["acknowledge_uncertain"] is False
    assert kw["repo_root"] == "/repo/pf"
    assert kw["git_commit_short"] == "1234567"
    assert kw["git_dirty"] is False

    streams = capsys.readouterr()
    assert "pf-runner startup:" in streams.err
    payload = json.loads(streams.out)
    assert payload["mode"] == "single"
    assert payload["arm"] == arm_str
    assert payload["status"] == "completed"
    assert payload["turns"] == 3
    assert payload["total_tokens"] == 420


def test_cli_mode_single_paused_returns_exit_code_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    run_dir = tmp_path / "run-paused"

    def _fake_single(**kwargs: Any) -> SingleAgentResult:
        return _make_fake_single_result(
            run_id=kwargs["run_id"],
            task_slug="demo-task",
            arm=kwargs["arm"],
            run_dir=Path(kwargs["run_dir"]),
            model=kwargs["provider"].model,
            provider_name=kwargs["provider"].provider,
            status=RunStatus.PAUSED,
            pause_reason=PauseReason.WALL_TIMEOUT,
        )

    monkeypatch.setattr(cli_mod, "run_single_agent", _fake_single)
    rc = cli_mod.main(
        [
            "--mode",
            "single",
            "--task",
            str(task_dir),
            "--arm",
            "pf",
            "--run-dir",
            str(run_dir),
            "--json",
        ]
    )
    assert rc == 2


# ---------------------------------------------------------------------------
# 2. Fresh Track B flag pass-through (`silent-prefix` and `resume-fork`)
# ---------------------------------------------------------------------------


def test_cli_fresh_silent_prefix_and_resume_fork_pass_through_all_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    task_dir = _make_fake_task_dir(tmp_path, slug="fork-task")
    ckpt_dir = tmp_path / "ckpt-1"
    fork_out = tmp_path / "fork-pf-out"
    policy_file = tmp_path / "task.toml"
    policy_file.write_text("# policy\n", encoding="utf-8")

    prefix_calls: list[dict[str, Any]] = []

    def _fake_prefix(**kwargs: Any) -> SilentPrefixResult:
        prefix_calls.append(kwargs)
        return _make_fake_silent_prefix_result(
            Path(kwargs["checkpoint_dir"]),
            stop_reason="wall_timeout",
            fork_at_turns=kwargs["fork_at_turns"],
        )

    monkeypatch.setattr(cli_mod, "run_silent_prefix", _fake_prefix)
    rc_prefix = cli_mod.main(
        [
            "--mode",
            "silent-prefix",
            "--task",
            str(task_dir),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--fork-at-turns",
            "12",
            "--compact-tail-tokens",
            "2048",
            "--wall-timeout-sec",
            "900",
            "--allow-internet",
            "--host-user-fallback",
            "--policy",
            str(policy_file),
            "--run-id",
            "TB4-R2-2.1-001",
            "--model",
            "gpt-6.2-sol",
        ]
    )
    # Paused before fork checkpoint returns exit code 2.
    assert rc_prefix == 2
    assert len(prefix_calls) == 1
    pk = prefix_calls[0]
    assert pk["task_dir"] == task_dir.resolve()
    assert pk["checkpoint_dir"] == str(ckpt_dir)
    assert pk["fork_at_turns"] == 12
    assert pk["compact_tail_tokens"] == 2048
    assert pk["wall_timeout_sec"] == 900
    assert pk["allow_internet"] is True
    assert pk["host_user_fallback"] is True
    assert pk["host_task_policy_path"] == policy_file.resolve()
    assert pk["run_id"] == "TB4-R2-2.1-001"
    assert "resume" not in pk

    fork_calls: list[tuple[Any, dict[str, Any]]] = []

    def _fake_fork(ckpt: Any, **kwargs: Any) -> ForkArmRunResult:
        fork_calls.append((ckpt, kwargs))
        return _make_fake_fork_arm_result(
            checkpoint_dir=Path(ckpt),
            arm=kwargs["arm"],
            run_dir=Path(kwargs["run_dir"]),
            run_id=kwargs["run_id"] or "fork-pf",
            task_slug="fork-task",
            model=kwargs["provider"].model,
            provider_name=kwargs["provider"].provider,
        )

    monkeypatch.setattr(cli_mod, "run_fork_arm", _fake_fork)
    rc_fork = cli_mod.main(
        [
            "--mode",
            "resume-fork",
            "--checkpoint-dir",
            str(ckpt_dir),
            "--task",
            str(task_dir),
            "--arm",
            "pf",
            "--run-dir",
            str(fork_out),
            "--compact-tail-tokens",
            "0",
            "--wall-timeout-sec",
            "1500",
            "--max-total-tokens",
            "40000000",
            "--allow-internet",
            "--no-host-user-fallback",
            "--skip-verifier",
            "--run-id",
            "TB4-R2-2.2-PF-001",
        ]
    )
    assert rc_fork == 0
    assert len(fork_calls) == 1
    f_ckpt, fk = fork_calls[0]
    assert f_ckpt == str(ckpt_dir)
    assert fk["arm"] == Arm.PF
    assert fk["run_dir"] == fork_out.resolve()
    assert fk["compact_tail_tokens"] == 0
    assert fk["wall_timeout_sec"] == 1500
    assert fk["max_total_tokens"] == 40_000_000
    assert fk["allow_internet"] is True
    assert fk["host_user_fallback"] is False
    assert fk["skip_verifier"] is True
    assert fk["run_id"] == "TB4-R2-2.2-PF-001"
    assert "resume" not in fk
    capsys.readouterr()


# ---------------------------------------------------------------------------
# 3. Unified `--resume <run_dir>` auto-routing across all 4 modes
# ---------------------------------------------------------------------------


def test_cli_resume_routes_track_a_and_legacy_without_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    captured: list[RunConfig] = []

    def _fake_multi(cfg: RunConfig) -> RunResult:
        captured.append(cfg)
        return _make_fake_track_a_result(cfg)

    monkeypatch.setattr(cli_mod, "run_multi_worker", _fake_multi)

    # Case A: explicit mode="track-a" with CLI overrides.
    run_a = tmp_path / "run-track-a"
    write_run_config(
        run_a,
        {
            "mode": "track-a",
            "run_id": "TB4-R2-3.1-PF-001",
            "task_dir": str(task_dir),
            "arm": "pf",
            "workers_count": 3,
            "model": "gpt-6.2-sol",
            "reasoning_effort": "high",
            "compact_tail_tokens": 8192,
            "wall_timeout_sec": 3600,
            "max_total_tokens": 100_000_000,
            "allow_internet": True,
            "host_user_fallback": False,
        },
    )
    rc_a = cli_mod.main(
        [
            "--resume",
            str(run_a),
            "--wall-timeout-sec",
            "7200",
            "--max-total-tokens",
            "200000000",
            "--json",
        ]
    )
    assert rc_a == 0
    cfg_a = captured[-1]
    assert cfg_a.resume is True
    assert cfg_a.run_dir == run_a.resolve()
    assert cfg_a.arm == Arm.PF
    assert cfg_a.workers_count == 3
    assert cfg_a.provider.model == "gpt-6.2-sol"
    assert cfg_a.provider.reasoning_effort == "high"
    assert cfg_a.compact_tail_tokens == 8192
    assert cfg_a.wall_timeout_sec == 7200
    assert cfg_a.max_total_tokens == 200_000_000
    assert cfg_a.allow_internet is True
    assert cfg_a.host_user_fallback is False

    # Case B: legacy Track A run_dir with NO `mode` field anywhere.
    run_legacy = tmp_path / "run-legacy"
    run_legacy.mkdir()
    (run_legacy / RUN_CONFIG_FILENAME).write_text(
        json.dumps(
            {
                "run_id": "TB4-R1-4.1-Git-002",
                "task_dir": str(task_dir),
                "arm": "git",
                "workers_count": 2,
                "model": "deepseek-v4.1-flash",
            }
        ),
        encoding="utf-8",
    )
    rc_legacy = cli_mod.main(["--resume", str(run_legacy), "--json"])
    assert rc_legacy == 0
    cfg_leg = captured[-1]
    assert cfg_leg.resume is True
    assert cfg_leg.arm == Arm.GIT
    assert cfg_leg.workers_count == 2
    assert cfg_leg.provider.model == "deepseek-v4.1-flash"


def test_cli_resume_routes_single_mode_with_reconstruction_and_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    run_dir = tmp_path / "run-single-pf"
    write_run_config(
        run_dir,
        {
            "mode": "single",
            "run_id": "TB4-R2-1.1-PF-007",
            "task_slug": "demo-task",
            "task_dir": str(task_dir),
            "arm": "pf",
            "workers_count": 1,
            "model": "gpt-6.2-sol",
            "provider": "openai",
            "protocol": "responses",
            "reasoning_effort": "high",
            "reasoning_summary": "detailed",
            "compact_threshold_tokens": 75_000,
            "compact_tail_tokens": 0,
            "wall_timeout_sec": 1800,
            "max_total_tokens": 50_000_000,
            "allow_internet": True,
            "host_user_fallback": True,
            "git_commit_short": "old1111",
        },
    )

    captured: list[dict[str, Any]] = []

    def _fake_single(**kwargs: Any) -> SingleAgentResult:
        captured.append(kwargs)
        return _make_fake_single_result(
            run_id=kwargs["run_id"],
            task_slug="demo-task",
            arm=kwargs["arm"],
            run_dir=Path(kwargs["run_dir"]),
            model=kwargs["provider"].model,
            provider_name=kwargs["provider"].provider,
        )

    monkeypatch.setattr(cli_mod, "run_single_agent", _fake_single)

    # 1. Pure `--resume <run_dir>` restores all saved config and passes resume=True, acknowledge_uncertain=True.
    rc = cli_mod.main(["--resume", str(run_dir), "--json"])
    assert rc == 0
    kw = captured[-1]
    assert kw["run_dir"] == run_dir.resolve()
    assert kw["resume"] is True
    assert kw["acknowledge_uncertain"] is True
    assert kw["arm"] == Arm.PF
    assert kw["run_id"] == "TB4-R2-1.1-PF-007"
    assert kw["task_dir"] == task_dir.resolve()
    assert kw["provider"].model == "gpt-6.2-sol"
    assert kw["provider"].reasoning_effort == "high"
    assert kw["provider"].reasoning_summary == "detailed"
    assert kw["compact_threshold_tokens"] == 75_000
    assert kw["compact_tail_tokens"] == 0
    assert kw["wall_timeout_sec"] == 1800
    assert kw["max_total_tokens"] == 50_000_000
    assert kw["allow_internet"] is True
    assert kw["host_user_fallback"] is True

    # 2. Explicit CLI overrides win over saved values.
    rc2 = cli_mod.main(
        [
            "--resume",
            str(run_dir),
            "--wall-timeout-sec",
            "5400",
            "--max-total-tokens",
            "90000000",
            "--compact-tail-tokens",
            "4096",
            "--skip-verifier",
            "--json",
        ]
    )
    assert rc2 == 0
    kw2 = captured[-1]
    assert kw2["resume"] is True
    assert kw2["acknowledge_uncertain"] is True
    assert kw2["wall_timeout_sec"] == 5400
    assert kw2["max_total_tokens"] == 90_000_000
    assert kw2["compact_tail_tokens"] == 4096
    assert kw2["skip_verifier"] is True

    # 3. Mode detection fallback to `run_state.json` when `run_config.json` is missing.
    run_state_only = tmp_path / "run-single-state-only"
    run_state_only.mkdir()
    (run_state_only / RUN_STATE_FILENAME).write_text(
        RunState(
            run_id="TB4-R2-1.1-Git-008",
            task_slug="demo-task",
            arm=Arm.GIT,
            mode=RunMode.SINGLE,
            status=RunStatus.PAUSED,
            workers_count=1,
            model="deepseek-v4.1-flash",
            provider="opencode",
            git_commit_short="old2222",
            wall_timeout_sec=1200,
            max_total_tokens=20_000_000,
        ).to_json(),
        encoding="utf-8",
    )
    rc3 = cli_mod.main(["--resume", str(run_state_only), "--task", str(task_dir), "--json"])
    assert rc3 == 0
    kw3 = captured[-1]
    assert kw3["arm"] == Arm.GIT
    assert kw3["resume"] is True
    assert kw3["acknowledge_uncertain"] is True
    assert kw3["wall_timeout_sec"] == 1200


def test_cli_resume_routes_silent_prefix_mode_harbor_and_source_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    ckpt_dir = tmp_path / "prefix-harbor-ckpt"
    write_run_config(
        ckpt_dir,
        {
            "mode": "silent-prefix",
            "run_id": "TB4-R2-2.1-003",
            "task_slug": "demo-task",
            "task_dir": str(task_dir),
            "arm": "pf",
            "workers_count": 1,
            "model": "gpt-6.2-sol",
            "provider": "openai",
            "reasoning_effort": "high",
            "compact_threshold_tokens": 60_000,
            "compact_tail_tokens": 1024,
            "wall_timeout_sec": 1800,
            "allow_internet": True,
            "host_user_fallback": False,
            "checkpoint_dir": str(ckpt_dir),
            "fork_at_turns": 15,
            "fork_at_tokens": 50_000,
            "task_prompt": "Solve carefully.",
            "git_commit_short": "old3333",
        },
    )

    captured: list[dict[str, Any]] = []

    def _fake_prefix(**kwargs: Any) -> SilentPrefixResult:
        captured.append(kwargs)
        return _make_fake_silent_prefix_result(
            Path(kwargs["checkpoint_dir"]),
            stop_reason="fork_checkpoint",
            fork_at_turns=kwargs["fork_at_turns"],
            fork_at_tokens=kwargs["fork_at_tokens"],
        )

    monkeypatch.setattr(cli_mod, "run_silent_prefix", _fake_prefix)

    # 1. Resume with overrides on wall_timeout_sec and fork_at_turns.
    rc = cli_mod.main(
        [
            "--resume",
            str(ckpt_dir),
            "--wall-timeout-sec",
            "4800",
            "--fork-at-turns",
            "25",
            "--compact-tail-tokens",
            "0",
        ]
    )
    assert rc == 0
    kw = captured[-1]
    assert kw["checkpoint_dir"] == ckpt_dir.resolve()
    assert kw["resume"] is True
    assert kw["acknowledge_uncertain"] is True
    assert kw["task_dir"] == task_dir.resolve()
    assert kw["provider"].model == "gpt-6.2-sol"
    assert kw["provider"].reasoning_effort == "high"
    assert kw["wall_timeout_sec"] == 4800
    assert kw["fork_at_turns"] == 25
    assert kw["fork_at_tokens"] == 50_000
    assert kw["compact_tail_tokens"] == 0
    assert kw["allow_internet"] is True
    assert kw["host_user_fallback"] is False
    assert kw["run_id"] == "TB4-R2-2.1-003"

    # 2. Resume plain `--source-dir` silent-prefix (task_dir=None, task_slug="track-b-prefix") must NOT fail.
    src_dir = tmp_path / "plain-src"
    src_dir.mkdir()
    plain_ckpt = tmp_path / "prefix-plain-ckpt"
    write_run_config(
        plain_ckpt,
        {
            "mode": "silent-prefix",
            "run_id": "silent-prefix-plain",
            "task_slug": "track-b-prefix",
            "task_dir": None,
            "source_dir": str(src_dir),
            "model": "deepseek-v4.1-flash",
            "fork_at_turns": 5,
            "fork_at_tokens": None,
        },
    )
    rc2 = cli_mod.main(["--resume", str(plain_ckpt)])
    assert rc2 == 0
    kw2 = captured[-1]
    assert kw2["checkpoint_dir"] == plain_ckpt.resolve()
    assert kw2["task_dir"] is None
    assert kw2["source_dir"] == str(src_dir)
    assert kw2["fork_at_turns"] == 5
    assert kw2["resume"] is True
    assert kw2["acknowledge_uncertain"] is True


def test_cli_resume_routes_resume_fork_mode_with_reconstruction_and_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    ckpt_dir = tmp_path / "saved-ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / FORK_MANIFEST_FILENAME).write_text(
        json.dumps(
            {
                "task_dir": str(task_dir),
                "docker_image": "custom-tb4:latest",
                "provider_identity": "openai/gpt-6.2-sol",
            }
        ),
        encoding="utf-8",
    )

    fork_run_dir = tmp_path / "fork-arm-git-run"
    write_run_config(
        fork_run_dir,
        {
            "mode": "resume-fork",
            "run_id": "TB4-R2-2.2-Git-004",
            "task_slug": "demo-task",
            "task_dir": None,  # Verify fallback to checkpoint manifest.json!
            "arm": "git",
            "workers_count": 1,
            "model": "gpt-6.2-sol",
            "provider": "openai",
            "protocol": "responses",
            "reasoning_effort": "medium",
            "reasoning_summary": "concise",
            "compact_threshold_tokens": 70_000,
            "compact_tail_tokens": 2048,
            "wall_timeout_sec": 1800,
            "max_total_tokens": 30_000_000,
            "allow_internet": True,
            "host_user_fallback": True,
            "checkpoint_dir": str(ckpt_dir),
            "git_commit_short": "old4444",
        },
    )

    captured: list[tuple[Any, dict[str, Any]]] = []

    def _fake_fork(ckpt: Any, **kwargs: Any) -> ForkArmRunResult:
        captured.append((ckpt, kwargs))
        return _make_fake_fork_arm_result(
            checkpoint_dir=Path(ckpt),
            arm=kwargs["arm"],
            run_dir=Path(kwargs["run_dir"]),
            run_id=kwargs["run_id"] or "fork-git",
            task_slug="demo-task",
            model=kwargs["provider"].model,
            provider_name=kwargs["provider"].provider,
        )

    monkeypatch.setattr(cli_mod, "run_fork_arm", _fake_fork)

    rc = cli_mod.main(
        [
            "--resume",
            str(fork_run_dir),
            "--wall-timeout-sec",
            "7200",
            "--max-total-tokens",
            "60000000",
            "--skip-verifier",
        ]
    )
    assert rc == 0
    assert len(captured) == 1
    ckpt_arg, kw = captured[0]
    assert ckpt_arg == str(ckpt_dir)
    assert kw["arm"] == Arm.GIT
    assert kw["run_dir"] == fork_run_dir.resolve()
    assert kw["resume"] is True
    assert kw["acknowledge_uncertain"] is True
    assert kw["task_dir"] == task_dir.resolve()
    assert kw["docker_image"] == "custom-tb4:latest"
    assert kw["provider"].model == "gpt-6.2-sol"
    assert kw["provider"].reasoning_summary == "concise"
    assert kw["compact_threshold_tokens"] == 70_000
    assert kw["compact_tail_tokens"] == 2048
    assert kw["wall_timeout_sec"] == 7200
    assert kw["max_total_tokens"] == 60_000_000
    assert kw["allow_internet"] is True
    assert kw["host_user_fallback"] is True
    assert kw["skip_verifier"] is True
    assert kw["run_id"] == "TB4-R2-2.2-Git-004"


# ---------------------------------------------------------------------------
# 4. Warn-only Operator Sovereignty checks (git commit / config drift NEVER blocks)
# ---------------------------------------------------------------------------


def test_cli_resume_warns_only_on_git_commit_and_config_drift_never_blocks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    run_dir = tmp_path / "run-drift-single"
    write_run_config(
        run_dir,
        {
            "mode": "single",
            "run_id": "TB4-R2-1.1-PF-009",
            "task_dir": str(task_dir),
            "arm": "pf",
            "model": "deepseek-v4.1-flash",
            "wall_timeout_sec": 1800,
            "max_total_tokens": 50_000_000,
            "compact_tail_tokens": 16_000,
            "repo_root": "/old/repo/path",
            "git_commit_short": "aaaa111",
            "git_dirty": False,
        },
    )

    captured: list[dict[str, Any]] = []

    def _fake_single(**kwargs: Any) -> SingleAgentResult:
        captured.append(kwargs)
        return _make_fake_single_result(
            run_id=kwargs["run_id"],
            task_slug="demo-task",
            arm=kwargs["arm"],
            run_dir=Path(kwargs["run_dir"]),
            model=kwargs["provider"].model,
            provider_name=kwargs["provider"].provider,
            git_commit_short=kwargs["git_commit_short"],
        )

    monkeypatch.setattr(cli_mod, "run_single_agent", _fake_single)
    monkeypatch.setattr(
        cli_mod,
        "collect_repo_metadata",
        lambda: RepoMetadata(repo_root="/new/repo/path", git_commit_short="bbbb222", git_dirty=True),
    )

    with caplog.at_level(logging.WARNING, logger=cli_mod.logger.name):
        rc = cli_mod.main(
            [
                "--resume",
                str(run_dir),
                "--model",
                "gpt-6.2-sol",
                "--wall-timeout-sec",
                "3600",
                "--max-total-tokens",
                "100000000",
                "--json",
            ]
        )

    assert rc == 0
    assert len(captured) == 1
    assert captured[0]["provider"].model == "gpt-6.2-sol"
    assert captured[0]["provider"].protocol == "responses"
    assert captured[0]["wall_timeout_sec"] == 3600
    assert captured[0]["max_total_tokens"] == 100_000_000

    warn_messages = [rec.message for rec in caplog.records if rec.levelno == logging.WARNING]
    assert any("git_dirty=true" in msg for msg in warn_messages)
    assert any("git commit drift" in msg and "aaaa111" in msg and "bbbb222" in msg for msg in warn_messages)
    assert any("repo_root drift" in msg for msg in warn_messages)
    assert any("model saved=deepseek-v4.1-flash override=gpt-6.2-sol" in msg for msg in warn_messages)
    assert any("wall_timeout_sec saved=1800 override=3600" in msg for msg in warn_messages)
    assert any("max_total_tokens saved=50000000 override=100000000" in msg for msg in warn_messages)


# ---------------------------------------------------------------------------
# 5. Live signature wiring smoke test: `cli.main` -> real `run_single_agent`
# ---------------------------------------------------------------------------


def test_cli_single_fresh_and_resume_real_single_agent_local_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exercise real `run_single_agent` through `cli_mod.main` for both fresh launch and `--resume`."""
    task_dir = _make_fake_task_dir(tmp_path, slug="local-roundtrip")
    seed_dir = tmp_path / "seed"
    seed_dir.mkdir()
    (seed_dir / "hello.txt").write_text("seed\n", encoding="utf-8")
    fake_bin_dir = tmp_path / "native-bin"
    fake_bin_dir.mkdir()
    for bin_name in ("pf", "pf-fsop", "pf-trace"):
        p = fake_bin_dir / bin_name
        p.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        p.chmod(0o755)
    run_dir = tmp_path / "run-single-real"

    call_idx = 0

    def _mock_transport(_prov: Any, _sid: str, _body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal call_idx
        call_idx += 1
        observed["http_status"] = 200
        observed["done"] = True
        observed["finish"] = "stop"
        observed["usage"] = {"prompt_tokens": 100, "completion_tokens": 20}
        return {"role": "assistant", "content": f"SINGLE_OK_{call_idx}"}

    def _wrapped_single(*args: Any, **kwargs: Any) -> SingleAgentResult:
        return run_single_agent(
            *args,
            use_local_workspace=True,
            seed_dir_override=seed_dir,
            transport=_mock_transport,
            wait=lambda _s: None,
            **kwargs,
        )

    monkeypatch.setattr(cli_mod, "run_single_agent", _wrapped_single)

    # 1. Fresh `--mode single --arm git` run writes `run_config.json` with `mode="single"`.
    rc1 = cli_mod.main(
        [
            "--mode",
            "single",
            "--task",
            str(task_dir),
            "--arm",
            "git",
            "--model",
            "deepseek-v4.1-flash",
            "--run-id",
            "TB4-R2-1.1-Git-010",
            "--run-dir",
            str(run_dir),
            "--native-bin-dir",
            str(fake_bin_dir),
            "--skip-verifier",
            "--json",
        ]
    )
    assert rc1 == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["mode"] == "single"
    assert out1["arm"] == "git"
    assert out1["status"] == "completed"
    saved_cfg = json.loads((run_dir / RUN_CONFIG_FILENAME).read_text(encoding="utf-8"))
    assert saved_cfg["mode"] == "single"

    # 2. Unified `--resume <run_dir>` auto-detects `mode="single"` and completes cleanly.
    rc2 = cli_mod.main(
        [
            "--resume",
            str(run_dir),
            "--native-bin-dir",
            str(fake_bin_dir),
            "--wall-timeout-sec",
            "7200",
            "--skip-verifier",
            "--json",
        ]
    )
    assert rc2 == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["mode"] == "single"
    assert out2["arm"] == "git"
    assert out2["status"] == "completed"
