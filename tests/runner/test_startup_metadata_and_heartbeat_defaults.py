"""Unit tests for TB4-R2-1.1: startup repo metadata, run_config persistence, and gpt-6.2-sol defaults."""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from typing import Any

import pytest

import pf_runner.cli as cli_mod
import pf_runner.orchestrator as orch_mod
from pf_runner.contracts import (
    Arm,
    RunMode,
    RunState,
    RunStatus,
    SummaryMetrics,
)
from pf_runner.host_provider import (
    DEFAULT_IDLE_TIMEOUT_SECONDS,
    DEFAULT_RESPONSES_IDLE_TIMEOUT_SECONDS,
    DEFAULT_RESPONSES_REASONING_SUMMARY,
    Provider,
)
from pf_runner.orchestrator import (
    RUN_CONFIG_FILENAME,
    MultiWorkerOrchestrator,
    RepoMetadata,
    RunConfig,
    RunResult,
    collect_repo_metadata,
    current_git_commit_short,
    current_git_dirty,
)


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_git_repo(repo: Path) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    (repo / "hello.txt").write_text("hello\n", encoding="utf-8")
    _git(repo, "add", "hello.txt")
    _git(repo, "commit", "-m", "chore: init")
    return _git(repo, "rev-parse", "--short=7", "HEAD")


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


def _make_fake_run_result(cfg: RunConfig) -> RunResult:
    commit = cfg.git_commit_short or "abc1234"
    state = RunState(
        run_id=cfg.run_id,
        task_slug=cfg.task_dir.name,
        arm=cfg.arm,
        mode=RunMode.TRACK_A,
        status=RunStatus.COMPLETED,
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
        status=RunStatus.COMPLETED,
        workers_count=cfg.workers_count,
        model=cfg.provider.model,
        provider=cfg.provider.provider,
        git_commit_short=commit,
        started_at="2026-12-06T00:00:00Z",
    )
    return RunResult(
        run_dir=cfg.run_dir,
        run_state=state,
        summary=summary,
        summary_path=cfg.run_dir / "summary.json",
    )


# ---------------------------------------------------------------------------
# 1. Repo metadata collection (clean, dirty, worktree, non-git, git missing)
# ---------------------------------------------------------------------------


def test_collect_repo_metadata_clean_dirty_and_worktree(tmp_path: Path) -> None:
    repo = tmp_path / "main-repo"
    head_short = _init_git_repo(repo)

    # Clean repository
    meta_clean = collect_repo_metadata(repo)
    assert meta_clean.repo_root == str(repo.resolve())
    assert meta_clean.git_commit_short == head_short
    assert len(meta_clean.git_commit_short) == 7
    assert meta_clean.git_dirty is False

    # Dirty via tracked modification
    (repo / "hello.txt").write_text("modified\n", encoding="utf-8")
    meta_mod = collect_repo_metadata(repo)
    assert meta_mod.git_dirty is True
    assert meta_mod.git_commit_short == head_short

    # Restore clean, then dirty via untracked file
    _git(repo, "checkout", "--", "hello.txt")
    assert current_git_dirty(repo) is False
    (repo / "untracked.tmp").write_text("temp\n", encoding="utf-8")
    assert current_git_dirty(repo) is True
    (repo / "untracked.tmp").unlink()

    # Git worktree resolves repo_root to the worktree directory, not main repo
    wt = tmp_path / "wt-isolated"
    _git(repo, "worktree", "add", "-b", "feat/wt-test", str(wt))
    meta_wt = collect_repo_metadata(wt)
    assert meta_wt.repo_root == str(wt.resolve())
    assert meta_wt.git_commit_short == head_short
    assert meta_wt.git_dirty is False


def test_collect_repo_metadata_non_git_and_missing_git_graceful_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    non_git = tmp_path / "outside-git"
    non_git.mkdir()
    meta = collect_repo_metadata(non_git)
    assert meta.repo_root == str(non_git.resolve())
    assert meta.git_commit_short == "unknown"
    assert meta.git_dirty is False

    # Simulate git binary unavailable (FileNotFoundError)
    def _missing_git(*_args: Any, **_kwargs: Any) -> Any:
        raise FileNotFoundError("git not found")

    monkeypatch.setattr(orch_mod.subprocess, "run", _missing_git)
    assert current_git_commit_short(non_git) == "unknown"
    assert current_git_dirty(non_git) is False
    fallback = collect_repo_metadata(non_git)
    assert fallback.repo_root == str(non_git.resolve())
    assert fallback.git_commit_short == "unknown"
    assert fallback.git_dirty is False


# ---------------------------------------------------------------------------
# 2. CLI startup first-line printing, logging, and non-blocking sovereignty
# ---------------------------------------------------------------------------


def test_cli_prints_and_logs_startup_repo_metadata_first_line(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    run_dir = tmp_path / "run-clean"
    captured: list[RunConfig] = []

    def _fake_run(cfg: RunConfig) -> RunResult:
        captured.append(cfg)
        return _make_fake_run_result(cfg)

    clean_meta = RepoMetadata(
        repo_root="/fake/repo/provenancefs",
        git_commit_short="b3abde4",
        git_dirty=False,
    )
    monkeypatch.setattr(cli_mod, "collect_repo_metadata", lambda: clean_meta)
    monkeypatch.setattr(cli_mod, "run_multi_worker", _fake_run)

    with caplog.at_level(logging.INFO, logger=cli_mod.logger.name):
        rc = cli_mod.main(
            [
                "--task",
                str(task_dir),
                "--arm",
                "pf",
                "--run-dir",
                str(run_dir),
            ]
        )

    assert rc == 0
    out_lines = capsys.readouterr().out.splitlines()
    assert out_lines, "Expected startup line on stdout"
    assert out_lines[0] == (
        "pf-runner startup: repo_root=/fake/repo/provenancefs git_commit_short=b3abde4 git_dirty=false"
    )
    assert any(
        rec.levelno == logging.INFO and "repo_root=/fake/repo/provenancefs" in rec.message
        for rec in caplog.records
    )
    assert captured[-1].repo_root == "/fake/repo/provenancefs"
    assert captured[-1].git_commit_short == "b3abde4"
    assert captured[-1].git_dirty is False


def test_cli_json_mode_keeps_stdout_valid_json_and_emits_dirty_warning_non_blocking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    run_dir = tmp_path / "run-dirty-resume"
    run_dir.mkdir(parents=True)
    (run_dir / RUN_CONFIG_FILENAME).write_text(
        json.dumps(
            {
                "run_id": "TB4-R2-1.1-PF-001",
                "task_dir": str(task_dir),
                "arm": "pf",
                "workers_count": 3,
                "model": "gpt-6.2-sol",
            }
        ),
        encoding="utf-8",
    )

    captured: list[RunConfig] = []

    def _fake_run(cfg: RunConfig) -> RunResult:
        captured.append(cfg)
        return _make_fake_run_result(cfg)

    dirty_meta = RepoMetadata(
        repo_root="/fake/repo/dirty-wt",
        git_commit_short="1234567",
        git_dirty=True,
    )
    monkeypatch.setattr(cli_mod, "collect_repo_metadata", lambda: dirty_meta)
    monkeypatch.setattr(cli_mod, "run_multi_worker", _fake_run)

    with caplog.at_level(logging.WARNING, logger=cli_mod.logger.name):
        rc = cli_mod.main(["--resume", str(run_dir), "--json"])

    # Operator sovereignty: dirty working tree NEVER blocks `--resume`
    assert rc == 0
    streams = capsys.readouterr()
    err_lines = streams.err.splitlines()
    assert err_lines[0] == (
        "pf-runner startup: repo_root=/fake/repo/dirty-wt git_commit_short=1234567 git_dirty=true"
    )
    payload = json.loads(streams.out)
    assert payload["repo_root"] == "/fake/repo/dirty-wt"
    assert payload["git_commit_short"] == "1234567"
    assert payload["git_dirty"] is True
    assert any(
        rec.levelno == logging.WARNING and "git_dirty=true" in rec.message
        for rec in caplog.records
    )
    assert captured[-1].repo_root == "/fake/repo/dirty-wt"
    assert captured[-1].git_commit_short == "1234567"
    assert captured[-1].git_dirty is True


def test_cli_outside_git_warns_and_never_blocks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    run_dir = tmp_path / "run-nogit"
    unknown_meta = RepoMetadata(
        repo_root="/tmp/no-git-here",
        git_commit_short="unknown",
        git_dirty=False,
    )
    monkeypatch.setattr(cli_mod, "collect_repo_metadata", lambda: unknown_meta)
    monkeypatch.setattr(cli_mod, "run_multi_worker", _make_fake_run_result)

    with caplog.at_level(logging.WARNING, logger=cli_mod.logger.name):
        rc = cli_mod.main(["--task", str(task_dir), "--arm", "git", "--run-dir", str(run_dir)])

    assert rc == 0
    first_line = capsys.readouterr().out.splitlines()[0]
    assert first_line == "pf-runner startup: repo_root=/tmp/no-git-here git_commit_short=unknown git_dirty=false"
    assert any(
        rec.levelno == logging.WARNING and "git metadata unavailable" in rec.message
        for rec in caplog.records
    )


# ---------------------------------------------------------------------------
# 3. Orchestrator `run_config.json` persistence & warn-only sovereignty audit
# ---------------------------------------------------------------------------


def test_orchestrator_persists_repo_metadata_and_warns_without_blocking(tmp_path: Path) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    run_dir = tmp_path / "run-meta-persist"
    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        run_id="TB4-R1-4.2-PF-001",
        provider=Provider.openai_gpt_62_sol(),
        workers_count=1,
        repo_root="/home/feiyang/codes/provenancefs-wt-1.1",
        git_commit_short="b3abde4",
        git_dirty=True,
    )
    orch = MultiWorkerOrchestrator(cfg)
    orch._audit_launch_and_resume()
    orch._persist_state(status=RunStatus.RUNNING)

    saved_cfg = json.loads((run_dir / RUN_CONFIG_FILENAME).read_text(encoding="utf-8"))
    assert saved_cfg["repo_root"] == "/home/feiyang/codes/provenancefs-wt-1.1"
    assert saved_cfg["git_commit_short"] == "b3abde4"
    assert saved_cfg["git_dirty"] is True
    assert any(w.code == "git_dirty" for w in orch._warnings)

    # Resume from a different repo_root emits warn-only repo_root_drift without blocking
    resumed_cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        run_id="TB4-R1-4.2-PF-001",
        provider=Provider.openai_gpt_62_sol(),
        workers_count=1,
        resume=True,
        repo_root="/home/feiyang/codes/provenancefs",
        git_commit_short="b3abde4",
        git_dirty=False,
    )
    resumed_orch = MultiWorkerOrchestrator(resumed_cfg)
    resumed_orch._audit_launch_and_resume()
    resumed_orch._persist_state(status=RunStatus.RUNNING)

    assert any(w.code == "repo_root_drift" for w in resumed_orch._warnings)
    updated_cfg = json.loads((run_dir / RUN_CONFIG_FILENAME).read_text(encoding="utf-8"))
    assert updated_cfg["repo_root"] == "/home/feiyang/codes/provenancefs"
    assert updated_cfg["git_dirty"] is False


# ---------------------------------------------------------------------------
# 4. Calibrated gpt-6.2-sol defaults (reasoning_summary="concise", idle=480s)
# ---------------------------------------------------------------------------


def test_gpt_62_sol_heartbeat_calibrated_defaults_and_overrides() -> None:
    assert DEFAULT_RESPONSES_REASONING_SUMMARY == "concise"
    assert DEFAULT_RESPONSES_IDLE_TIMEOUT_SECONDS == 480.0
    assert DEFAULT_IDLE_TIMEOUT_SECONDS == 180.0

    gpt = Provider.openai_gpt_62_sol()
    assert gpt.reasoning_summary == "concise"
    assert gpt.timeout_seconds == 480.0
    body = gpt.body([{"role": "user", "content": "ping"}])
    assert body["reasoning"] == {"effort": "medium", "summary": "concise"}

    # Explicit overrides remain fully supported
    gpt_auto = Provider.openai_gpt_62_sol(reasoning_summary="auto", timeout_seconds=360.0)
    assert gpt_auto.reasoning_summary == "auto"
    assert gpt_auto.timeout_seconds == 360.0

    # DeepSeek preset remains unaffected
    ds = Provider.opencode_deepseek_v41_flash()
    assert ds.timeout_seconds == 180.0
    assert ds.reasoning_summary is None
