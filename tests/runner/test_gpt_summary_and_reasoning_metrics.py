"""Unit and offline-replay tests for WP-C: `reasoning.summary` & `retained_reasoning_tokens`."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

import pf_runner.cli as cli_mod
from pf_runner.compaction import compact_tier2
from pf_runner.contracts import (
    RUN_STATE_FILENAME,
    SESSION_DB_FILENAME,
    WORKERS_DIRNAME,
    Arm,
    CostTimingMetrics,
    RunMode,
    RunState,
    RunStatus,
    SummaryMetrics,
)
from pf_runner.host_archive import archive, encode, finish_attempt, start_attempt, summarize_session_usage
from pf_runner.host_loop import run_session
from pf_runner.host_provider import (
    TOOLS,
    Provider,
    incompatible_history_error,
    reasoning_summary_unsupported_error,
    server_error,
)
from pf_runner.metrics import collect_summary_metrics
from pf_runner.orchestrator import (
    RUN_CONFIG_FILENAME,
    MultiWorkerOrchestrator,
    RunConfig,
    RunResult,
)

# ---------------------------------------------------------------------------
# 1. Provider.reasoning_summary validation, identity exclusion, and body()
# ---------------------------------------------------------------------------


def test_provider_reasoning_summary_validation_and_presets() -> None:
    gpt_default = Provider.openai_gpt_62_sol()
    assert gpt_default.protocol == "responses"
    assert gpt_default.reasoning_effort == "medium"
    assert gpt_default.reasoning_summary == "concise"

    for mode in ("auto", "concise", "detailed", None):
        p = Provider.openai_gpt_62_sol(reasoning_summary=mode)
        assert p.reasoning_summary == mode

    for bad in ("none", "verbose", "", "AUTO"):
        with pytest.raises(ValueError, match="reasoning_summary"):
            Provider.openai_gpt_62_sol(reasoning_summary=bad)

    ds = Provider.opencode_deepseek_v41_flash()
    assert ds.protocol == "chat_completions"
    assert ds.reasoning_summary is None

    with pytest.raises(ValueError, match="reasoning_summary"):
        Provider(
            provider="opencode",
            endpoint="https://opencode.ai/inference/go/openai/v1/chat/completions",
            model="deepseek-v4.1-flash",
            api_key_env="OPENCODE_API_KEY",
            protocol="chat_completions",
            reasoning_summary="auto",
        )


def test_provider_identity_excludes_reasoning_summary() -> None:
    p_auto = Provider.openai_gpt_62_sol(reasoning_summary="auto")
    p_detailed = Provider.openai_gpt_62_sol(reasoning_summary="detailed")
    p_none = Provider.openai_gpt_62_sol(reasoning_summary=None)

    assert "reasoning_summary" not in p_auto.identity
    assert p_auto.identity == p_detailed.identity == p_none.identity


def test_responses_body_constructs_effort_and_summary_independently() -> None:
    msgs = [{"role": "user", "content": "hi"}]

    # Both effort and summary
    p_both = Provider.openai_gpt_62_sol(reasoning_summary="auto")
    body_both = p_both.body(msgs, TOOLS)
    assert body_both["reasoning"] == {"effort": "medium", "summary": "auto"}

    # Only effort (summary disabled)
    p_effort_only = Provider.openai_gpt_62_sol(reasoning_summary=None)
    body_effort = p_effort_only.body(msgs)
    assert body_effort["reasoning"] == {"effort": "medium"}

    # Only summary (effort=None)
    p_summary_only = Provider(
        provider="openai",
        endpoint="https://api.openai.com/v1/responses",
        model="gpt-6.2-sol",
        api_key_env="OPENAI_API_KEY",
        protocol="responses",
        replay_family="openai-responses",
        reasoning_effort=None,
        reasoning_field=None,
        reasoning_summary="concise",
    )
    body_summary = p_summary_only.body(msgs)
    assert body_summary["reasoning"] == {"summary": "concise"}

    # Neither effort nor summary -> no "reasoning" key
    p_neither = Provider(
        provider="openai",
        endpoint="https://api.openai.com/v1/responses",
        model="gpt-6.2-sol",
        api_key_env="OPENAI_API_KEY",
        protocol="responses",
        replay_family="openai-responses",
        reasoning_effort=None,
        reasoning_field=None,
        reasoning_summary=None,
    )
    body_neither = p_neither.body(msgs)
    assert "reasoning" not in body_neither


# ---------------------------------------------------------------------------
# 2. reasoning_summary_unsupported_error() vs incompatible_history_error()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "msg",
    [
        "Your organization must be verified to generate reasoning summaries. Please go to: https://platform.openai.com/settings/organization/general",
        "Organization must be verified to generate reasoning summary.",
        "Unsupported value for 'reasoning.summary'",
        "Unsupported parameter: 'reasoning.summary' is not supported with this model.",
        "Invalid value for 'reasoning.summary': 'detailed' does not support this model.",
        "Unrecognized request argument supplied: reasoning.summary",
        "reasoning.summary is not supported for this deployment",
        "REASONING_SUMMARY not allowed on this endpoint",
    ],
)
def test_reasoning_summary_unsupported_error_matches_and_never_triggers_incompatible_history(msg: str) -> None:
    assert reasoning_summary_unsupported_error(msg) is True
    assert incompatible_history_error(msg) is False
    err = server_error(400, {"error": {"type": "invalid_request_error", "message": msg}})
    assert err.kind == "rejected"
    assert err.http_status == 400


@pytest.mark.parametrize(
    "msg",
    [
        "Invalid value for 'reasoning.effort': 'ultra' is not supported.",
        "Missing required parameter: 'model'",
        "Unsupported field: reasoning_content",
        "Item 'fc_123' of type 'function_call' was provided without its required 'reasoning' item.",
        "Your input exceeds the context window of this model.",
    ],
)
def test_reasoning_summary_unsupported_error_rejects_unrelated_errors(msg: str) -> None:
    assert reasoning_summary_unsupported_error(msg) is False


# ---------------------------------------------------------------------------
# 3. CLI --reasoning-summary, _UNSET sentinel, run_config.json, and --resume
# ---------------------------------------------------------------------------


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
    state = RunState(
        run_id=cfg.run_id,
        task_slug=cfg.task_dir.name,
        arm=cfg.arm,
        mode=RunMode.TRACK_A,
        status=RunStatus.COMPLETED,
        workers_count=cfg.workers_count,
        model=cfg.provider.model,
        provider=cfg.provider.provider,
        git_commit_short="abc1234",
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
        git_commit_short="abc1234",
        started_at="2026-12-05T00:00:00Z",
    )
    return RunResult(
        run_dir=cfg.run_dir,
        run_state=state,
        summary=summary,
        summary_path=cfg.run_dir / "summary.json",
    )


def test_resolve_provider_unset_sentinel_and_yaml(tmp_path: Path) -> None:
    # Omitted -> preserves gpt-6.2-sol preset default ("concise")
    p_default = cli_mod.resolve_provider(model="gpt-6.2-sol")
    assert p_default.reasoning_summary == "concise"

    # Explicit "none" or None -> forces None
    assert cli_mod.resolve_provider(model="gpt-6.2-sol", reasoning_summary="none").reasoning_summary is None
    assert cli_mod.resolve_provider(model="gpt-6.2-sol", reasoning_summary=None).reasoning_summary is None
    assert cli_mod.resolve_provider(model="gpt-6.2-sol", reasoning_summary="detailed").reasoning_summary == "detailed"

    # Chat completions preset keeps None; explicit "none" stays None; "auto" raises
    assert cli_mod.resolve_provider(model="deepseek-v4.1-flash").reasoning_summary is None
    assert cli_mod.resolve_provider(model="deepseek-v4.1-flash", reasoning_summary="none").reasoning_summary is None
    with pytest.raises(ValueError, match="reasoning_summary"):
        cli_mod.resolve_provider(model="deepseek-v4.1-flash", reasoning_summary="auto")

    # YAML config preservation when omitted vs override when "none"
    cfg_yaml = tmp_path / "provider.yaml"
    cfg_yaml.write_text(
        "\n".join(
            [
                "provider: openai",
                "endpoint: https://api.openai.com/v1/responses",
                "model: gpt-6.2-sol",
                "api_key_env: OPENAI_API_KEY",
                "protocol: responses",
                "replay_family: openai-responses",
                "reasoning_effort: medium",
                "reasoning_field: null",
                "reasoning_summary: concise",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert cli_mod.resolve_provider(config_path=cfg_yaml).reasoning_summary == "concise"
    assert cli_mod.resolve_provider(config_path=cfg_yaml, reasoning_summary="none").reasoning_summary is None


def test_cli_reasoning_summary_fresh_and_resume_restoration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = cli_mod.build_parser()
    assert parser.parse_args(["--resume", "/tmp/run-x"]).reasoning_summary is None
    for choice in ("auto", "concise", "detailed", "none"):
        assert parser.parse_args(["--resume", "/tmp/run-x", "--reasoning-summary", choice]).reasoning_summary == choice

    task_dir = _make_fake_task_dir(tmp_path)
    run_dir = tmp_path / "TB4-R1-4.2-PF-099"
    run_dir.mkdir(parents=True)

    captured: list[RunConfig] = []

    def _fake_run(cfg: RunConfig) -> RunResult:
        captured.append(cfg)
        return _make_fake_run_result(cfg)

    monkeypatch.setattr(cli_mod, "run_multi_worker", _fake_run)

    # Fresh run: omitted keeps preset "concise", explicit "none" forces None
    assert (
        cli_mod.main(
            [
                "--task",
                str(task_dir),
                "--arm",
                "pf",
                "--model",
                "gpt-6.2-sol",
                "--run-dir",
                str(run_dir),
                "--json",
            ]
        )
        == 0
    )
    assert captured[-1].provider.reasoning_summary == "concise"

    assert (
        cli_mod.main(
            [
                "--task",
                str(task_dir),
                "--arm",
                "pf",
                "--model",
                "gpt-6.2-sol",
                "--reasoning-summary",
                "none",
                "--run-dir",
                str(run_dir),
                "--json",
            ]
        )
        == 0
    )
    assert captured[-1].provider.reasoning_summary is None

    # Resume 1: saved "detailed" restored when flag omitted
    (run_dir / RUN_CONFIG_FILENAME).write_text(
        json.dumps(
            {
                "run_id": "TB4-R1-4.2-PF-099",
                "task_dir": str(task_dir),
                "arm": "pf",
                "workers_count": 3,
                "model": "gpt-6.2-sol",
                "reasoning_effort": "high",
                "reasoning_summary": "detailed",
            }
        ),
        encoding="utf-8",
    )
    assert cli_mod.main(["--resume", str(run_dir), "--json"]) == 0
    assert captured[-1].provider.reasoning_summary == "detailed"

    # Resume 2: saved explicit null/None restored as None (NOT reverted to preset "auto")
    (run_dir / RUN_CONFIG_FILENAME).write_text(
        json.dumps(
            {
                "run_id": "TB4-R1-4.2-PF-099",
                "task_dir": str(task_dir),
                "arm": "pf",
                "workers_count": 3,
                "model": "gpt-6.2-sol",
                "reasoning_effort": "medium",
                "reasoning_summary": None,
            }
        ),
        encoding="utf-8",
    )
    assert cli_mod.main(["--resume", str(run_dir), "--json"]) == 0
    assert captured[-1].provider.reasoning_summary is None

    # Resume 3: explicit CLI flag overrides saved null
    assert cli_mod.main(["--resume", str(run_dir), "--reasoning-summary", "concise", "--json"]) == 0
    assert captured[-1].provider.reasoning_summary == "concise"

    # Resume 4: legacy run_config.json without "reasoning_summary" key preserves preset default ("concise")
    (run_dir / RUN_CONFIG_FILENAME).write_text(
        json.dumps(
            {
                "run_id": "TB4-R1-4.2-PF-099",
                "task_dir": str(task_dir),
                "arm": "pf",
                "workers_count": 3,
                "model": "gpt-6.2-sol",
                "reasoning_effort": "medium",
            }
        ),
        encoding="utf-8",
    )
    assert cli_mod.main(["--resume", str(run_dir), "--json"]) == 0
    assert captured[-1].provider.reasoning_summary == "concise"


def test_cli_resume_cross_model_and_config_reasoning_summary_sovereignty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    captured: list[RunConfig] = []

    def _fake_run(cfg: RunConfig) -> RunResult:
        captured.append(cfg)
        return _make_fake_run_result(cfg)

    monkeypatch.setattr(cli_mod, "run_multi_worker", _fake_run)

    # 1. Resuming a saved gpt-6.2-sol run with --model deepseek-v4.1-flash succeeds with reasoning_summary=None
    gpt_run = tmp_path / "TB4-R1-4.2-PF-101"
    gpt_run.mkdir(parents=True)
    (gpt_run / RUN_CONFIG_FILENAME).write_text(
        json.dumps(
            {
                "run_id": "TB4-R1-4.2-PF-101",
                "task_dir": str(task_dir),
                "arm": "pf",
                "workers_count": 3,
                "model": "gpt-6.2-sol",
                "protocol": "responses",
                "reasoning_effort": "medium",
                "reasoning_summary": "auto",
            }
        ),
        encoding="utf-8",
    )
    assert cli_mod.main(["--resume", str(gpt_run), "--model", "deepseek-v4.1-flash", "--json"]) == 0
    assert captured[-1].provider.protocol == "chat_completions"
    assert captured[-1].provider.reasoning_summary is None

    # Explicit --reasoning-summary auto with deepseek still fails loud with ValueError
    with pytest.raises(ValueError, match="reasoning_summary"):
        cli_mod.main(
            [
                "--resume",
                str(gpt_run),
                "--model",
                "deepseek-v4.1-flash",
                "--reasoning-summary",
                "auto",
                "--json",
            ]
        )

    # 2. Resuming a saved DeepSeek run with --model gpt-6.2-sol gets GPT's "concise" default (not DeepSeek's null)
    ds_run = tmp_path / "TB4-R1-4.2-PF-102"
    ds_run.mkdir(parents=True)
    (ds_run / RUN_CONFIG_FILENAME).write_text(
        json.dumps(
            {
                "run_id": "TB4-R1-4.2-PF-102",
                "task_dir": str(task_dir),
                "arm": "pf",
                "workers_count": 3,
                "model": "deepseek-v4.1-flash",
                "protocol": "chat_completions",
                "reasoning_effort": "high",
                "reasoning_summary": None,
            }
        ),
        encoding="utf-8",
    )
    assert cli_mod.main(["--resume", str(ds_run), "--model", "gpt-6.2-sol", "--json"]) == 0
    assert captured[-1].provider.protocol == "responses"
    assert captured[-1].provider.reasoning_summary == "concise"

    # 3. Resuming with --config <responses.yaml> preserves YAML's reasoning_summary without clobbering
    resp_yaml = tmp_path / "responses.yaml"
    resp_yaml.write_text(
        "\n".join(
            [
                "provider: openai",
                "endpoint: https://api.openai.com/v1/responses",
                "model: gpt-6.2-sol",
                "api_key_env: OPENAI_API_KEY",
                "protocol: responses",
                "replay_family: openai-responses",
                "reasoning_effort: medium",
                "reasoning_field: null",
                "reasoning_summary: concise",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert cli_mod.main(["--resume", str(ds_run), "--config", str(resp_yaml), "--json"]) == 0
    assert captured[-1].provider.reasoning_summary == "concise"

    # 4. Resuming a GPT run with --config <chat_completions.yaml> succeeds with reasoning_summary=None
    chat_yaml = tmp_path / "chat.yaml"
    chat_yaml.write_text(
        "\n".join(
            [
                "provider: opencode",
                "endpoint: https://opencode.ai/inference/go/openai/v1/chat/completions",
                "model: deepseek-v4.1-flash",
                "api_key_env: OPENCODE_API_KEY",
                "protocol: chat_completions",
                "replay_family: deepseek-chat",
                "reasoning_effort: high",
                "reasoning_field: reasoning_content",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert cli_mod.main(["--resume", str(gpt_run), "--config", str(chat_yaml), "--json"]) == 0
    assert captured[-1].provider.protocol == "chat_completions"
    assert captured[-1].provider.reasoning_summary is None


def test_orchestrator_persists_reasoning_summary_in_run_config(tmp_path: Path) -> None:
    task_dir = _make_fake_task_dir(tmp_path)

    for expected in ("auto", None):
        run_dir = tmp_path / f"run-{expected or 'none'}"
        cfg = RunConfig(
            task_dir=task_dir,
            arm=Arm.PF,
            run_dir=run_dir,
            run_id="TB4-R1-4.2-PF-001",
            provider=Provider.openai_gpt_62_sol(reasoning_summary=expected),
            workers_count=1,
            git_commit_short="abc1234",
        )
        orch = MultiWorkerOrchestrator(cfg)
        orch._persist_state(status=RunStatus.RUNNING)
        saved_cfg = json.loads((run_dir / RUN_CONFIG_FILENAME).read_text(encoding="utf-8"))
        assert "reasoning_summary" in saved_cfg
        assert saved_cfg["reasoning_summary"] == expected


# ---------------------------------------------------------------------------
# 4. retained_reasoning_tokens ledger (archive, contracts, metrics, replay)
# ---------------------------------------------------------------------------


def test_summarize_session_usage_reasoning_tokens_across_formats_and_fallbacks(tmp_path: Path) -> None:
    sess_dir = tmp_path / "sess"
    with archive(sess_dir) as db:
        ident = {"provider": "openai", "model": "gpt-6.2-sol"}
        body = encode({"model": "gpt-6.2-sol", "input": []})

        # 1. Responses API turn with output_tokens_details.reasoning_tokens
        a1, _ = start_attempt(db, "t1", body, ident, purpose="turn")
        finish_attempt(
            db,
            a1,
            1.2,
            "ok",
            {
                "usage": {
                    "input_tokens": 1000,
                    "output_tokens": 400,
                    "input_tokens_details": {"cached_tokens": 600},
                    "output_tokens_details": {"reasoning_tokens": 250},
                }
            },
        )

        # 2. Chat Completions turn with completion_tokens_details.reasoning_tokens
        a2, _ = start_attempt(db, "t2", body, ident, purpose="turn")
        finish_attempt(
            db,
            a2,
            0.8,
            "ok",
            {
                "usage": {
                    "prompt_tokens": 500,
                    "completion_tokens": 300,
                    "prompt_tokens_details": {"cached_tokens": 100},
                    "completion_tokens_details": {"reasoning_tokens": 120},
                }
            },
        )

        # 3. Compaction attempt with reasoning_tokens (tracked separately, NOT in retained_reasoning_tokens)
        a3, _ = start_attempt(db, "c1", body, ident, purpose="compaction")
        finish_attempt(
            db,
            a3,
            0.5,
            "ok",
            {
                "usage": {
                    "input_tokens": 800,
                    "output_tokens": 200,
                    "output_tokens_details": {"reasoning_tokens": 75},
                }
            },
        )

        # 4. Failed attempt (counts as waste, NOT retained_reasoning_tokens)
        a4, _ = start_attempt(db, "t3", body, ident, purpose="turn")
        finish_attempt(
            db,
            a4,
            0.3,
            "transient",
            {
                "usage": {
                    "input_tokens": 200,
                    "output_tokens": 50,
                    "output_tokens_details": {"reasoning_tokens": 40},
                }
            },
            error="timeout",
        )

        # 5. Row with NULL usage JSON but populated DB columns (Level 2 fallback)
        db.execute(
            """
            INSERT INTO attempts(
                logical_id, body_hash, provider, started, latency_s, status,
                charge_for_fuse, purpose, input_tokens, output_tokens, cached_tokens, reasoning_tokens
            ) VALUES ('t4', 'h4', '{}', 1.0, 0.2, 'ok', 150, 'turn', 100, 80, 20, 30)
            """
        )

        # 6. Row whose usage JSON omits reasoning_tokens, falling back to DB reasoning_tokens column
        db.execute(
            """
            INSERT INTO attempts(
                logical_id, body_hash, provider, started, latency_s, status,
                usage, charge_for_fuse, purpose, input_tokens, output_tokens, cached_tokens, reasoning_tokens
            ) VALUES ('t5', 'h5', '{}', 2.0, 0.2, 'ok', '{"input_tokens":50,"output_tokens":40}', 90, 'turn', 50, 40, 0, 15)
            """
        )

        summary = summarize_session_usage(db)

    assert summary.retained_input_tokens == 1000 + 500 + 100 + 50
    assert summary.retained_output_tokens == 400 + 300 + 80 + 40
    assert summary.retained_cached_tokens == 600 + 100 + 20
    assert summary.retained_reasoning_tokens == 250 + 120 + 30 + 15
    assert summary.compaction_reasoning_tokens == 75
    assert summary.compaction_tokens == 800 + 200
    assert summary.waste_tokens == 200 + 50
    # Strict invariant: reasoning tokens are a subset of output tokens and NEVER double-counted in total_tokens
    assert summary.retained_reasoning_tokens <= summary.retained_output_tokens
    assert summary.total_tokens == (
        summary.retained_input_tokens
        + summary.retained_output_tokens
        + summary.compaction_tokens
        + summary.waste_tokens
    )
    dumped = summary.to_dict()
    assert dumped["retained_reasoning_tokens"] == 415
    assert dumped["compaction_reasoning_tokens"] == 75


def test_summarize_session_usage_legacy_db_without_reasoning_column(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.sqlite3"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE attempts(
                id INTEGER PRIMARY KEY,
                status TEXT NOT NULL,
                usage TEXT,
                latency_s REAL,
                charge_for_fuse INTEGER NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT INTO attempts(status, usage, latency_s, charge_for_fuse) VALUES('ok', ?, 1.0, 150)",
            (json.dumps({"input_tokens": 100, "output_tokens": 50}),),
        )
        summary = summarize_session_usage(conn)
    finally:
        conn.close()
    assert summary.retained_reasoning_tokens == 0
    assert summary.compaction_reasoning_tokens == 0
    assert summary.total_tokens == 150


def test_cost_timing_metrics_roundtrip_and_legacy_summary_compat() -> None:
    ct = CostTimingMetrics(
        retained_input_tokens=1000,
        retained_output_tokens=400,
        retained_cached_tokens=500,
        retained_reasoning_tokens=180,
        compaction_tokens=100,
        waste_tokens=50,
        total_tokens=1550,
        logical_llm_ms=2500,
        wall_clock_ms=5000,
        avg_task_duration_ms=1234.5,
    )
    d = ct.to_dict()
    assert d["retained_reasoning_tokens"] == 180
    assert CostTimingMetrics.from_dict(d) == ct

    # Legacy summary.json lacking retained_reasoning_tokens defaults cleanly to 0
    legacy_payload = {
        "schema_version": "pf.summary.v1",
        "run_id": "TB4-R1-4.2-PF-001",
        "task_slug": "demo",
        "arm": "pf",
        "mode": "track-a",
        "status": "completed",
        "workers_count": 3,
        "model": "gpt-6.2-sol",
        "provider": "openai",
        "git_commit_short": "078e3ca",
        "started_at": "2026-12-05T00:00:00Z",
        "cost_timing": {
            "retained_input_tokens": 500,
            "retained_output_tokens": 100,
            "retained_cached_tokens": 200,
            "compaction_tokens": 0,
            "waste_tokens": 0,
            "total_tokens": 600,
            "logical_llm_ms": 1000,
            "wall_clock_ms": 2000,
            "avg_task_duration_ms": None,
        },
    }
    restored = SummaryMetrics.from_dict(legacy_payload)
    assert restored.cost_timing.retained_reasoning_tokens == 0
    assert restored.cost_timing.total_tokens == 600


def test_collect_summary_metrics_aggregates_retained_reasoning_across_workers(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-multi"
    run_dir.mkdir()
    state = RunState(
        run_id="TB4-R1-4.2-PF-001",
        task_slug="demo",
        arm=Arm.PF,
        mode=RunMode.TRACK_A,
        status=RunStatus.COMPLETED,
        workers_count=2,
        model="gpt-6.2-sol",
        provider="openai",
        git_commit_short="078e3ca",
        wall_timeout_sec=1800,
        max_total_tokens=25_000_000,
    )
    (run_dir / RUN_STATE_FILENAME).write_text(state.to_json(), encoding="utf-8")

    # Worker 1: Responses API usage
    with archive(run_dir / WORKERS_DIRNAME / "w1") as db1, db1:
        a1, _ = start_attempt(db1, "t1", encode({"model": "gpt-6.2-sol", "input": []}), {"model": "gpt-6.2-sol"})
        finish_attempt(
            db1,
            a1,
            1.0,
            "ok",
            {
                "usage": {
                    "input_tokens": 1000,
                    "output_tokens": 300,
                    "input_tokens_details": {"cached_tokens": 400},
                    "output_tokens_details": {"reasoning_tokens": 175},
                }
            },
        )

    # Worker 2: Chat Completions usage
    with archive(run_dir / WORKERS_DIRNAME / "w2") as db2, db2:
        a2, _ = start_attempt(
            db2, "t1", encode({"model": "deepseek-v4.1-flash", "messages": []}), {"model": "deepseek-v4.1-flash"}
        )
        finish_attempt(
            db2,
            a2,
            1.0,
            "ok",
            {
                "usage": {
                    "prompt_tokens": 2000,
                    "completion_tokens": 500,
                    "prompt_tokens_details": {"cached_tokens": 1000},
                    "completion_tokens_details": {"reasoning_tokens": 325},
                }
            },
        )

    summary = collect_summary_metrics(run_dir, wall_clock_ms=10_000)
    assert summary.cost_timing.retained_input_tokens == 3000
    assert summary.cost_timing.retained_output_tokens == 800
    assert summary.cost_timing.retained_cached_tokens == 1400
    assert summary.cost_timing.retained_reasoning_tokens == 500
    assert summary.cost_timing.total_tokens == 3800


def test_offline_replay_tb4_pf_005_retained_reasoning_tokens() -> None:
    run_dir = Path("/home/feiyang/codes/provenancefs/runs/TB4-R1-4.2-PF-005")
    if not (run_dir / RUN_STATE_FILENAME).is_file() or not (run_dir / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME).is_file():
        pytest.skip(f"Offline replay directory not present: {run_dir}")

    saved_summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    expected_total = int(saved_summary["cost_timing"]["total_tokens"])
    expected_output = int(saved_summary["cost_timing"]["retained_output_tokens"])

    replayed = collect_summary_metrics(run_dir)
    assert replayed.cost_timing.retained_reasoning_tokens == 35_973
    assert replayed.cost_timing.retained_output_tokens == expected_output
    assert replayed.cost_timing.total_tokens == expected_total
    assert replayed.cost_timing.retained_reasoning_tokens <= replayed.cost_timing.retained_output_tokens


# ---------------------------------------------------------------------------
# 5. Wave 2: Tier 2 compaction drops reasoning_summary + host_loop 400 fallback
# ---------------------------------------------------------------------------


class _DummyWorkspace:
    identity = {"kind": "dummy"}

    def compaction_status(self) -> str:
        return "dummy status"

    def call(self, name: str, arguments: dict[str, object]) -> dict[str, object]:
        return {"tool": name, "args": arguments}


def test_tier2_compaction_drops_reasoning_summary(tmp_path: Path) -> None:
    provider = Provider.openai_gpt_62_sol(reasoning_summary="detailed")
    captured: list[tuple[Provider, dict[str, object]]] = []

    def _transport(prov: Provider, _sid: str, body: str, observed: dict[str, object]) -> dict[str, object]:
        captured.append((prov, json.loads(body)))
        observed["http_status"] = 200
        observed["done"] = True
        observed["finish"] = "stop"
        observed["usage"] = {"input_tokens": 120, "output_tokens": 60}
        return {
            "role": "assistant",
            "content": (
                "## 当前目标与子单\n- Goal\n\n"
                "## 已完成改动与产物\n- none\n\n"
                "## 已验证通过与失败项\n- ok\n\n"
                "## 已排除的死胡同与约束\n- none\n\n"
                "## 未决问题与下一步\n- next\n"
            ),
        }

    msgs = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "Solve task"},
        {"role": "assistant", "content": "Working"},
    ]
    with archive(tmp_path / "sess") as db:
        compact_tier2(
            msgs,
            provider,
            session_id="s1",
            db=db,
            snapshot_callback=lambda: "snap",
            transport=_transport,
        )

    assert len(captured) == 1
    used_prov, req_json = captured[0]
    assert provider.reasoning_summary == "detailed"
    assert used_prov.reasoning_effort == "low"
    assert used_prov.reasoning_summary is None
    assert req_json["reasoning"] == {"effort": "low"}


def test_host_loop_reasoning_summary_400_fallback_retry_and_resume(tmp_path: Path) -> None:
    sess_dir = tmp_path / "sess"
    provider = Provider.openai_gpt_62_sol(reasoning_summary="auto")
    calls: list[tuple[Provider, dict[str, object]]] = []

    def _transport(prov: Provider, _sid: str, body: str, observed: dict[str, object]) -> dict[str, object]:
        parsed = json.loads(body)
        calls.append((prov, parsed))
        if len(calls) == 1:
            observed["http_status"] = 400
            raise server_error(
                400,
                {
                    "error": {
                        "type": "invalid_request_error",
                        "message": (
                            "Your organization must be verified to generate reasoning summaries. "
                            "Please go to: https://platform.openai.com/settings/organization/general"
                        ),
                    }
                },
            )
        observed["http_status"] = 200
        observed["done"] = True
        observed["finish"] = "stop"
        observed["usage"] = {
            "input_tokens": 100,
            "output_tokens": 30,
            "output_tokens_details": {"reasoning_tokens": 12},
        }
        return {
            "role": "assistant",
            "content": f"OK call #{len(calls)}",
            "responses_output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": f"OK call #{len(calls)}"}],
                }
            ],
        }

    # Initial run: call 1 gets 400 unverified org -> auto-fallback & immediate retry on call 2 succeeds
    st1 = run_session(
        sess_dir,
        provider,
        _DummyWorkspace(),
        task="Initial task",
        transport=_transport,
        wait=lambda _s: None,
    )
    assert len(calls) == 2
    assert calls[0][0].reasoning_summary == "auto"
    assert calls[0][1]["reasoning"] == {"effort": "medium", "summary": "auto"}
    assert calls[1][0].reasoning_summary is None
    assert calls[1][1]["reasoning"] == {"effort": "medium"}

    assert st1["phase"] == "complete"
    assert st1["pause"] is None
    assert st1["answer"] == "OK call #2"
    assert st1["reasoning_summary_disabled"] is True
    warning_codes = [w["code"] for w in st1["warnings"]]
    assert "reasoning_summary_fallback" in warning_codes
    assert "provider_config_drift" not in warning_codes

    with archive(sess_dir) as db:
        ev_kinds = [str(r[0]) for r in db.execute("SELECT kind FROM events ORDER BY id ASC").fetchall()]
        assert "reasoning_summary_fallback" in ev_kinds
        assert "provider_change" not in ev_kinds
        att_rows = db.execute("SELECT logical_id, status FROM attempts ORDER BY id ASC").fetchall()
        assert len(att_rows) == 2
        assert att_rows[0]["status"] == "rejected"
        assert att_rows[1]["status"] == "ok"
        assert att_rows[0]["logical_id"] != att_rows[1]["logical_id"]

    # Resume with the SAME provider (still configured with reasoning_summary="auto"):
    # remembers reasoning_summary_disabled=True immediately, zero 400 retry, zero provider_change/drift!
    st2 = run_session(
        sess_dir,
        provider,
        _DummyWorkspace(),
        task="Follow-up task after resume",
        transport=_transport,
        wait=lambda _s: None,
    )
    assert len(calls) == 3
    assert calls[2][0].reasoning_summary is None
    assert calls[2][1]["reasoning"] == {"effort": "medium"}
    assert st2["phase"] == "complete"
    assert st2["pause"] is None
    assert st2["reasoning_summary_disabled"] is True
    resumed_codes = [w["code"] for w in st2["warnings"]]
    assert "provider_config_drift" not in resumed_codes
    assert resumed_codes.count("reasoning_summary_fallback") == 1

    with archive(sess_dir) as db:
        ev_kinds2 = [str(r[0]) for r in db.execute("SELECT kind FROM events ORDER BY id ASC").fetchall()]
        assert "provider_change" not in ev_kinds2
        assert ev_kinds2.count("reasoning_summary_fallback") == 1


def test_host_loop_non_summary_400_remains_rejected_untouched(tmp_path: Path) -> None:
    sess_dir = tmp_path / "sess-non-summary"
    provider = Provider.openai_gpt_62_sol(reasoning_summary="auto")
    calls = 0

    def _transport(_prov: Provider, _sid: str, _body: str, observed: dict[str, object]) -> dict[str, object]:
        nonlocal calls
        calls += 1
        observed["http_status"] = 400
        raise server_error(
            400,
            {
                "error": {
                    "type": "invalid_request_error",
                    "message": "Invalid value for 'reasoning.effort': 'ultra' is not supported.",
                }
            },
        )

    st = run_session(
        sess_dir,
        provider,
        _DummyWorkspace(),
        task="Bad effort test",
        transport=_transport,
        wait=lambda _s: None,
    )
    assert calls == 1
    assert st["pause"] == "rejected"
    assert st["reasoning_summary_disabled"] is False
    assert all(w["code"] != "reasoning_summary_fallback" for w in st["warnings"])
    with archive(sess_dir) as db:
        ev_kinds = [str(r[0]) for r in db.execute("SELECT kind FROM events ORDER BY id ASC").fetchall()]
        assert "reasoning_summary_fallback" not in ev_kinds


def test_host_loop_summary_400_does_not_loop_when_summary_already_none(tmp_path: Path) -> None:
    sess_dir = tmp_path / "sess-no-loop"
    provider = Provider.openai_gpt_62_sol(reasoning_summary=None)
    calls = 0

    def _transport(_prov: Provider, _sid: str, _body: str, observed: dict[str, object]) -> dict[str, object]:
        nonlocal calls
        calls += 1
        observed["http_status"] = 400
        raise server_error(
            400,
            {
                "error": {
                    "type": "invalid_request_error",
                    "message": "Unsupported value for 'reasoning.summary'",
                }
            },
        )

    st = run_session(
        sess_dir,
        provider,
        _DummyWorkspace(),
        task="No loop test",
        transport=_transport,
        wait=lambda _s: None,
    )
    assert calls == 1
    assert st["pause"] == "rejected"
    assert st["reasoning_summary_disabled"] is False
