"""Comprehensive TB4-R3-2.6 acceptance suite: four-group ledger, traceability, and side-channel evidence.

Covers all card acceptance criteria and `TB4-R3-1.1` frozen specifications:
1. Full 4-group ledgers (N=1 Git, N=1 PF, N=3 Git, N=3 PF) with pairing keys, member counts,
   model batches, commits, steps, trunk provenance, board messages, tool receipts, CPU/storage,
   and end-to-end traceability back to exact model inputs (`attempts.body_hash -> body_messages`).
2. Strict PF-only side-channel separation (`pf_evidence` is strictly `None` on Git arm; PF arm
   populates deterministic `pf_notice_deliveries` cryptographic anchors `(logical_id, call_id, notice_sha256)`
   verified against `session.sqlite3:receipts` and subsequent LLM request messages).
3. Missing usage / missing cost / OpenCode Go subscription (`DEF-1.1-02`) blank-when-missing invariants
   (`cost` / `billed_cost_usd` strictly `None`, NEVER fabricated `0.0` or folded `None + x -> x`).
4. Duplicate `--resume` / recovery / offline recomputation (`DEF-1.1-01`) zero double-counting
   across both Git and PF arms, active wall clock vs calendar span separation, and warn-only
   code version drift (never hard-blocking).
5. Failure / retry / compaction / confirmed-zero vs unknown attempt classification & whitelisted
   provider response header / `system_fingerprint` / `service_tier` capture with zero secret leakage.
6. Degraded / isolated member N=3 runs cleanly recorded across `RunState`, `board.sqlite3`, and `summary.json`.
7. Round-aware container prefix (`DEF-1.1-04`), CLI metadata flags, zero regex intent-attribution keys,
   and read-only `swe-milestone-watch` consumer compatibility audit.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from pf_core.contracts import STORE_DB_FILENAME
from pf_core.publication import publish
from pf_core.queries import FileQueries
from pf_core.store import Store
from pf_core.view import View
from pf_runner.cli import build_parser
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    PF_STATE_DIRNAME,
    RUN_STATE_FILENAME,
    SESSION_DB_FILENAME,
    VERIFIER_DIRNAME,
    WORKERS_DIRNAME,
    Arm,
    BoardProtocol,
    IntegrityWarning,
    PauseReason,
    RunKind,
    RunMode,
    RunState,
    RunStatus,
    SummaryMetrics,
    WorkerStateSnapshot,
    WorkerStatus,
    container_prefix_for_run_id,
    write_run_config,
)
from pf_runner.free_board import FreeCollabBoardService
from pf_runner.git_runtime import GIT_EVENTS_FILENAME, GIT_STATE_DIRNAME
from pf_runner.host_archive import (
    archive,
    encode,
    event,
    finish_attempt,
    save,
    start_attempt,
    summarize_session_usage,
)
from pf_runner.host_loop import run_session
from pf_runner.host_provider import (
    OBSERVED_RESPONSE_HEADER_ALLOWLIST,
    ModelUsage,
    Provider,
    ProviderError,
    _capture_whitelisted_response_headers,
    read_responses_stream,
    read_stream,
    send,
)
from pf_runner.ledger import (
    extract_shell_cli_invocations,
    resolve_attempt_model_inputs,
)
from pf_runner.metrics import collect_summary_metrics, write_summary_metrics
from pf_runner.pf_runtime import PFAnnotatedToolWorkspace

_WATCH_REPO = Path.home() / "codes" / "swe-milestone-watch"

_BANNED_HEURISTIC_KEYS = frozenset(
    {
        "conflict_resolution_turns",
        "repeated_builds_or_sims",
        "stale_triggered_reruns",
        "integration_stale_detections",
        "passive_causal_hits_within_3_turns",
        "passive_causal_hit_rate",
        "post_compaction_rereads",
        "post_compaction_repeats",
        "adopted",
        "notice_adopted",
        "effective_query",
        "causal_attribution",
        "agent_intent",
        "inferred_intent",
    }
)


def _walk_keys(obj: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            found.add(str(k))
            found.update(_walk_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            found.update(_walk_keys(item))
    return found


def _init_bare_git_trunk(run_dir: Path) -> str:
    bare = run_dir / GIT_STATE_DIRNAME / "bare.git"
    bare.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "--bare", "-b", "main", str(bare)], check=True, capture_output=True)
    seed_repo = run_dir / "_tmp_seed_git"
    seed_repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main", str(seed_repo)], check=True, capture_output=True)
    (seed_repo / "app.py").write_text("def solve():\n    return 42\n", encoding="utf-8")
    env = {
        "GIT_AUTHOR_NAME": "test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
        "PATH": "/usr/bin:/bin:/usr/local/bin",
    }
    subprocess.run(["git", "-C", str(seed_repo), "add", "app.py"], check=True, env=env, capture_output=True)
    subprocess.run(["git", "-C", str(seed_repo), "commit", "-m", "feat: initial"], check=True, env=env, capture_output=True)
    subprocess.run(["git", "-C", str(seed_repo), "remote", "add", "origin", str(bare)], check=True, env=env, capture_output=True)
    subprocess.run(["git", "-C", str(seed_repo), "push", "-u", "origin", "main"], check=True, env=env, capture_output=True)
    head_sha = subprocess.run(
        ["git", f"--git-dir={bare}", "rev-parse", "refs/heads/main"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    import shutil

    shutil.rmtree(seed_repo)
    return head_sha


def _write_verification(run_dir: Path, *, reward: float, passed: int, total: int, cap_reached: bool = False) -> None:
    ver_dir = run_dir / VERIFIER_DIRNAME
    ver_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "verification": {"reward": reward, "verified": True, "exit_code": 0 if reward >= 1.0 else 1},
        "outcome_metrics": {
            "reward": reward,
            "verified": True,
            "cap_reached": cap_reached,
            "ctrf_passed": passed,
            "ctrf_failed": total - passed,
            "ctrf_skipped": 0,
            "ctrf_total": total,
            "reward_details": {"score": reward},
        },
    }
    (ver_dir / "verification.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _record_basic_session(
    run_dir: Path,
    worker_id: str,
    *,
    usage_payloads: list[dict[str, Any]],
    model: str = "gpt-6.2-sol",
    provider: str = "openai",
    receipts: list[tuple[str, str, str, dict[str, Any], dict[str, Any]]] | None = None,
    system_fingerprint: str | None = None,
    service_tier: str | None = "default",
) -> list[int]:
    sess_dir = run_dir / WORKERS_DIRNAME / worker_id
    attempt_ids: list[int] = []
    with archive(sess_dir) as db, db:
        for idx, usage in enumerate(usage_payloads, start=1):
            lid = f"lid_{worker_id}_{idx}"
            body = encode(
                {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": f"Level 1 instructions for {worker_id}"},
                        {"role": "user", "content": f"Step prompt #{idx} for {worker_id}"},
                    ],
                }
            )
            att_id, _ = start_attempt(db, lid, body, {"provider": provider, "model": model}, now=1700000000.0 + idx)
            obs: dict[str, Any] = {
                "http_status": 200,
                "done": True,
                "finish": "stop",
                "model": model,
                "usage": usage,
            }
            if system_fingerprint:
                obs["system_fingerprint"] = system_fingerprint
            if service_tier:
                obs["service_tier"] = service_tier
            finish_attempt(db, att_id, 1.25, "ok", obs, response={"role": "assistant", "content": f"ok {idx}"})
            attempt_ids.append(att_id)
        for lid, cid, name, args, res in receipts or ():
            db.execute(
                "INSERT INTO receipts(logical_id, call_id, name, arguments, result) VALUES(?, ?, ?, ?, ?)",
                (lid, cid, name, encode(args), encode(res)),
            )
        save(
            db,
            {
                "id": worker_id,
                "phase": "complete",
                "turns": len(usage_payloads),
                "compaction_tier1_count": 0,
                "compaction_tier2_count": 0,
            },
        )
    return attempt_ids


# ---------------------------------------------------------------------------
# 1. Missing Usage / Cost & OpenCode Go Subscription (DEF-1.1-02)
# ---------------------------------------------------------------------------


def test_model_usage_blank_when_missing_and_opencode_go_subscription() -> None:
    # OpenCode Go subscription: usage.cost = 0 must NOT become cash cost 0.0!
    go_usage = ModelUsage.from_usage_dict(
        {
            "prompt_tokens": 2276,
            "completion_tokens": 180,
            "total_tokens": 2456,
            "prompt_tokens_details": {"cached_tokens": 1000},
            "completion_tokens_details": {"reasoning_tokens": 13},
            "cost": 0,
            "opencode": {
                "billing_source": "go",
                "list_cost": 0.0004494,
                "allowance": 0.00026964,
                "tokens": {"input": 1276, "output": 180, "reasoning": 13, "cache_read": 1000, "cache_write_5m": 0, "cache_write_1h": 0},
            },
        }
    )
    assert go_usage.cost is None
    assert go_usage.billing_source == "go"
    assert go_usage.opencode_list_cost == pytest.approx(0.0004494)
    assert go_usage.opencode_allowance == pytest.approx(0.00026964)
    assert go_usage.uncached_input_tokens == 1276
    assert go_usage.visible_output_tokens == 167

    # OpenAI Responses API with cache_write_tokens & TTL breakdown and missing cost
    oa_usage = ModelUsage.from_usage_dict(
        {
            "input_tokens": 3783,
            "input_tokens_details": {
                "cached_tokens": 2234,
                "cache_write_tokens": 1546,
                "cache_write_tokens_details": {"ttl_30m_tokens": 1546, "ttl_12h_tokens": 0},
            },
            "output_tokens": 200,
            "output_tokens_details": {"reasoning_tokens": 80},
            "total_tokens": 3983,
        }
    )
    assert oa_usage.cost is None
    assert oa_usage.cache_write_tokens == 1546
    assert oa_usage.cache_write_ttl_30m_tokens == 1546
    assert oa_usage.cache_write_ttl_12h_tokens == 0
    assert oa_usage.uncached_input_tokens == 1549
    assert oa_usage.regular_uncached_input_tokens == 3
    assert oa_usage.visible_output_tokens == 120

    # DEF-1.1-02: ModelUsage.__add__ MUST NEVER fold None + float -> float!
    billed_usage = ModelUsage.from_usage_dict({"prompt_tokens": 500, "completion_tokens": 50, "cost": 0.042})
    zero_billed = ModelUsage.from_usage_dict({"prompt_tokens": 100, "completion_tokens": 10, "cost": 0.0})
    assert (billed_usage + oa_usage).cost is None
    assert (oa_usage + billed_usage).cost is None
    assert (oa_usage + zero_billed).cost is None
    assert (zero_billed + oa_usage).cost is None
    assert (billed_usage + zero_billed).cost == pytest.approx(0.042)


def test_missing_usage_and_cost_ledger_invariants(tmp_path: Path) -> None:
    # Case A: OpenCode Go subscription + partial missing cost + missing-ok usage
    run_go = tmp_path / "TB4-R3-2.6-missing-go-n1-Git-001"
    run_go.mkdir()
    _write_verification(run_go, reward=1.0, passed=4, total=4)
    state_go = RunState(
        run_id="TB4-R3-2.6-missing-go-n1-Git-001",
        task_slug="demo-task",
        arm=Arm.GIT,
        mode=RunMode.SINGLE,
        status=RunStatus.COMPLETED,
        workers_count=1,
        model="deepseek-v4.1-flash",
        provider="opencode",
        git_commit_short="8242364",
        started_at="2026-12-16T00:00:00Z",
        ended_at="2026-12-16T00:05:00Z",
        workers=(WorkerStateSnapshot(worker_id="w1", session_id="w1", status=WorkerStatus.DONE, turns=2),),
    )
    (run_go / RUN_STATE_FILENAME).write_text(state_go.to_json(), encoding="utf-8")
    with archive(run_go / WORKERS_DIRNAME / "w1") as db, db:
        b1 = encode({"model": "deepseek-v4.1-flash", "messages": [{"role": "user", "content": "hi"}]})
        a1, _ = start_attempt(db, "l1", b1, {"provider": "opencode", "model": "deepseek-v4.1-flash"}, now=100.0)
        finish_attempt(
            db,
            a1,
            2.0,
            "ok",
            {
                "http_status": 200,
                "model": "deepseek-v4.1-flash",
                "usage": {
                    "prompt_tokens": 1000,
                    "completion_tokens": 200,
                    "cost": 0,
                    "opencode": {"billing_source": "go", "list_cost": 0.012, "allowance": 0.007},
                },
            },
        )
        # Rare ok attempt missing upstream usage (must NOT fabricate 0 and claim usage_complete!)
        a2, _ = start_attempt(db, "l2", b1, {"provider": "opencode", "model": "deepseek-v4.1-flash"}, now=105.0)
        finish_attempt(db, a2, 1.5, "ok", {"http_status": 200, "model": "deepseek-v4.1-flash", "usage": None})

    s_go = collect_summary_metrics(run_go)
    ct = s_go.cost_timing
    assert ct.turn_attempts_ok == 2
    assert ct.missing_ok_usage_attempts == 1
    assert ct.unknown_usage_attempts == 1
    assert ct.usage_complete is False
    assert ct.total_tokens_exact == 1200
    assert ct.total_tokens_with_estimated == 1200
    assert ct.total_tokens_complete is None
    assert ct.cost_complete is False
    assert ct.billed_cost_usd is None
    assert ct.subscription_billed_usd is None
    assert ct.opencode_list_cost_usd == pytest.approx(0.012)
    assert ct.opencode_allowance_usd == pytest.approx(0.007)
    assert ct.pricing_source == "opencode_go_subscription"

    # Case B: Direct billed API where 1 of 2 attempts has cost and 1 is missing cost -> billed_cost_usd MUST stay None
    run_partial_cost = tmp_path / "TB4-R3-2.6-partial-cost-n1-Git-001"
    run_partial_cost.mkdir()
    state_pc = RunState(
        run_id="TB4-R3-2.6-partial-cost-n1-Git-001",
        task_slug="demo-task",
        arm=Arm.GIT,
        mode=RunMode.SINGLE,
        status=RunStatus.COMPLETED,
        workers_count=1,
        model="gpt-6.2-sol",
        provider="openai",
        git_commit_short="8242364",
        started_at="2026-12-16T00:00:00Z",
        ended_at="2026-12-16T00:02:00Z",
        workers=(WorkerStateSnapshot(worker_id="w1", session_id="w1", status=WorkerStatus.DONE, turns=2),),
    )
    (run_partial_cost / RUN_STATE_FILENAME).write_text(state_pc.to_json(), encoding="utf-8")
    _record_basic_session(
        run_partial_cost,
        "w1",
        usage_payloads=[
            {"input_tokens": 1000, "output_tokens": 100, "cost": 0.05},
            {"input_tokens": 2000, "output_tokens": 200},  # missing cost!
        ],
    )
    s_pc = collect_summary_metrics(run_partial_cost)
    assert s_pc.cost_timing.usage_complete is True
    assert s_pc.cost_timing.total_tokens_complete == 3300
    assert s_pc.cost_timing.cost_complete is False
    assert s_pc.cost_timing.billed_cost_usd is None
    assert s_pc.cost_timing.estimated_cost_usd is None

    # Case C: Direct billed API where ALL attempts report cost -> cost_complete=True and exact billed_cost_usd
    run_full_cost = tmp_path / "TB4-R3-2.6-full-cost-n1-Git-001"
    run_full_cost.mkdir()
    state_fc = RunState(
        run_id="TB4-R3-2.6-full-cost-n1-Git-001",
        task_slug="demo-task",
        arm=Arm.GIT,
        mode=RunMode.SINGLE,
        status=RunStatus.COMPLETED,
        workers_count=1,
        model="gpt-6.2-sol",
        provider="openai",
        git_commit_short="8242364",
        started_at="2026-12-16T00:00:00Z",
        ended_at="2026-12-16T00:02:00Z",
        workers=(WorkerStateSnapshot(worker_id="w1", session_id="w1", status=WorkerStatus.DONE, turns=2),),
    )
    (run_full_cost / RUN_STATE_FILENAME).write_text(state_fc.to_json(), encoding="utf-8")
    _record_basic_session(
        run_full_cost,
        "w1",
        usage_payloads=[
            {"input_tokens": 1000, "output_tokens": 100, "cost": 0.05},
            {"input_tokens": 2000, "output_tokens": 200, "cost": 0.09},
        ],
    )
    s_fc = collect_summary_metrics(run_full_cost)
    assert s_fc.cost_timing.usage_complete is True
    assert s_fc.cost_timing.cost_complete is True
    assert s_fc.cost_timing.billed_cost_usd == pytest.approx(0.14)

    # Case D: Missing worker session DB in N=3 run -> usage_complete MUST be False!
    run_missing_w = tmp_path / "TB4-R3-2.6-missing-w3-n3-Git-001"
    run_missing_w.mkdir()
    state_mw = RunState(
        run_id="TB4-R3-2.6-missing-w3-n3-Git-001",
        task_slug="demo-task",
        arm=Arm.GIT,
        mode=RunMode.FREE_COLLAB,
        status=RunStatus.COMPLETED,
        workers_count=3,
        model="gpt-6.2-sol",
        provider="openai",
        git_commit_short="8242364",
        started_at="2026-12-16T00:00:00Z",
        ended_at="2026-12-16T00:02:00Z",
        workers=(
            WorkerStateSnapshot(worker_id="w1", session_id="w1", status=WorkerStatus.DONE, turns=1),
            WorkerStateSnapshot(worker_id="w2", session_id="w2", status=WorkerStatus.DONE, turns=1),
            WorkerStateSnapshot(worker_id="w3", session_id="w3", status=WorkerStatus.DONE, turns=0),
        ),
    )
    (run_missing_w / RUN_STATE_FILENAME).write_text(state_mw.to_json(), encoding="utf-8")
    _record_basic_session(run_missing_w, "w1", usage_payloads=[{"input_tokens": 500, "output_tokens": 50, "cost": 0.01}])
    _record_basic_session(run_missing_w, "w2", usage_payloads=[{"input_tokens": 600, "output_tokens": 60, "cost": 0.02}])
    # w3 session DB intentionally absent!
    s_mw = collect_summary_metrics(run_missing_w)
    assert s_mw.traceability["all_expected_sessions_present"] is False
    assert s_mw.cost_timing.usage_complete is False
    assert s_mw.cost_timing.total_tokens_complete is None
    assert s_mw.cost_timing.cost_complete is False
    assert s_mw.cost_timing.billed_cost_usd is None


# ---------------------------------------------------------------------------
# 2. Duplicate Resume / Recovery & DEF-1.1-01 (Zero Double-Counting, Both Arms)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_duplicate_resume_zero_double_counting_and_active_wall_clock(tmp_path: Path, arm: Arm) -> None:
    run_id = f"TB4-R3-2.6-resume-n1-{('Git' if arm == Arm.GIT else 'PF')}-001"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    sess_dir = run_dir / WORKERS_DIRNAME / "w1"
    provider = Provider.opencode_deepseek_v41_flash(compact_threshold_tokens=100_000, max_retries=0)

    class _SimpleWS:
        identity = {"kind": "mock_ws", "arm": str(arm)}

        def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
            if name == "bash":
                return {"exit_code": 0, "output": "ok\n", "bytes": 3, "duration_ms": 25}
            return {"ok": True, "path": args.get("path", "")}

    # Segment 1: Turn 1 succeeds with tool call, then crashes leaving an orphaned in_flight attempt
    calls = {"n": 0}

    def transport_seg1(_p: Provider, _sid: str, _body: str, observed: dict[str, Any]) -> dict[str, Any]:
        calls["n"] += 1
        observed["model"] = "deepseek-v4.1-flash"
        if calls["n"] == 1:
            observed["http_status"] = 200
            observed["done"] = True
            observed["finish"] = "tool_calls"
            observed["usage"] = {"prompt_tokens": 1000, "completion_tokens": 100, "cost": 0.01}
            return {
                "role": "assistant",
                "content": "running tool",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"command":"git status"}'}}
                ],
            }
        observed["http_status"] = 503
        raise ProviderError("transient", "simulated disconnect", http_status=503, retryable=False)

    st1 = run_session(sess_dir, provider, _SimpleWS(), task="Do task", transport=transport_seg1, wait=lambda _: None)
    assert st1["pause"] == "transient"

    # Inject an orphaned in_flight row (simulating SIGKILL mid-request) to test crash recovery deduplication
    with archive(sess_dir) as db, db:
        start_attempt(
            db,
            st1["logical_id"],
            encode({"model": "deepseek-v4.1-flash", "messages": [{"role": "user", "content": "orphan"}]}),
            provider.identity,
            now=200.0,
        )

    # Resume #1: recovers orphaned in_flight -> interrupted and completes turn 2
    def transport_seg2(_p: Provider, _sid: str, _body: str, observed: dict[str, Any]) -> dict[str, Any]:
        observed["http_status"] = 200
        observed["model"] = "deepseek-v4.1-flash"
        observed["done"] = True
        observed["finish"] = "stop"
        observed["usage"] = {"prompt_tokens": 1500, "completion_tokens": 150, "cost": 0.02}
        return {"role": "assistant", "content": "finished"}

    st2 = run_session(sess_dir, provider, _SimpleWS(), task=None, transport=transport_seg2, wait=lambda _: None)
    assert st2["phase"] == "complete"

    # Duplicate resume #2 on already completed session: must NOT fire extra requests or double-count!
    def transport_should_not_fire(_p: Provider, _sid: str, _body: str, _obs: dict[str, Any]) -> dict[str, Any]:
        raise AssertionError("Duplicate resume on completed session must not send new LLM calls")

    st3 = run_session(sess_dir, provider, _SimpleWS(), task=None, transport=transport_should_not_fire, wait=lambda _: None)
    assert st3["phase"] == "complete"

    # Persist run_state (6-hour calendar span) & run_config (120s accumulated active wall time, 2 resumes, 1 hold, commit drift)
    state = RunState(
        run_id=run_id,
        task_slug="demo-task",
        arm=arm,
        mode=RunMode.SINGLE,
        status=RunStatus.COMPLETED,
        workers_count=1,
        model="deepseek-v4.1-flash",
        provider="opencode",
        git_commit_short="8242364",
        started_at="2026-12-16T00:00:00Z",
        ended_at="2026-12-16T06:02:00Z",  # 6h 2m = 21,720,000 ms calendar span
        workers=(WorkerStateSnapshot(worker_id="w1", session_id="w1", status=WorkerStatus.DONE, turns=2),),
        warnings=(
            IntegrityWarning(
                code="git_commit_drift",
                message="Resumed on newer commit",
                expected="2e065d7",
                actual="8242364",
            ),
        ),
    )
    (run_dir / RUN_STATE_FILENAME).write_text(state.to_json(), encoding="utf-8")
    write_run_config(
        run_dir,
        {
            "run_id": run_id,
            "mode": str(RunMode.SINGLE),
            "arm": str(arm),
            "accumulated_wall_ms": 120_000,
            "segment_commits": ["2e065d7", "8242364"],
            "resumed": True,
            "resume_count": 2,
            "hold_count": 1,
            "git_commit_short": "8242364",
            "git_dirty": False,
        },
    )

    # Recompute summary TWICE offline (without wall_clock_ms) -> identical, zero double-counting!
    s1 = collect_summary_metrics(run_dir)
    s2 = collect_summary_metrics(run_dir)
    assert s1.to_dict() == s2.to_dict()

    # DEF-1.1-01 verification: active_wall_clock_ms & wall_clock_ms read accumulated_wall_ms, NOT 6h calendar span!
    assert s1.cost_timing.active_wall_clock_ms == 120_000
    assert s1.cost_timing.wall_clock_ms == 120_000
    assert s1.cost_timing.calendar_span_ms == 21_720_000

    # Zero double-counting across recovery & duplicate resume
    assert s1.cost_timing.turn_attempts_ok == 2
    assert s1.cost_timing.retained_input_tokens == 2500
    assert s1.cost_timing.retained_output_tokens == 250
    assert s1.cost_timing.total_tokens_exact == 2750
    assert s1.cost_timing.failed_attempts == 2  # 503 transient + orphaned in_flight -> interrupted
    assert s1.cost_timing.unknown_usage_attempts == 2
    assert s1.cost_timing.usage_complete is False
    assert s1.cost_timing.total_tokens_complete is None
    assert s1.cost_timing.tool_calls_total == 1
    assert s1.resumed is True
    assert s1.resume_count == 2
    assert s1.hold_count == 1
    assert s1.segment_commits == ("2e065d7", "8242364")
    assert s1.version_drift is True


# ---------------------------------------------------------------------------
# 3. Failure, Retry, Compaction, Confirmed-Zero, and Visible Provider Telemetry
# ---------------------------------------------------------------------------


def test_failure_retry_compaction_and_confirmed_zero_buckets(tmp_path: Path) -> None:
    run_dir = tmp_path / "TB4-R3-2.6-retry-n1-Git-001"
    run_dir.mkdir()
    state = RunState(
        run_id="TB4-R3-2.6-retry-n1-Git-001",
        task_slug="demo-task",
        arm=Arm.GIT,
        mode=RunMode.SINGLE,
        status=RunStatus.COMPLETED,
        workers_count=1,
        model="gpt-6.2-sol",
        provider="openai",
        git_commit_short="8242364",
        started_at="2026-12-16T00:00:00Z",
        ended_at="2026-12-16T00:10:00Z",
        workers=(WorkerStateSnapshot(worker_id="w1", session_id="w1", status=WorkerStatus.DONE, turns=1),),
    )
    (run_dir / RUN_STATE_FILENAME).write_text(state.to_json(), encoding="utf-8")

    with archive(run_dir / WORKERS_DIRNAME / "w1") as db, db:
        body = encode({"model": "gpt-6.2-sol", "input": [{"role": "user", "content": "hello world " * 40}]})
        # A: Retained ok turn
        a1, _ = start_attempt(db, "l1", body, {"provider": "openai", "model": "gpt-6.2-sol"}, now=10.0, purpose="turn")
        finish_attempt(
            db,
            a1,
            2.0,
            "ok",
            {
                "http_status": 200,
                "model": "gpt-6.2-sol-2026-12-01",
                "service_tier": "default",
                "usage": {
                    "input_tokens": 5000,
                    "input_tokens_details": {"cached_tokens": 3000, "cache_write_tokens": 1000},
                    "output_tokens": 400,
                    "output_tokens_details": {"reasoning_tokens": 150},
                },
            },
        )
        # B: Tier-2 compaction ok
        a2, _ = start_attempt(db, "l2", body, {"provider": "openai", "model": "gpt-6.2-sol"}, now=15.0, purpose="compaction")
        finish_attempt(
            db,
            a2,
            1.5,
            "ok",
            {
                "http_status": 200,
                "model": "gpt-6.2-sol-2026-12-01",
                "usage": {
                    "input_tokens": 2000,
                    "input_tokens_details": {"cached_tokens": 500},
                    "output_tokens": 300,
                    "output_tokens_details": {"reasoning_tokens": 50},
                },
            },
        )
        # C1: Failed retry with exact upstream usage
        a3, _ = start_attempt(db, "l3", body, {"provider": "openai", "model": "gpt-6.2-sol"}, now=20.0, purpose="turn")
        finish_attempt(
            db,
            a3,
            1.0,
            "incomplete",
            {
                "http_status": 200,
                "model": "gpt-6.2-sol-2026-12-01",
                "usage": {
                    "input_tokens": 1000,
                    "input_tokens_details": {"cached_tokens": 400},
                    "output_tokens": 120,
                    "output_tokens_details": {"reasoning_tokens": 20},
                },
            },
        )
        # C2: Failed HTTP-200 missing usage -> estimated
        a4, _ = start_attempt(db, "l4", body, {"provider": "openai", "model": "gpt-6.2-sol"}, now=25.0, purpose="turn")
        finish_attempt(
            db,
            a4,
            3.0,
            "transient",
            {"http_status": 200, "stream_stats": {"partial_content_chars": 400, "partial_reasoning_chars": 0}},
        )
        # C3-unknown: HTTP 429 with NO usage
        a5, _ = start_attempt(db, "l5", body, {"provider": "openai", "model": "gpt-6.2-sol"}, now=30.0, purpose="turn")
        finish_attempt(db, a5, 0.5, "transient", {"http_status": 429})
        event(db, "retry_wait", {"physical_attempt": a5, "retry": 1, "seconds": 4.0})
        event(db, "retry_wait_done", {"physical_attempt": a5, "retry": 1, "planned_seconds": 4.0, "actual_wait_ms": 4125})
        # C3-confirmed-zero: aborted BEFORE HTTP dispatch
        a6, _ = start_attempt(db, "l6", body, {"provider": "openai", "model": "gpt-6.2-sol"}, now=36.0, purpose="turn")
        finish_attempt(
            db,
            a6,
            0.01,
            "interrupted",
            {"confirmed_zero_usage": True, "zero_usage_reason": "cancelled_before_http_dispatch"},
        )
        event(db, "compaction_tier1", {"mode": "single_tool_truncation", "chars_saved": 1000})

    summary = collect_summary_metrics(run_dir)
    ct = summary.cost_timing
    # Exact mutually exclusive identity checks
    assert ct.turn_attempts_ok == 1
    assert ct.compaction_attempts_ok == 1
    assert ct.failed_attempts == 4
    assert ct.failed_exact_attempts == 1
    assert ct.usage_estimated_attempts == 1
    assert ct.failed_no_usage_attempts == 2
    assert ct.unknown_usage_attempts == 1  # ONLY the 429 (not confirmed_zero!)
    assert ct.confirmed_zero_attempts == 1
    assert ct.missing_ok_usage_attempts == 0
    assert ct.retained_input_tokens == 5000
    assert ct.retained_cached_tokens == 3000
    assert ct.retained_cache_write_tokens == 1000
    assert ct.retained_uncached_input_tokens == 2000
    assert ct.retained_regular_uncached_input_tokens == 1000
    assert ct.retained_output_tokens == 400
    assert ct.retained_reasoning_tokens == 150
    assert ct.retained_visible_output_tokens == 250
    assert ct.compaction_input_tokens == 2000
    assert ct.compaction_output_tokens == 300
    assert ct.compaction_cached_tokens == 500
    assert ct.compaction_reasoning_tokens == 50
    assert ct.compaction_tokens == 2300
    assert ct.failed_exact_input_tokens == 1000
    assert ct.failed_exact_output_tokens == 120
    assert ct.failed_exact_cached_tokens == 400
    assert ct.failed_exact_reasoning_tokens == 20
    assert ct.failed_estimated_input_tokens > 0
    assert ct.failed_estimated_output_tokens == 100
    expected_exact = (5000 + 400) + 2300 + (1000 + 120)
    assert ct.total_tokens_exact == expected_exact
    assert ct.total_tokens_with_estimated == expected_exact + ct.failed_estimated_input_tokens + ct.failed_estimated_output_tokens
    assert ct.total_tokens_complete is None
    assert ct.usage_complete is False
    assert ct.cost_complete is False
    assert ct.billed_cost_usd is None
    assert ct.turn_llm_ms == 2000
    assert ct.compaction_llm_ms == 1500
    assert ct.logical_llm_ms == 3500
    assert ct.failed_request_ms == 4500  # 1000 + 3000 + 500
    assert ct.cancelled_request_ms == 10
    assert ct.retry_wait_ms == 4125  # prefers actual_wait_ms from retry_wait_done!
    assert ct.rate_limit_429_count == 1
    assert ct.retry_counts_by_code == {"200": 2, "429": 1, "no_http_status:interrupted": 1}
    assert summary.observed_models == ("gpt-6.2-sol-2026-12-01",)
    assert summary.observed_service_tiers == ("default",)
    assert summary.negative_exp_compaction.compaction_tier1_count == 1
    assert summary.negative_exp_compaction.compaction_tier2_count == 1

    # Also verify unrecorded backoff stays None (never fabricated 0) when failures occurred without retry_wait events!
    sess_unrec = tmp_path / "unrec_wait"
    with archive(sess_unrec) as db2:
        with db2:
            a_fail, _ = start_attempt(db2, "l_fail", body, {"provider": "openai", "model": "gpt-6.2-sol"}, now=10.0)
            finish_attempt(db2, a_fail, 1.0, "transient", {"http_status": 429})
        u_unrec = summarize_session_usage(db2)
        assert u_unrec.retry_wait_ms is None


def test_visible_provider_metadata_and_header_allowlist_zero_secret_leakage(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Chat Completions captures system_fingerprint
    chat_obs: dict[str, Any] = {}
    chat_lines = [
        b'data: {"id":"chatcmpl-9","model":"deepseek-v4.1-flash","system_fingerprint":"fp_ds41_abc","choices":[{"index":0,"delta":{"role":"assistant","content":"hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":2}}\n',
        b"\n",
        b"data: [DONE]\n\n",
    ]
    read_stream(chat_lines, chat_obs)
    assert chat_obs["system_fingerprint"] == "fp_ds41_abc"
    assert chat_obs["model"] == "deepseek-v4.1-flash"

    # 2. Responses API captures service_tier
    resp_obs: dict[str, Any] = {}
    resp_lines = [
        b"event: response.completed\n",
        b'data: {"type":"response.completed","response":{"id":"resp_9","model":"gpt-6.2-sol","service_tier":"priority","status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"done"}]}],"usage":{"input_tokens":20,"output_tokens":5}}}\n',
        b"\n",
    ]
    read_responses_stream(resp_lines, resp_obs)
    assert resp_obs["service_tier"] == "priority"
    assert resp_obs["model"] == "gpt-6.2-sol"

    # 3. Whitelisted HTTP headers ONLY — secrets strictly stripped!
    hdr_obs: dict[str, Any] = {}
    _capture_whitelisted_response_headers(
        {
            "X-Request-Id": "req_12345",
            "OpenAI-Version": "2025-04-01",
            "OpenAI-Processing-Ms": "312",
            "Authorization": "Bearer sk-SECRET-DO-NOT-STORE",
            "Set-Cookie": "session=supersecret",
            "X-Api-Key": "secret-key",
        },
        hdr_obs,
    )
    assert set(hdr_obs["response_headers"].keys()) == set(OBSERVED_RESPONSE_HEADER_ALLOWLIST)
    serialized = json.dumps(hdr_obs)
    assert "SECRET" not in serialized
    assert "supersecret" not in serialized

    # 4. Pre-dispatch missing API key tags confirmed_zero_usage objectively
    monkeypatch.delenv("TB4_TEST_MISSING_KEY", raising=False)
    prov = Provider(provider="openai", endpoint="https://api.openai.com/v1/responses", model="gpt-6.2-sol", api_key_env="TB4_TEST_MISSING_KEY", protocol="responses")
    pre_obs: dict[str, Any] = {}
    with pytest.raises(ProviderError):
        send(prov, "s1", "{}", pre_obs)
    assert pre_obs["confirmed_zero_usage"] is True
    assert pre_obs["zero_usage_reason"] == "missing_api_key_before_http_dispatch"


# ---------------------------------------------------------------------------
# 4. Four-Group End-to-End Traceability & PF Side-Channel Separation
# ---------------------------------------------------------------------------


def test_four_group_ledgers_traceability_and_pf_side_channel_separation(tmp_path: Path) -> None:
    unit_id = "UNIT-A-demo-gpt62h-r1"
    batch_id = "openai-gpt62sol-high-20261216"
    seed = "TB4-R3-ORDER-20261216"

    # --- Group 1: N=1 Git ---
    g1_dir = tmp_path / "TB4-R3-2.6-demo-n1-Git-001"
    g1_dir.mkdir()
    g1_sha = _init_bare_git_trunk(g1_dir)
    (g1_dir / "final-workspace").mkdir()
    (g1_dir / "final-workspace" / "app.py").write_text("def solve():\n    return 42\n", encoding="utf-8")
    _write_verification(g1_dir, reward=1.0, passed=6, total=6)
    _record_basic_session(
        g1_dir,
        "w1",
        usage_payloads=[{"input_tokens": 4000, "input_tokens_details": {"cached_tokens": 1000}, "output_tokens": 300, "cost": 0.04}],
        receipts=[
            ("lid_w1_1", "call_g1", "bash", {"command": "git status && git diff"}, {"exit_code": 0, "output": "clean\n", "bytes": 6, "duration_ms": 40}),
        ],
    )
    st_g1 = RunState(
        run_id="TB4-R3-2.6-demo-n1-Git-001",
        task_slug="demo",
        arm=Arm.GIT,
        mode=RunMode.SINGLE,
        status=RunStatus.COMPLETED,
        workers_count=1,
        model="gpt-6.2-sol",
        provider="openai",
        git_commit_short="8242364",
        started_at="2026-12-16T01:00:00Z",
        ended_at="2026-12-16T01:05:00Z",
        workers=(WorkerStateSnapshot(worker_id="w1", session_id="w1", status=WorkerStatus.DONE, turns=1),),
        comparison_unit_id=unit_id,
        model_batch_id=batch_id,
        order_seed=seed,
        order_slot=1,
        run_kind=str(RunKind.PRIMARY),
        repeat_idx=1,
    )
    (g1_dir / RUN_STATE_FILENAME).write_text(st_g1.to_json(), encoding="utf-8")
    write_run_config(
        g1_dir,
        {
            "run_id": st_g1.run_id,
            "mode": "single",
            "arm": "git",
            "accumulated_wall_ms": 200_000,
            "container_cpu_ms_by_worker": {"w1": 15_000},
            "host_runner_cpu_ms": 2_000,
            "host_load_start": {"loadavg_1m": 1.0, "mem_available_mb": 16000.0, "active_containers": 1},
            "host_load_end": {"loadavg_1m": 1.1, "mem_available_mb": 15900.0, "active_containers": 0},
        },
    )
    s_g1, _ = write_summary_metrics(g1_dir)
    assert s_g1.pf_evidence is None
    assert s_g1.cost_timing.pf_trace_overhead_ms is None
    assert s_g1.board_protocol is None
    assert s_g1.trunk_provenance["delivery_mode"] == "direct_workspace"
    assert s_g1.trunk_provenance["finalized"] is True
    assert s_g1.trunk_provenance["final_trunk_ref"] == g1_sha
    assert str(s_g1.trunk_provenance["export_manifest_digest"] or "").startswith("sha256:")
    assert s_g1.trunk_provenance["export_dir"] == "final-workspace"
    assert s_g1.cost_timing.cli_calls_by_family == {"git": 2}
    assert s_g1.cost_timing.total_cpu_ms == 17_000
    assert s_g1.traceability["all_attempts_have_body"] is True
    inp_g1 = resolve_attempt_model_inputs(g1_dir / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME, 1)
    assert inp_g1["message_count"] == 2
    assert "Level 1 instructions for w1" in inp_g1["messages"][0]["content"]

    # --- Group 2: N=1 PF (with Store + activities.trace_overhead_ms) ---
    g2_dir = tmp_path / "TB4-R3-2.6-demo-n1-PF-001"
    g2_dir.mkdir()
    seed_dir = tmp_path / "seed_g2"
    seed_dir.mkdir()
    (seed_dir / "app.py").write_text("def solve():\n    return 1\n", encoding="utf-8")
    store_g2 = Store.initialize(g2_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME, seed_dir)
    store_g2.dispatch("w1", worker_id="w1")
    with store_g2.transaction():
        store_g2.db.execute(
            "INSERT INTO activities(act_id, session_id, cmd, cwd, exit_code, duration_ms, trace_overhead_ms, started_ns, ended_ns) "
            "VALUES('act_1', 'w1', 'pytest -q', '.', 0, 120, 18, 1000, 2000)"
        )
    store_g2.close()
    (g2_dir / "final-workspace").mkdir()
    (g2_dir / "final-workspace" / "app.py").write_text("def solve():\n    return 42\n", encoding="utf-8")
    _write_verification(g2_dir, reward=1.0, passed=6, total=6)
    _record_basic_session(
        g2_dir,
        "w1",
        usage_payloads=[{"input_tokens": 3800, "input_tokens_details": {"cached_tokens": 1100}, "output_tokens": 280, "cost": 0.038}],
        receipts=[
            ("lid_w1_1", "call_p1", "bash", {"command": "pf status"}, {"exit_code": 0, "output": "clean\n", "bytes": 6, "duration_ms": 30}),
        ],
    )
    st_g2 = RunState(
        run_id="TB4-R3-2.6-demo-n1-PF-001",
        task_slug="demo",
        arm=Arm.PF,
        mode=RunMode.SINGLE,
        status=RunStatus.COMPLETED,
        workers_count=1,
        model="gpt-6.2-sol",
        provider="openai",
        git_commit_short="8242364",
        started_at="2026-12-16T01:10:00Z",
        ended_at="2026-12-16T01:15:00Z",
        workers=(WorkerStateSnapshot(worker_id="w1", session_id="w1", status=WorkerStatus.DONE, turns=1),),
        comparison_unit_id=unit_id,
        model_batch_id=batch_id,
        order_seed=seed,
        order_slot=2,
        step_index=2,
        step_name="step-2",
    )
    (g2_dir / RUN_STATE_FILENAME).write_text(st_g2.to_json(), encoding="utf-8")
    write_run_config(g2_dir, {"run_id": st_g2.run_id, "mode": "single", "arm": "pf", "accumulated_wall_ms": 190_000})
    s_g2, _ = write_summary_metrics(g2_dir)
    assert s_g2.pf_evidence is not None
    assert s_g2.pf_evidence["pf_trace_overhead_ms"] == 18
    assert s_g2.cost_timing.pf_trace_overhead_ms == 18
    assert s_g2.trunk_provenance["final_trunk_ref"] == "pub:1"
    assert s_g2.trunk_provenance["latest_publication_id"] == 1
    assert s_g2.trunk_provenance["export_manifest_digest"] == s_g1.trunk_provenance["export_manifest_digest"]
    assert s_g2.step_index == 2
    assert s_g2.step_name == "step-2"
    assert s_g2.cost_timing.cli_calls_by_family == {"pf": 1}

    # --- Group 3: N=3 Git (free-collab board.sqlite3 + locked trunk) ---
    g3_dir = tmp_path / "TB4-R3-2.6-demo-n3-Git-001"
    g3_dir.mkdir()
    g3_sha = _init_bare_git_trunk(g3_dir)
    (g3_dir / VERIFIER_DIRNAME / "trunk-export").mkdir(parents=True)
    _write_verification(g3_dir, reward=1.0, passed=6, total=6)
    (g3_dir / GIT_STATE_DIRNAME / GIT_EVENTS_FILENAME).write_text(
        json.dumps({"subcommand": "push", "exit_code": 0, "effective_publish": True}) + "\n",
        encoding="utf-8",
    )
    board_g3 = FreeCollabBoardService(
        g3_dir / BOARD_DB_FILENAME,
        run_id="TB4-R3-2.6-demo-n3-Git-001",
        worker_ids=["w1", "w2", "w3"],
        get_trunk_version_fn=lambda: g3_sha,
    )
    board_g3.post_note("Implemented solver core", worker_id="w1")
    board_g3.declare_ready("w1", summary="core ready")
    board_g3.declare_ready("w2", summary="tests ready")
    board_g3.declare_ready("w3", summary="docs ready")
    board_g3.finalize("w3", expected_epoch=1, summary="verified trunk")
    board_g3.record_export_state(1, export_state="exported", export_manifest_digest="sha256:git_export_digest")
    board_g3.close()
    for wid in ("w1", "w2", "w3"):
        _record_basic_session(
            g3_dir,
            wid,
            usage_payloads=[{"input_tokens": 2000, "output_tokens": 200, "cost": 0.02}],
            receipts=[
                (f"lid_{wid}_1", f"call_{wid}", "bash", {"command": "board status && git push"}, {"exit_code": 0, "output": "ok\n", "bytes": 3, "duration_ms": 35}),
            ],
        )
    st_g3 = RunState(
        run_id="TB4-R3-2.6-demo-n3-Git-001",
        task_slug="demo",
        arm=Arm.GIT,
        mode=RunMode.FREE_COLLAB,
        status=RunStatus.COMPLETED,
        workers_count=3,
        model="gpt-6.2-sol",
        provider="openai",
        git_commit_short="8242364",
        started_at="2026-12-16T01:20:00Z",
        ended_at="2026-12-16T01:24:00Z",
        board_protocol=str(BoardProtocol.FREE_COLLAB),
        workers=tuple(WorkerStateSnapshot(worker_id=w, session_id=w, status=WorkerStatus.DONE, turns=1) for w in ("w1", "w2", "w3")),
        comparison_unit_id=unit_id,
        model_batch_id=batch_id,
        order_seed=seed,
        order_slot=3,
    )
    (g3_dir / RUN_STATE_FILENAME).write_text(st_g3.to_json(), encoding="utf-8")
    write_run_config(g3_dir, {"run_id": st_g3.run_id, "mode": "free-collab", "arm": "git", "accumulated_wall_ms": 150_000})
    s_g3, _ = write_summary_metrics(g3_dir)
    assert s_g3.pf_evidence is None
    assert s_g3.board_protocol == "free-collab"
    assert s_g3.trunk_provenance["delivery_mode"] == "shared_trunk"
    assert s_g3.trunk_provenance["finalized"] is True
    assert s_g3.trunk_provenance["verifier_id"] == "w3"
    assert s_g3.trunk_provenance["acceptance_epoch"] == 1
    assert s_g3.trunk_provenance["bound_trunk_version"] == g3_sha
    assert s_g3.trunk_provenance["export_manifest_digest"] == "sha256:git_export_digest"
    assert s_g3.traceability["board_anchors"]["notes_count"] == 1
    assert len(s_g3.per_worker) == 3
    assert s_g3.cost_timing.cost_complete is True
    assert s_g3.cost_timing.billed_cost_usd == pytest.approx(0.06)

    # --- Group 4: N=3 PF (real PFAnnotatedToolWorkspace -> pf_notice_deliveries cryptographic anchor!) ---
    g4_dir = tmp_path / "TB4-R3-2.6-demo-n3-PF-001"
    g4_dir.mkdir()
    seed_g4 = tmp_path / "seed_g4"
    seed_g4.mkdir()
    (seed_g4 / "shared.py").write_text("VAL = 1\n", encoding="utf-8")
    store_g4 = Store.initialize(g4_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME, seed_g4)
    store_g4.dispatch("w1", worker_id="w1")
    store_g4.dispatch("w2", worker_id="w2")
    store_g4.dispatch("w3", worker_id="w3")
    # w1 edits shared.py via real View, adds explicit file_note, and publishes pub #2
    v1 = View(store_g4, "w1")
    fh = v1.open("shared.py", os.O_WRONLY | os.O_TRUNC, os.getpid())
    v1.write(fh, b"VAL = 2\n", 0, os.getpid())
    v1.release(fh, os.getpid())
    FileQueries(store_g4, "w1").note("shared.py", "Use VAL=2 for new protocol")
    pub_res = publish(store_g4, "w1", "update VAL to 2", ["shared.py"])
    assert pub_res.state == "published" and pub_res.publication is not None
    pub_ref = f"pub:{pub_res.publication}"

    # w2 touches shared.py through real PFAnnotatedToolWorkspace inside run_session -> anchors pf_notice_deliveries!
    class _InnerReadWS:
        identity = {"kind": "mock_inner"}

        def compaction_status(self) -> str:
            return ""

        def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
            if name == "read_file":
                return {"path": args["path"], "content": "1\tVAL = 1\n", "exit_code": 0}
            return {"exit_code": 0, "output": "ok\n", "bytes": 3, "duration_ms": 15}

    annotated_w2 = PFAnnotatedToolWorkspace(_InnerReadWS(), store_g4, "w2", "/workspace")  # type: ignore[arg-type]
    w2_turn = {"n": 0}

    def w2_transport(_p: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        w2_turn["n"] += 1
        observed["http_status"] = 200
        observed["model"] = "gpt-6.2-sol"
        observed["done"] = True
        if w2_turn["n"] == 1:
            observed["finish"] = "tool_calls"
            observed["usage"] = {"input_tokens": 1200, "output_tokens": 100, "cost": 0.015}
            return {
                "role": "assistant",
                "content": "reading shared.py",
                "tool_calls": [
                    {"id": "call_read_shared", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"shared.py"}'}}
                ],
            }
        # Turn 2: assert pf_context entered the actual serialized LLM input!
        parsed = json.loads(body)
        tool_msgs = [m for m in parsed.get("messages", []) if m.get("role") == "tool"]
        assert tool_msgs and "pf_context" in tool_msgs[0]["content"]
        observed["finish"] = "stop"
        observed["usage"] = {"input_tokens": 1600, "output_tokens": 120, "cost": 0.02}
        return {"role": "assistant", "content": "saw update"}

    prov_g4 = Provider.opencode_deepseek_v41_flash(compact_threshold_tokens=100_000)
    st_w2 = run_session(g4_dir / WORKERS_DIRNAME / "w2", prov_g4, annotated_w2, task="Check shared.py", transport=w2_transport, wait=lambda _: None)
    assert st_w2["phase"] == "complete"
    store_g4.close()

    _record_basic_session(g4_dir, "w1", usage_payloads=[{"input_tokens": 1800, "output_tokens": 180, "cost": 0.02}])
    _record_basic_session(g4_dir, "w3", usage_payloads=[{"input_tokens": 1700, "output_tokens": 170, "cost": 0.02}])
    (g4_dir / VERIFIER_DIRNAME / "trunk-export").mkdir(parents=True)
    _write_verification(g4_dir, reward=1.0, passed=6, total=6)
    board_g4 = FreeCollabBoardService(
        g4_dir / BOARD_DB_FILENAME,
        run_id="TB4-R3-2.6-demo-n3-PF-001",
        worker_ids=["w1", "w2", "w3"],
        get_trunk_version_fn=lambda: pub_ref,
    )
    board_g4.declare_ready("w1")
    board_g4.declare_ready("w2")
    board_g4.declare_ready("w3")
    board_g4.finalize("w3", expected_epoch=1, summary="verified pf pub")
    board_g4.close()
    st_g4 = RunState(
        run_id="TB4-R3-2.6-demo-n3-PF-001",
        task_slug="demo",
        arm=Arm.PF,
        mode=RunMode.FREE_COLLAB,
        status=RunStatus.COMPLETED,
        workers_count=3,
        model="gpt-6.2-sol",
        provider="openai",
        git_commit_short="8242364",
        started_at="2026-12-16T01:30:00Z",
        ended_at="2026-12-16T01:34:00Z",
        board_protocol=str(BoardProtocol.FREE_COLLAB),
        workers=tuple(WorkerStateSnapshot(worker_id=w, session_id=w, status=WorkerStatus.DONE, turns=1) for w in ("w1", "w2", "w3")),
        comparison_unit_id=unit_id,
        model_batch_id=batch_id,
        order_seed=seed,
        order_slot=4,
    )
    (g4_dir / RUN_STATE_FILENAME).write_text(st_g4.to_json(), encoding="utf-8")
    write_run_config(g4_dir, {"run_id": st_g4.run_id, "mode": "free-collab", "arm": "pf", "accumulated_wall_ms": 140_000})
    s_g4, _ = write_summary_metrics(g4_dir)

    assert s_g4.pf_evidence is not None
    anchors = s_g4.pf_evidence["passive_notice_anchors"]
    assert len(anchors) >= 1
    matched_anchors = [a for a in anchors if a["call_id"] == "call_read_shared"]
    assert matched_anchors, anchors
    for anc in matched_anchors:
        assert anc["worker_id"] == "w2"
        assert anc["logical_id"]
        assert anc["notice_sha256"]
        assert anc["receipt_matched"] is True

    # Cryptographically cross-check `pf_notice_deliveries.notice_sha256` against w2's receipt AND turn 2 model input!
    w2_db = g4_dir / WORKERS_DIRNAME / "w2" / SESSION_DB_FILENAME
    with sqlite3.connect(w2_db) as con:
        rec_row = con.execute("SELECT logical_id, result FROM receipts WHERE call_id='call_read_shared'").fetchone()
        assert rec_row is not None
        rec_lid, rec_res_raw = rec_row
        rec_res = json.loads(rec_res_raw)
        expected_sha = hashlib.sha256(rec_res["pf_context"].encode("utf-8")).hexdigest()
        assert matched_anchors[0]["logical_id"] == rec_lid
        assert matched_anchors[0]["notice_sha256"] == expected_sha
    inp_w2_t2 = resolve_attempt_model_inputs(w2_db, 2)
    tool_msgs_t2 = [m for m in inp_w2_t2["messages"] if isinstance(m, dict) and m.get("role") == "tool"]
    assert len(tool_msgs_t2) == 1
    tool_payload_t2 = json.loads(tool_msgs_t2[0]["content"])
    assert tool_payload_t2["pf_context"] == rec_res["pf_context"]
    assert hashlib.sha256(tool_payload_t2["pf_context"].encode("utf-8")).hexdigest() == matched_anchors[0]["notice_sha256"]

    # Verify ZERO heuristic intent-attribution keys across ALL 4 groups!
    for s in (s_g1, s_g2, s_g3, s_g4):
        dumped = s.to_dict()
        assert _BANNED_HEURISTIC_KEYS.isdisjoint(_walk_keys(dumped))
        # Round-trip JSON deserialization holds cleanly
        assert SummaryMetrics.from_json(s.to_json()) == s


# ---------------------------------------------------------------------------
# 5. Degraded / Isolated Member Handling
# ---------------------------------------------------------------------------


def test_degraded_isolated_member_n3_run(tmp_path: Path) -> None:
    run_dir = tmp_path / "TB4-R3-2.6-degraded-n3-PF-001"
    run_dir.mkdir()
    seed_dir = tmp_path / "seed_deg"
    seed_dir.mkdir()
    (seed_dir / "main.py").write_text("print('ok')\n", encoding="utf-8")
    store = Store.initialize(run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME, seed_dir)
    store.dispatch("w1", worker_id="w1")
    store.dispatch("w2", worker_id="w2")
    store.dispatch("w3", worker_id="w3")
    store.close()

    board = FreeCollabBoardService(
        run_dir / BOARD_DB_FILENAME,
        run_id="TB4-R3-2.6-degraded-n3-PF-001",
        worker_ids=["w1", "w2", "w3"],
        get_trunk_version_fn=lambda: "pub:1",
    )
    board.isolate_member("w3", reason="container_exited")
    board.declare_ready("w1", summary="w1 done")
    board.declare_ready("w2", summary="w2 done")
    board.finalize("w2", expected_epoch=1, summary="verified by remaining 2 members")
    board.close()

    _record_basic_session(run_dir, "w1", usage_payloads=[{"input_tokens": 1000, "output_tokens": 100, "cost": 0.01}])
    _record_basic_session(run_dir, "w2", usage_payloads=[{"input_tokens": 1200, "output_tokens": 120, "cost": 0.012}])
    # w3 crashed before finishing any LLM turn (session DB exists with 0 attempts)
    with archive(run_dir / WORKERS_DIRNAME / "w3") as db, db:
        save(db, {"id": "w3", "phase": "paused", "turns": 0})
    _write_verification(run_dir, reward=1.0, passed=3, total=3)

    state = RunState(
        run_id="TB4-R3-2.6-degraded-n3-PF-001",
        task_slug="demo",
        arm=Arm.PF,
        mode=RunMode.FREE_COLLAB,
        status=RunStatus.COMPLETED,
        workers_count=3,
        model="gpt-6.2-sol",
        provider="openai",
        git_commit_short="8242364",
        started_at="2026-12-16T02:00:00Z",
        ended_at="2026-12-16T02:05:00Z",
        degraded=True,
        available_workers_count=2,
        isolated_workers=("w3",),
        workers=(
            WorkerStateSnapshot(worker_id="w1", session_id="w1", status=WorkerStatus.DONE, turns=1),
            WorkerStateSnapshot(worker_id="w2", session_id="w2", status=WorkerStatus.DONE, turns=1),
            WorkerStateSnapshot(worker_id="w3", session_id="w3", status=WorkerStatus.ISOLATED, pause_reason=PauseReason.WORKER_ISOLATED, turns=0),
        ),
    )
    (run_dir / RUN_STATE_FILENAME).write_text(state.to_json(), encoding="utf-8")
    summary = collect_summary_metrics(run_dir)
    assert summary.degraded is True
    assert summary.workers_count == 3
    assert summary.available_workers_count == 2
    assert summary.isolated_workers == ("w3",)
    assert summary.isolation_reasons == {"w3": "container_exited"}
    assert summary.trunk_provenance["finalized"] is True
    assert summary.trunk_provenance["verifier_id"] == "w2"
    assert summary.cost_timing.usage_complete is True
    assert summary.cost_timing.cost_complete is True
    assert summary.cost_timing.billed_cost_usd == pytest.approx(0.022)
    by_wid = {w["worker_id"]: w for w in summary.per_worker}
    assert by_wid["w3"]["isolated"] is True
    assert by_wid["w3"]["isolated_reason"] == "container_exited"
    assert by_wid["w1"]["isolated"] is False


# ---------------------------------------------------------------------------
# 6. Round-Aware Prefix (DEF-1.1-04), CLI Flags, Shell Tokenizer & Watch Compat
# ---------------------------------------------------------------------------


def test_round_aware_container_prefix_cli_flags_and_shell_tokenizer() -> None:
    assert container_prefix_for_run_id("TB4-R1-4.2-PF-001") == "tb4-r1-"
    assert container_prefix_for_run_id("TB4-R2-3.4-pp-Git-011") == "tb4-r2-"
    assert container_prefix_for_run_id("TB4-R3-3.6-bep-n3-PF-001") == "tb4-r3-"
    assert container_prefix_for_run_id("custom-smoke") == "tb4-r1-"

    parser = build_parser()
    ns = parser.parse_args(
        [
            "--mode",
            "single",
            "--task",
            "demo",
            "--arm",
            "pf",
            "--comparison-unit-id",
            "UNIT-A-demo-ds41h-r1",
            "--model-batch-id",
            "opencode-ds41flash-high-20261216",
            "--order-seed",
            "TB4-R3-ORDER-20261216",
            "--order-slot",
            "2",
            "--run-kind",
            "independent_repeat",
            "--repeat-idx",
            "2",
            "--step-index",
            "3",
            "--step-name",
            "step-3",
        ]
    )
    assert ns.comparison_unit_id == "UNIT-A-demo-ds41h-r1"
    assert ns.model_batch_id == "opencode-ds41flash-high-20261216"
    assert ns.order_seed == "TB4-R3-ORDER-20261216"
    assert ns.order_slot == 2
    assert ns.run_kind == "independent_repeat"
    assert ns.repeat_idx == 2
    assert ns.step_index == 3
    assert ns.step_name == "step-3"

    inv = extract_shell_cli_invocations(
        'FOO=1 env BAR=2 /e2e_workspace/bin/git -C /app status && pf --json publish -m "done" | cat; board note "hi"'
    )
    assert inv == [("git", "status"), ("pf", "publish"), ("board", "note")]


def test_swe_milestone_watch_read_only_compatibility(tmp_path: Path) -> None:
    if not (_WATCH_REPO / "contracts.py").is_file() or not (_WATCH_REPO / "probes.py").is_file():
        pytest.skip("swe-milestone-watch repo not present on host")

    # Dynamically load swe-milestone-watch/probes.py read-only without polluting sys.path permanently
    old_path = list(sys.path)
    sys.path.insert(0, str(_WATCH_REPO))
    try:
        spec_c = importlib.util.spec_from_file_location("contracts", _WATCH_REPO / "contracts.py")
        spec_p = importlib.util.spec_from_file_location("watch_probes_ro", _WATCH_REPO / "probes.py")
        assert spec_c and spec_c.loader and spec_p and spec_p.loader
        mod_c = importlib.util.module_from_spec(spec_c)
        sys.modules["contracts"] = mod_c
        spec_c.loader.exec_module(mod_c)
        mod_p = importlib.util.module_from_spec(spec_p)
        sys.modules["watch_probes_ro"] = mod_p
        spec_p.loader.exec_module(mod_p)
    finally:
        sys.path[:] = old_path

    # Construct a v1-compatible single-agent PF run written by our updated schema
    run_dir = tmp_path / "TB4-R3-2.6-watch-n1-PF-001"
    run_dir.mkdir()
    seed_dir = tmp_path / "seed_watch"
    seed_dir.mkdir()
    (seed_dir / "x.txt").write_text("hi\n", encoding="utf-8")
    store = Store.initialize(run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME, seed_dir)
    store.dispatch("w1", worker_id="w1")
    store.close()
    _record_basic_session(run_dir, "w1", usage_payloads=[{"input_tokens": 1000, "output_tokens": 100, "cost": 0.01}])
    _write_verification(run_dir, reward=1.0, passed=2, total=2)
    st = RunState(
        run_id="TB4-R3-2.6-watch-n1-PF-001",
        task_slug="demo",
        arm=Arm.PF,
        mode=RunMode.SINGLE,
        status=RunStatus.COMPLETED,
        workers_count=1,
        model="gpt-6.2-sol",
        provider="openai",
        git_commit_short="8242364",
        started_at="2026-12-16T03:00:00Z",
        ended_at="2026-12-16T03:02:00Z",
        comparison_unit_id="UNIT-A-watch-r1",
        model_batch_id="openai-gpt62sol-high-20261216",
        workers=(WorkerStateSnapshot(worker_id="w1", session_id="w1", status=WorkerStatus.DONE, turns=1),),
    )
    (run_dir / RUN_STATE_FILENAME).write_text(st.to_json(), encoding="utf-8")
    write_run_config(
        run_dir,
        {
            "run_id": st.run_id,
            "mode": "single",
            "arm": "pf",
            "workers_count": 1,
            "model": "gpt-6.2-sol",
            "provider": "openai",
            "git_commit_short": "8242364",
            "git_dirty": False,
            "accumulated_wall_ms": 95_000,
        },
    )
    write_summary_metrics(run_dir)

    # 1. Verify session.sqlite3 & store.sqlite3 pass swe-watch verify_schema with ZERO drift!
    con_s = mod_p.open_ro_sqlite(run_dir / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME)
    try:
        assert mod_p.verify_schema(con_s, "session") == []
    finally:
        con_s.close()

    con_pf = mod_p.open_ro_sqlite(run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME)
    try:
        assert mod_p.verify_schema(con_pf, "tb4_pf_store") == []
    finally:
        con_pf.close()

    # 2. Verify _read_tb4_summary and _read_tb4_run_config consume extended JSON cleanly!
    parsed_sum = mod_p._read_tb4_summary(run_dir / "summary.json")
    assert parsed_sum["schema_version"] == "pf.summary.v1"
    assert parsed_sum["reward"] == 1.0
    assert parsed_sum["total_tokens"] == 1100
    assert parsed_sum["wall_clock_ms"] == 95_000
    parsed_cfg = mod_p._read_tb4_run_config(run_dir / "run_config.json")
    assert parsed_cfg["mode"] == "single"
    assert parsed_cfg["arm"] == "pf"

    # 3. Full _inspect_tb4_target produces ZERO schema_drift alerts!
    snap, alerts = mod_p._inspect_tb4_target(
        {"name": st.run_id, "trial_dir": str(run_dir), "arm": "pf", "layout": "tb4"},
        {},
        now=1800000000.0,
        th=dict(mod_c.DEFAULT_THRESHOLDS),
        replay=False,
        replay_session=None,
        replay_cutoff_ts=None,
        ps_rows=[],
        docker_containers=[],
        fuse_mounts=[],
    )
    drift_alerts = [a for a in alerts if a.event_type == "schema_drift"]
    assert drift_alerts == [], drift_alerts
    assert snap["summary"]["reward"] == 1.0
    assert snap["summary"]["wall_clock_ms"] == 95_000


def test_real_historical_run_copy_matches_tb4_r3_1_1_spec(tmp_path: Path) -> None:
    """Copy-only verification against real frozen `TB4-R3-2.3-PF-001` archive when present on host."""
    src = Path.home() / "codes" / "provenancefs" / "runs" / "TB4-R3-2.3-PF-001"
    if not (src / RUN_STATE_FILENAME).is_file() or not (src / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME).is_file():
        pytest.skip("Historical TB4-R3-2.3-PF-001 archive not present on host")

    dst = tmp_path / "TB4-R3-2.3-PF-001"
    dst.mkdir()
    for fn in (RUN_STATE_FILENAME, "run_config.json"):
        if (src / fn).is_file():
            shutil.copy2(src / fn, dst / fn)
    (dst / WORKERS_DIRNAME / "w1").mkdir(parents=True)
    for suf in ("", "-wal", "-shm"):
        sf = src / WORKERS_DIRNAME / "w1" / f"{SESSION_DB_FILENAME}{suf}"
        if sf.is_file():
            shutil.copy2(sf, dst / WORKERS_DIRNAME / "w1" / sf.name)
    if (src / PF_STATE_DIRNAME / STORE_DB_FILENAME).is_file():
        (dst / PF_STATE_DIRNAME).mkdir(parents=True)
        for suf in ("", "-wal", "-shm"):
            sf = src / PF_STATE_DIRNAME / f"{STORE_DB_FILENAME}{suf}"
            if sf.is_file():
                shutil.copy2(sf, dst / PF_STATE_DIRNAME / sf.name)

    summary = collect_summary_metrics(dst)
    ct = summary.cost_timing
    assert ct.retained_input_tokens == 8_981_701
    assert ct.retained_cached_tokens == 8_442_496
    assert ct.retained_output_tokens == 223_035
    assert ct.retained_reasoning_tokens == 178_042
    assert ct.compaction_tokens == 37_686
    assert ct.waste_tokens == 172_255
    assert ct.total_tokens_exact == 9_242_422
    assert ct.total_tokens_with_estimated == 9_414_677
    assert ct.total_tokens_complete is None
    assert ct.usage_complete is False
    assert ct.cost_complete is False
    assert ct.billed_cost_usd is None
    assert ct.opencode_list_cost_usd == pytest.approx(0.248872)
    assert ct.opencode_allowance_usd == pytest.approx(0.149323)
    assert ct.usage_estimated_attempts == 2
    assert ct.unknown_usage_attempts == 5
    assert ct.rate_limit_429_count == 3
    assert summary.pf_evidence is not None
    assert summary.traceability["all_attempts_have_body"] is True
    assert _BANNED_HEURISTIC_KEYS.isdisjoint(_walk_keys(summary.to_dict()))
