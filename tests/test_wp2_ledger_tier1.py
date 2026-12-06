"""Tests for WP2 unified HTTP-200 waste token accounting and Tier-1 compaction event alignment."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from pf_runner.compaction import truncate_tool_result
from pf_runner.contracts import PauseReason
from pf_runner.host_archive import (
    _estimate_http200_missing_usage,
    archive,
    encode,
    estimate_body_tokens,
    finish_attempt,
    save,
    start_attempt,
    summarize_session_usage,
)
from pf_runner.host_loop import run_session
from pf_runner.host_provider import Provider, ProviderError, RequestCancelled


class _StubWorkspace:
    def __init__(self, outputs: dict[str, dict[str, Any]] | None = None) -> None:
        self._outputs = outputs or {}
        self.identity = {"kind": "stub_wp2", "workdir": "/app"}

    def compaction_status(self) -> str:
        return "clean"

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "bash":
            cmd = str(arguments.get("command") or "")
            if cmd in self._outputs:
                return dict(self._outputs[cmd])
            return {"exit_code": 0, "output": f"ran:{cmd}"}
        return {"ok": True}


def _make_provider(*, compact_threshold_tokens: int = 200_000) -> Provider:
    return Provider(
        provider="opencode",
        endpoint="https://example.invalid/v1/chat/completions",
        model="deepseek-v4.1-flash",
        api_key_env="OPENCODE_API_KEY",
        protocol="chat_completions",
        replay_family="deepseek-chat",
        reasoning_effort="high",
        reasoning_field="reasoning_content",
        context_window=1_000_000,
        compact_threshold_tokens=compact_threshold_tokens,
        max_output_tokens=65_536,
        max_retries=0,
    )


def _make_tool_call(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": encode(arguments)},
    }


def _assert_token_identity(summary: Any) -> None:
    assert summary.total_tokens == (
        summary.retained_input_tokens
        + summary.retained_output_tokens
        + summary.compaction_tokens
        + summary.waste_tokens
    )


def test_main_loop_http200_cancel_accounts_estimated_waste_and_partial_response(tmp_path: Path) -> None:
    provider = _make_provider()
    ws = _StubWorkspace()
    cancel_flag = False
    progress_calls: list[tuple[int, int]] = []
    sent_bodies: list[str] = []

    partial_msg = {
        "role": "assistant",
        "content": "partial-answer",
        "reasoning_content": "thinking-" * 50,
        "tool_calls": [
            {
                "id": "tc-1",
                "type": "function",
                "function": {"name": "bash", "arguments": '{"command":"pytest -q"}'},
            }
        ],
    }

    def _transport(
        _prov: Provider,
        _sid: str,
        body: str,
        observed: dict[str, Any],
        *,
        should_cancel: Any = None,
    ) -> dict[str, Any]:
        nonlocal cancel_flag
        sent_bodies.append(body)
        assert callable(should_cancel)
        observed["http_status"] = 200
        observed["stream_stats"] = {
            "partial_content_chars": len(partial_msg["content"]),
            "partial_reasoning_chars": len(partial_msg["reasoning_content"]),
            "partial_tool_calls": 1,
        }
        cancel_flag = True
        raise RequestCancelled("operator stop during HTTP 200 SSE", partial_response=partial_msg, http_status=200)

    sess_dir = tmp_path / "sess_main_cancel"
    state = run_session(
        sess_dir,
        provider,
        ws,
        task="Run task and cancel mid-stream.",
        transport=_transport,
        wait=lambda _s: None,
        pause_requested=lambda: cancel_flag,
        on_progress=lambda turns, tokens: progress_calls.append((turns, tokens)),
    )

    assert state["phase"] == "paused"
    assert state["pause"] == str(PauseReason.OPERATOR_STOP)

    est_in = estimate_body_tokens(sent_bodies[0])
    expected_out_bytes = (
        len(partial_msg["content"])
        + len(partial_msg["reasoning_content"])
        + len(b"bash")
        + len(b'{"command":"pytest -q"}')
    )
    est_out = (expected_out_bytes + 3) // 4
    expected_waste = est_in + est_out
    assert est_in > 0 and est_out > 0

    with archive(sess_dir) as db:
        row = db.execute(
            "SELECT status, usage, usage_estimated, input_tokens, output_tokens, charge_for_fuse, observed, response "
            "FROM attempts"
        ).fetchone()
        assert row is not None
        assert row["status"] == "interrupted"
        assert row["usage"] is None
        assert row["usage_estimated"] == 1
        assert row["input_tokens"] == est_in
        assert row["output_tokens"] == est_out
        assert row["charge_for_fuse"] == expected_waste
        assert row["charge_for_fuse"] < est_in + provider.max_output_tokens
        obs = json.loads(row["observed"])
        assert obs["estimated_usage"] == {
            "input_tokens": est_in,
            "output_tokens": est_out,
            "method": "utf8_bytes_div_4",
            "estimated": True,
        }
        assert json.loads(row["response"]) == partial_msg

        summary = summarize_session_usage(db)
        assert summary.waste_tokens == expected_waste
        assert summary.total_tokens == expected_waste
        assert summary.total_fuse_charge == expected_waste
        assert summary.logical_llm_ms == 0
        _assert_token_identity(summary)

    assert state["total_tokens"] == expected_waste
    assert progress_calls == [(0, expected_waste)]


def test_tier2_compaction_http200_cancel_accounts_estimated_waste(tmp_path: Path) -> None:
    provider = _make_provider(compact_threshold_tokens=100)
    ws = _StubWorkspace({"cmd1": {"exit_code": 0, "output": "ok-1"}, "cmd2": {"exit_code": 0, "output": "ok-2"}})
    cancel_flag = False
    progress_calls: list[tuple[int, int]] = []
    call_count = 0
    compact_body = ""
    partial_compact = {"role": "assistant", "content": "## 当前目标与子单\npartial summary"}

    def _transport(
        _prov: Provider,
        _sid: str,
        body: str,
        observed: dict[str, Any],
        *,
        should_cancel: Any = None,
    ) -> dict[str, Any]:
        nonlocal call_count, cancel_flag, compact_body
        call_count += 1
        observed["http_status"] = 200
        if call_count == 1:
            observed["done"] = True
            observed["finish"] = "tool_calls"
            observed["usage"] = {"prompt_tokens": 200, "completion_tokens": 40}
            return {
                "role": "assistant",
                "content": "step1",
                "tool_calls": [_make_tool_call("c1", "bash", {"command": "cmd1"})],
            }
        if call_count == 2:
            observed["done"] = True
            observed["finish"] = "tool_calls"
            observed["usage"] = {"prompt_tokens": 300, "completion_tokens": 50}
            return {
                "role": "assistant",
                "content": "step2",
                "tool_calls": [_make_tool_call("c2", "bash", {"command": "cmd2"})],
            }
        # 3rd call is Tier-2 compaction (messages > 4 and estimated input tokens >= 100).
        compact_body = body
        observed["stream_stats"] = {
            "partial_content_chars": len(partial_compact["content"]),
            "partial_reasoning_chars": 120,
            "partial_tool_calls": 0,
        }
        cancel_flag = True
        raise RequestCancelled("wall stop during Tier-2 compaction", partial_response=partial_compact, http_status=200)

    sess_dir = tmp_path / "sess_t2_cancel"
    state = run_session(
        sess_dir,
        provider,
        ws,
        task="Trigger tier2 compaction then cancel.",
        transport=_transport,
        wait=lambda _s: None,
        pause_requested=lambda: cancel_flag,
        on_progress=lambda turns, tokens: progress_calls.append((turns, tokens)),
        compact_threshold_tokens=100,
    )

    assert state["phase"] == "paused"
    assert state["pause"] == str(PauseReason.OPERATOR_STOP)
    assert compact_body != ""

    est_in = estimate_body_tokens(compact_body)
    est_out = (len(partial_compact["content"]) + 120 + 3) // 4
    expected_waste = est_in + est_out

    with archive(sess_dir) as db:
        comp_row = db.execute(
            "SELECT status, purpose, usage, usage_estimated, input_tokens, output_tokens, charge_for_fuse, response "
            "FROM attempts WHERE purpose='compaction'"
        ).fetchone()
        assert comp_row is not None
        assert comp_row["status"] == "interrupted"
        assert comp_row["usage"] is None
        assert comp_row["usage_estimated"] == 1
        assert comp_row["input_tokens"] == est_in
        assert comp_row["output_tokens"] == est_out
        assert comp_row["charge_for_fuse"] == expected_waste
        assert json.loads(comp_row["response"]) == partial_compact

        summary = summarize_session_usage(db)
        assert summary.retained_input_tokens == 500
        assert summary.retained_output_tokens == 90
        assert summary.compaction_tokens == 0
        assert summary.waste_tokens == expected_waste
        assert summary.total_tokens == 590 + expected_waste
        _assert_token_identity(summary)

    assert state["total_tokens"] == 590 + expected_waste
    assert progress_calls[-1] == (2, 590 + expected_waste)


def test_non_http200_failures_have_zero_charge_and_zero_waste(tmp_path: Path) -> None:
    sess_dir = tmp_path / "sess_non200"
    body = encode({"model": "deepseek-v4.1-flash", "max_tokens": 4096, "messages": [{"role": "user", "content": "hi"}]})
    with archive(sess_dir) as db:
        with db:
            a1, _ = start_attempt(db, "l1", body, {"provider": "opencode"}, purpose="turn")
            finish_attempt(db, a1, 0.5, "transient", {"http_status": 503}, error="503 bad gateway")
            a2, _ = start_attempt(db, "l2", body, {"provider": "opencode"}, purpose="turn")
            finish_attempt(db, a2, 0.2, "interrupted", {}, error="connect timeout before HTTP headers")
            a3, _ = start_attempt(db, "l3", body, {"provider": "opencode"}, purpose="turn")
            finish_attempt(db, a3, 0.1, "usage_limit", {"http_status": 429}, error="quota exceeded")
            a4, _ = start_attempt(db, "l4", body, {"provider": "opencode"}, purpose="turn")
            finish_attempt(db, a4, 0.3, "incomplete", {"http_status": 502}, error="upstream reset")

        rows = db.execute(
            "SELECT id, status, usage, usage_estimated, input_tokens, output_tokens, charge_for_fuse "
            "FROM attempts ORDER BY id"
        ).fetchall()
        assert len(rows) == 4
        for row in rows:
            assert row["usage"] is None
            assert row["usage_estimated"] == 0
            assert row["input_tokens"] is None
            assert row["output_tokens"] is None
            assert row["charge_for_fuse"] == 0

        summary = summarize_session_usage(db)
        assert summary.waste_tokens == 0
        assert summary.total_tokens == 0
        assert summary.total_fuse_charge == 0
        assert summary.logical_llm_ms == 0
        _assert_token_identity(summary)


def test_startup_orphaned_in_flight_cleanup_backfills_http200_and_zeroes_non200(tmp_path: Path) -> None:
    provider = _make_provider()
    ws = _StubWorkspace()
    sess_dir = tmp_path / "sess_orphan"
    body = encode(provider.body([{"role": "system", "content": "sys"}, {"role": "user", "content": "hello world"}]))
    est_in = estimate_body_tokens(body)

    with archive(sess_dir) as db, db:
        a1, _ = start_attempt(db, "l1", body, provider.identity, purpose="turn")
        db.execute(
            "UPDATE attempts SET observed = ? WHERE id = ?",
            (
                encode(
                    {
                        "http_status": 200,
                        "stream_stats": {"partial_content_chars": 40, "partial_reasoning_chars": 80},
                    }
                ),
                a1,
            ),
        )
        a2, _ = start_attempt(db, "l2", body, provider.identity, purpose="turn")
        save(
            db,
            {
                "id": "sess-orphan-1",
                "origin": provider.identity,
                "provider": provider.identity,
                "workspace": ws.identity,
                "git_commit_short": None,
                "phase": "model",
                "tasks": ["hello world"],
                "draft_paths": [],
                "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "hello world"}],
                "pending_hash": None,
                "last_prompt_tokens": 0,
                "last_prompt_msg_count": 0,
                "active_tool": None,
                "queue": [],
                "answer": None,
                "logical_id": "l3",
                "portable_for": None,
                "pause": None,
                "turns": 0,
                "compaction_tier1_count": 0,
                "compaction_tier2_count": 0,
                "compaction_tokens": 0,
                "total_tokens": 0,
                "warnings": [],
            },
        )

    def _finish_ok(_prov: Provider, _sid: str, _body: str, observed: dict[str, Any]) -> dict[str, Any]:
        observed["http_status"] = 200
        observed["done"] = True
        observed["finish"] = "stop"
        observed["usage"] = {"prompt_tokens": 100, "completion_tokens": 20}
        return {"role": "assistant", "content": "recovered"}

    state = run_session(sess_dir, provider, ws, task=None, transport=_finish_ok, wait=lambda _s: None)
    assert state["phase"] == "complete"

    est_out = (40 + 80 + 3) // 4
    with archive(sess_dir) as db:
        r1 = db.execute(
            "SELECT status, usage_estimated, input_tokens, output_tokens, charge_for_fuse, observed FROM attempts WHERE id = ?",
            (a1,),
        ).fetchone()
        r2 = db.execute(
            "SELECT status, usage_estimated, input_tokens, output_tokens, charge_for_fuse FROM attempts WHERE id = ?",
            (a2,),
        ).fetchone()
        assert r1["status"] == "interrupted"
        assert r1["usage_estimated"] == 1
        assert r1["input_tokens"] == est_in
        assert r1["output_tokens"] == est_out
        assert r1["charge_for_fuse"] == est_in + est_out
        assert json.loads(r1["observed"])["estimated_usage"]["estimated"] is True

        assert r2["status"] == "interrupted"
        assert r2["usage_estimated"] == 0
        assert r2["input_tokens"] is None
        assert r2["output_tokens"] is None
        assert r2["charge_for_fuse"] == 0

        summary = summarize_session_usage(db)
        assert summary.waste_tokens == est_in + est_out
        assert summary.retained_input_tokens == 100
        assert summary.retained_output_tokens == 20
        assert summary.total_tokens == 120 + est_in + est_out
        _assert_token_identity(summary)


def test_tier1_single_truncation_and_batch_fold_align_1_to_1_with_events(tmp_path: Path) -> None:
    # Verify truncate_tool_result keeps its 2-tuple signature.
    truncated_dict, did_trunc = truncate_tool_result({"exit_code": 0, "output": "Z" * 10_000}, max_chars=2_000)
    assert did_trunc is True
    assert isinstance(truncated_dict, dict)
    assert truncated_dict["tier1_truncated"] is True

    provider = _make_provider(compact_threshold_tokens=200_000)
    outputs = {
        "huge": {"exit_code": 0, "output": "H" * 10_000},
        **{f"b{i}": {"exit_code": 0, "output": f"body_{i}_" + ("X" * 2_200)} for i in range(1, 7)},
    }
    ws = _StubWorkspace(outputs=outputs)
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

    sess_dir = tmp_path / "sess_tier1_align"
    state = run_session(
        sess_dir,
        provider,
        ws,
        task="test 1:1 tier1 events",
        transport=_transport,
        wait=lambda _s: None,
        compact_threshold_tokens=200_000,
        tier1_max_tool_chars=6_000,
        tier1_fold_min_chars=800,
        tier1_keep_recent_tools=2,
        tier1_fold_trigger_tokens=40_000,
        tier1_fold_min_batch_chars=8_000,
        tier1_fold_min_savings_ratio=0.0,
    )

    with archive(sess_dir) as db:
        ev_rows = db.execute("SELECT detail FROM events WHERE kind='compaction_tier1' ORDER BY id ASC").fetchall()
        ckpt = json.loads(db.execute("SELECT state FROM checkpoint WHERE id=1").fetchone()["state"])

    details = [json.loads(r["detail"]) for r in ev_rows]
    assert len(details) == 2
    assert ckpt["compaction_tier1_count"] == len(details) == state["compaction_tier1_count"] == 2

    single = details[0]
    assert single["mode"] == "single_tool_truncation"
    assert single["call_id"] == "c0"
    assert single["tool"] == "bash"
    assert single["folded_count"] == 0
    assert single["truncated_count"] == 1
    assert single["chars_saved"] > 3_500
    assert single["tokens_saved_est"] == (single["chars_saved"] + 3) // 4

    batch = details[1]
    assert batch["mode"] == "batch_fold"
    assert batch["folded_count"] >= 2
    assert batch["chars_saved"] > 6_000


def test_legacy_db_lazy_estimation_and_non_double_counting(tmp_path: Path) -> None:
    sess_dir = tmp_path / "sess_legacy"
    body = encode({"model": "deepseek-v4.1-flash", "messages": [{"role": "user", "content": "legacy prompt"}]})
    est_in = estimate_body_tokens(body)

    with archive(sess_dir) as db, db:
        a1, bh = start_attempt(db, "l1", body, {"provider": "opencode"}, purpose="turn")
        # Simulate a legacy HTTP-200 interrupted row (usage=NULL, input_tokens=NULL, output_tokens=NULL, charge=0)
        obs = {
            "http_status": 200,
            "stream_stats": {"partial_content_chars": 100, "partial_reasoning_chars": 200},
        }
        resp = {
            "role": "assistant",
            "content": "X" * 100,
            "reasoning_content": "Y" * 200,
            "tool_calls": [{"function": {"name": "read_file", "arguments": '{"path":"a.py"}'}}],
        }
        db.execute(
            """
            UPDATE attempts
            SET status = 'interrupted', latency_s = 12.5, observed = ?, response = ?,
                usage = NULL, input_tokens = NULL, output_tokens = NULL, charge_for_fuse = 0
            WHERE id = ?
            """,
            (encode(obs), encode(resp), a1),
        )
        e_in, e_out = _estimate_http200_missing_usage(db, bh, obs, resp)
        expected_out = (100 + 200 + len("read_file") + len('{"path":"a.py"}') + 3) // 4
        assert e_in == est_in
        assert e_out == expected_out

    # Open strictly read-only to confirm summarize_session_usage works on frozen historical DBs.
    ro = sqlite3.connect(f"{(sess_dir / 'session.sqlite3').as_uri()}?mode=ro", uri=True)
    ro.row_factory = sqlite3.Row
    try:
        summary = summarize_session_usage(ro)
    finally:
        ro.close()

    assert summary.waste_tokens == est_in + expected_out
    assert summary.total_tokens == est_in + expected_out
    assert summary.logical_llm_ms == 0
    _assert_token_identity(summary)


@pytest.mark.parametrize(
    ("run_name", "expected_waste"),
    [
        ("TB4-R1-4.1-Git-003", 646_022),
        ("TB4-R1-4.1-PF-003", 474_506),
    ],
)
def test_offline_replay_recovers_historical_http200_waste_tokens(run_name: str, expected_waste: int) -> None:
    run_dir = Path("/home/feiyang/codes/provenancefs/runs") / run_name
    if not run_dir.is_dir():
        pytest.skip(f"Offline replay fixture not present: {run_dir}")

    worker_dbs = sorted((run_dir / "workers").glob("*/session.sqlite3"))
    if not worker_dbs:
        pytest.skip(f"No worker session.sqlite3 found under {run_dir}")

    total_waste = 0
    total_tokens = 0
    total_retained_in = 0
    total_retained_out = 0
    total_compaction = 0

    for db_path in worker_dbs:
        conn = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            summary = summarize_session_usage(conn)
        finally:
            conn.close()
        _assert_token_identity(summary)
        total_waste += summary.waste_tokens
        total_tokens += summary.total_tokens
        total_retained_in += summary.retained_input_tokens
        total_retained_out += summary.retained_output_tokens
        total_compaction += summary.compaction_tokens

    assert total_waste == expected_waste
    assert total_tokens == total_retained_in + total_retained_out + total_compaction + total_waste


def test_transient_http200_stream_timeout_with_provider_error_accounts_estimated_waste(tmp_path: Path) -> None:
    provider = _make_provider()
    ws = _StubWorkspace()
    sent_bodies: list[str] = []

    def _timeout_transport(_prov: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        sent_bodies.append(body)
        observed["http_status"] = 200
        observed["stream_stats"] = {"partial_content_chars": 0, "partial_reasoning_chars": 4000}
        raise ProviderError(
            "transient",
            "Stream exceeded max_request_seconds",
            partial_response={"role": "assistant", "content": "", "reasoning_content": "R" * 4000},
            retryable=True,
            http_status=200,
        )

    sess_dir = tmp_path / "sess_transient_200"
    state = run_session(sess_dir, provider, ws, task="timeout test", transport=_timeout_transport, wait=lambda _s: None)
    assert state["pause"] == "transient"

    est_in = estimate_body_tokens(sent_bodies[0])
    est_out = 1000
    with archive(sess_dir) as db:
        row = db.execute("SELECT status, usage, usage_estimated, charge_for_fuse FROM attempts").fetchone()
        assert row["status"] == "transient"
        assert row["usage"] is None
        assert row["usage_estimated"] == 1
        assert row["charge_for_fuse"] == est_in + est_out
        summary = summarize_session_usage(db)
        assert summary.waste_tokens == est_in + est_out
        assert summary.total_tokens == est_in + est_out
        _assert_token_identity(summary)
    assert state["total_tokens"] == est_in + est_out
