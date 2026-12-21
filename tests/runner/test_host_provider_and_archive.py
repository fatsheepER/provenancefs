"""Unit tests for `pf_runner.host_provider` and `pf_runner.host_archive`."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from pf_runner.contracts import RUNNER_REQUIRED_TABLES
from pf_runner.host_archive import (
    archive,
    check_session_integrity,
    encode,
    finish_attempt,
    start_attempt,
    summarize_session_usage,
)
from pf_runner.host_provider import (
    TOOLS,
    GoUsageLimitError,
    ModelUsage,
    Provider,
    ProviderError,
    compute_backoff_delay,
    read_responses_stream,
    read_stream,
    responses_tools,
    send_with_retry,
    server_error,
)


def _sse_lines(chunks: list[str]) -> list[bytes]:
    out: list[bytes] = []
    for chunk in chunks:
        out.append(f"data: {chunk}\n".encode())
        out.append(b"\n")
    return out


def _named_sse_lines(pairs: list[tuple[str, dict[str, Any]]]) -> list[bytes]:
    out: list[bytes] = []
    for event_name, payload in pairs:
        out.append(f"event: {event_name}\n".encode())
        out.append(f"data: {json.dumps(payload)}\n".encode())
        out.append(b"\n")
    return out


# ---------------------------------------------------------------------------
# ModelUsage & Provider presets
# ---------------------------------------------------------------------------


def test_model_usage_accounting_chat_and_responses() -> None:
    chat_usage = ModelUsage.from_usage_dict(
        {
            "prompt_tokens": 12_000,
            "completion_tokens": 1_500,
            "total_tokens": 13_500,
            "prompt_tokens_details": {"cached_tokens": 4_000},
            "completion_tokens_details": {"reasoning_tokens": 600},
            "cost": 0.042,
        }
    )
    assert chat_usage.input_tokens == 12_000
    assert chat_usage.output_tokens == 1_500
    assert chat_usage.cached_tokens == 4_000
    assert chat_usage.reasoning_tokens == 600
    assert chat_usage.uncached_input_tokens == 8_000
    assert chat_usage.fuse_charge == 9_500
    assert chat_usage.cost == pytest.approx(0.042)

    resp_usage = ModelUsage.from_usage_dict(
        {
            "input_tokens": 20_000,
            "output_tokens": 2_500,
            "total_tokens": 22_500,
            "input_tokens_details": {"cached_tokens": 10_000},
            "output_tokens_details": {"reasoning_tokens": 1_200},
        }
    )
    assert resp_usage.input_tokens == 20_000
    assert resp_usage.output_tokens == 2_500
    assert resp_usage.cached_tokens == 10_000
    assert resp_usage.reasoning_tokens == 1_200
    assert resp_usage.fuse_charge == 12_500

    # DeepSeek / OpenCode Go prompt_cache_hit_tokens compatibility
    ds_usage = ModelUsage.from_usage_dict(
        {"prompt_tokens": 5_000, "completion_tokens": 400, "prompt_cache_hit_tokens": 3_000}
    )
    assert ds_usage.cached_tokens == 3_000
    assert ds_usage.fuse_charge == 2_400

    combined = chat_usage + resp_usage
    assert combined.input_tokens == 32_000
    assert combined.output_tokens == 4_000
    assert combined.cached_tokens == 14_000
    assert combined.fuse_charge == 22_000


def test_provider_presets_chat_completions_and_responses() -> None:
    oc = Provider.opencode_deepseek_v41_flash(compact_threshold_tokens=64_000)
    assert oc.provider == "opencode"
    assert oc.model == "deepseek-v4.1-flash"
    assert oc.protocol == "chat_completions"
    assert oc.max_retries is None  # Infinite exponential backoff default
    assert oc.effective_compact_threshold_tokens == 64_000

    oc_default = Provider.opencode_deepseek_v41_flash(context_window=200_000)
    assert oc_default.effective_compact_threshold_tokens == 140_000  # 70% default (< 220K cap)

    oc_1m = Provider.opencode_deepseek_v41_flash(context_window=1_000_000)
    assert oc_1m.effective_compact_threshold_tokens == 220_000  # capped at DEFAULT_COMPACT_MAX_TOKENS

    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello"},
    ]
    oc_body = oc.body(msgs, TOOLS)
    assert oc_body["model"] == "deepseek-v4.1-flash"
    assert oc_body["stream"] is True
    assert oc_body["stream_options"] == {"include_usage": True}
    assert oc_body["messages"] == msgs
    assert len(oc_body["tools"]) == 6

    oa = Provider.openai_gpt_62_sol()
    assert oa.provider == "openai"
    assert oa.model == "gpt-6.2-sol"
    assert oa.protocol == "responses"
    assert oa.max_retries is None
    oa_body = oa.body(msgs, TOOLS)
    assert oa_body["model"] == "gpt-6.2-sol"
    assert oa_body["store"] is False
    assert oa_body["include"] == ["reasoning.encrypted_content"]
    assert oa_body["input"][0] == {"role": "developer", "content": "sys"}
    assert oa_body["reasoning"] == {"effort": "medium", "summary": "concise"}
    # Responses strict tools make optional fields nullable and required
    rtools = responses_tools(TOOLS)
    assert all(t["strict"] is True for t in rtools)
    read_tool = next(t for t in rtools if t["name"] == "read_file")
    assert set(read_tool["parameters"]["required"]) == {"path", "start_line", "end_line"}
    assert read_tool["parameters"]["properties"]["start_line"]["type"] == ["integer", "null"]


# ---------------------------------------------------------------------------
# SSE streaming readers & layered timeouts
# ---------------------------------------------------------------------------


def test_read_stream_chat_completions_tool_calls_and_usage() -> None:
    lines = _sse_lines(
        [
            json.dumps(
                {
                    "id": "chatcmpl-1",
                    "model": "deepseek-v4.1-flash",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "role": "assistant",
                                "reasoning_content": "Inspecting workspace.",
                                "tool_calls": [
                                    {"index": 0, "id": "call_1", "function": {"name": "read_file", "arguments": '{"path":'}},
                                ],
                            },
                        }
                    ],
                }
            ),
            json.dumps(
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "function": {"arguments": '"README.md"}'}},
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 500,
                        "completion_tokens": 45,
                        "prompt_tokens_details": {"cached_tokens": 100},
                    },
                }
            ),
            "[DONE]",
        ]
    )
    observed: dict[str, Any] = {}
    msg = read_stream(lines, observed)
    assert msg["role"] == "assistant"
    assert msg["reasoning_content"] == "Inspecting workspace."
    assert len(msg["tool_calls"]) == 1
    assert msg["tool_calls"][0]["id"] == "call_1"
    assert msg["tool_calls"][0]["function"]["name"] == "read_file"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"path": "README.md"}
    assert observed["usage"]["prompt_tokens"] == 500


def test_read_responses_stream_gpt_62_sol() -> None:
    lines = _named_sse_lines(
        [
            (
                "response.output_item.added",
                {
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {"type": "function_call", "id": "fc_1", "call_id": "call_r1", "name": "bash", "arguments": ""},
                },
            ),
            (
                "response.function_call_arguments.delta",
                {"type": "response.function_call_arguments.delta", "output_index": 0, "delta": '{"command":"ls"}'},
            ),
            (
                "response.completed",
                {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_123",
                        "prompt_cache_diagnostics": {"type":"unavailable","reason":"expired","read_tokens":543,"id":"private"},
                        "model": "gpt-6.2-sol",
                        "status": "completed",
                        "output": [
                            {
                                "type": "reasoning",
                                "id": "rs_1",
                                "encrypted_content": "ENC_BLOB",
                                "summary": [{"type": "summary_text", "text": "Checking files"}],
                            },
                            {
                                "type": "function_call",
                                "id": "fc_1",
                                "call_id": "call_r1",
                                "name": "bash",
                                "arguments": '{"command":"ls"}',
                            },
                        ],
                        "usage": {
                            "input_tokens": 800,
                            "output_tokens": 60,
                            "input_tokens_details": {"cached_tokens": 200},
                            "output_tokens_details": {"reasoning_tokens": 30},
                        },
                    },
                },
            ),
        ]
    )
    observed: dict[str, Any] = {}
    msg = read_responses_stream(lines, observed)
    assert msg["role"] == "assistant"
    assert len(msg["tool_calls"]) == 1
    assert msg["tool_calls"][0]["id"] == "call_r1"
    assert msg["tool_calls"][0]["function"]["name"] == "bash"
    assert len(msg["responses_output"]) == 2
    assert observed["prompt_cache_diagnostics"] == {"type":"unavailable","reason":"expired","read_tokens":543}
    usage = ModelUsage.from_usage_dict(observed["usage"])
    assert usage.input_tokens == 800
    assert usage.cached_tokens == 200
    assert usage.reasoning_tokens == 30


def test_layered_stream_timeouts() -> None:
    now = [0.0]

    def clock() -> float:
        return now[0]

    def slow_idle_lines():
        yield b": keepalive\n"
        now[0] += 12.0  # Exceeds idle_timeout=10.0 without model progress
        yield b": keepalive\n"

    with pytest.raises(ProviderError) as exc_idle:
        read_stream(slow_idle_lines(), {}, idle_timeout=10.0, total_timeout=60.0, clock=clock)
    assert exc_idle.value.kind == "transient"
    assert "stalled" in str(exc_idle.value)

    now[0] = 0.0

    def slow_total_lines():
        for _ in range(5):
            now[0] += 5.0
            yield (
                b"data: "
                + json.dumps({"choices": [{"index": 0, "delta": {"content": "x"}}]}).encode()
                + b"\n"
            )
            yield b"\n"

    with pytest.raises(ProviderError) as exc_total:
        read_stream(slow_total_lines(), {}, idle_timeout=10.0, total_timeout=12.0, clock=clock)
    assert exc_total.value.kind == "transient"
    assert "max_request_seconds" in str(exc_total.value)


# ---------------------------------------------------------------------------
# GoUsageLimitError & Infinite Exponential Backoff Retry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "payload"),
    [
        (402, {"error": {"message": "Insufficient credits"}}),
        (429, {"error": {"code": "GoUsageLimitError", "message": "OpenCode Go weekly usage limit reached"}}),
        (403, {"error": {"type": "usage_limit_exceeded", "message": "Usage limit for deepseek-v4.1-flash"}}),
        (400, {"error": {"message": "当前账户余额不足，请充值"}}),
    ],
)
def test_go_usage_limit_error_detection(status: int, payload: dict[str, Any]) -> None:
    err = server_error(status, payload)
    assert isinstance(err, GoUsageLimitError)
    assert err.kind == "usage_limit"
    assert err.retryable is False


def test_infinite_exponential_backoff_retry_and_no_retry_on_usage_limit() -> None:
    provider = Provider.opencode_deepseek_v41_flash(max_retries=None)
    assert provider.max_retries is None

    # Verify backoff progression caps at max_backoff_seconds (60s)
    delays = [compute_backoff_delay(i, base_seconds=2.0, max_seconds=60.0) for i in range(8)]
    assert delays == [2.0, 4.0, 8.0, 16.0, 32.0, 60.0, 60.0, 60.0]

    # Survive 10 consecutive transient errors (exceeding any old max_retries=4/8 cap!)
    calls = 0
    slept: list[float] = []

    def flaky_transport(_prov: Provider, _sid: str, _body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls <= 10:
            raise ProviderError("transient", f"HTTP 503 upstream failure #{calls}", retryable=True)
        observed["usage"] = {"prompt_tokens": 100, "completion_tokens": 20}
        observed["done"] = True
        observed["finish"] = "stop"
        return {"role": "assistant", "content": "recovered after 10 transient failures"}

    observed: dict[str, Any] = {}
    msg = send_with_retry(provider, "sess-1", "{}", observed, transport=flaky_transport, wait=slept.append)
    assert msg["content"] == "recovered after 10 transient failures"
    assert calls == 11
    assert slept == [2.0, 4.0, 8.0, 16.0, 32.0, 60.0, 60.0, 60.0, 60.0, 60.0]

    # GoUsageLimitError MUST abort immediately with zero retries
    usage_calls = 0
    usage_slept: list[float] = []

    def usage_limit_transport(_prov: Provider, _sid: str, _body: str, _obs: dict[str, Any]) -> dict[str, Any]:
        nonlocal usage_calls
        usage_calls += 1
        raise GoUsageLimitError("HTTP 429 GoUsageLimitError: OpenCode Go usage limit exceeded")

    with pytest.raises(GoUsageLimitError):
        send_with_retry(provider, "sess-1", "{}", {}, transport=usage_limit_transport, wait=usage_slept.append)
    assert usage_calls == 1
    assert usage_slept == []


# ---------------------------------------------------------------------------
# host_archive: schema contracts, compaction accounting, Operator Sovereignty
# ---------------------------------------------------------------------------


def test_session_sqlite_schema_matches_contracts_and_operator_sovereignty(tmp_path: Path) -> None:
    session_dir = tmp_path / "sess"
    with archive(session_dir) as db:
        # 1. Verify exact RUNNER_REQUIRED_TABLES["session"] compliance
        for tbl, req_cols in RUNNER_REQUIRED_TABLES["session"].items():
            actual_cols = {str(r[1]) for r in db.execute(f"PRAGMA table_info({tbl})").fetchall()}
            assert req_cols.issubset(actual_cols), f"{tbl} missing {req_cols - actual_cols}"

        # 2. Record both a regular turn attempt and a compaction attempt
        body = encode({"model": "deepseek-v4.1-flash", "messages": [{"role": "user", "content": "hi"}]})
        with db:
            a1, _ = start_attempt(db, "log-1", body, {"provider": "opencode"}, purpose="turn")
            finish_attempt(
                db,
                a1,
                1.25,
                "ok",
                {"http_status": 200, "usage": {"prompt_tokens": 1000, "completion_tokens": 200, "cached_tokens": 300}},
                response={"role": "assistant", "content": "ok"},
            )
            a2, _ = start_attempt(db, "compact-1", body, {"provider": "opencode"}, purpose="compaction")
            finish_attempt(
                db,
                a2,
                0.75,
                "ok",
                {"http_status": 200, "usage": {"prompt_tokens": 4000, "completion_tokens": 500, "cached_tokens": 1000}},
                response={"role": "assistant", "content": "summary"},
            )
            # Leave one in_flight attempt to test integrity warning
            start_attempt(db, "log-2", body, {"provider": "opencode"}, purpose="turn")

        summary = summarize_session_usage(db)
        assert summary.retained_input_tokens == 1000
        assert summary.retained_output_tokens == 200
        assert summary.retained_cached_tokens == 300
        assert summary.compaction_input_tokens == 4000
        assert summary.compaction_output_tokens == 500
        assert summary.compaction_tokens == 4500
        assert summary.compaction_attempts == 1
        assert summary.total_tokens == 5700

        # 3. Operator Sovereignty: drift checks emit IntegrityWarning and NEVER raise
        warnings = check_session_integrity(
            db,
            saved_state={
                "workspace": {"container_id": "old_c"},
                "provider": {"model": "old_m"},
                "git_commit_short": "1111111",
            },
            expected_workspace={"container_id": "new_c"},
            expected_provider={"model": "new_m"},
            expected_git_commit="2222222",
        )
        codes = {w.code for w in warnings}
        assert "orphaned_in_flight_attempts" in codes
        assert "workspace_identity_drift" in codes
        assert "git_commit_drift" in codes
        assert "provider_config_drift" in codes

        # Verify warnings were persisted to events table
        ev_rows = db.execute("SELECT kind, detail FROM events WHERE kind='integrity_warning'").fetchall()
        assert len(ev_rows) == len(warnings)

    # Verify session.sqlite3 is readable by an external read-only connection (like swe-watch)
    ro = sqlite3.connect(f"{(session_dir / 'session.sqlite3').as_uri()}?mode=ro", uri=True)
    try:
        cnt = ro.execute("SELECT COUNT(*) FROM attempts WHERE purpose='compaction'").fetchone()[0]
        assert cnt == 1
    finally:
        ro.close()
