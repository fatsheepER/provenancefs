"""Unit tests for Responses API Tier 2 tail sanitization and `encrypted_content` token estimation."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

import pf_runner.host_archive as host_archive
from pf_runner.compaction import (
    compact_tier2,
    estimate_messages_tokens,
    select_raw_tail,
)
from pf_runner.host_archive import (
    archive,
    encode,
    estimate_body_tokens,
    finish_attempt,
    start_attempt,
    summarize_session_usage,
)
from pf_runner.host_provider import TOOLS, Provider


def _make_tool_call(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def _make_responses_assistant_turn(
    *,
    idx: int,
    text: str,
    call_id: str,
    tool_name: str,
    tool_args: dict[str, Any],
    encrypted_blob: str,
) -> dict[str, Any]:
    args_json = json.dumps(tool_args)
    return {
        "role": "assistant",
        "content": text,
        "tool_calls": [_make_tool_call(call_id, tool_name, tool_args)],
        "responses_output": [
            {
                "type": "reasoning",
                "id": f"rs_{idx:03d}",
                "encrypted_content": encrypted_blob,
                "summary": [{"type": "summary_text", "text": f"Reasoning step {idx}"}],
            },
            {
                "type": "message",
                "id": f"msg_{idx:03d}",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text}],
            },
            {
                "type": "function_call",
                "id": f"fc_{idx:03d}",
                "status": "completed",
                "call_id": call_id,
                "name": tool_name,
                "arguments": args_json,
            },
        ],
    }


def _five_section_summary() -> str:
    return (
        "## 当前目标与子单\n- Complete Responses API compaction validation\n\n"
        "## 已完成改动与产物\n- Updated solver module\n\n"
        "## 已验证通过与失败项\n- Unit checks passed\n\n"
        "## 已排除的死胡同与约束\n- Do not resend orphaned server item IDs\n\n"
        "## 未决问题与下一步\n- Run final verification\n"
    )


# ---------------------------------------------------------------------------
# 1. Tier 2 tail sanitization (`select_raw_tail` / `compact_tier2`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("portable", [False, True])
def test_select_raw_tail_strips_responses_output_in_both_portable_modes(portable: bool) -> None:
    enc_blob = "gAAAAAB" + ("A" * 200_000)
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "Inspect workspace"},
        _make_responses_assistant_turn(
            idx=1,
            text="Running unit tests now.",
            call_id="call_resp_1",
            tool_name="bash",
            tool_args={"command": "pytest -q"},
            encrypted_blob=enc_blob,
        ),
        {
            "role": "tool",
            "tool_call_id": "call_resp_1",
            "content": encode({"exit_code": 0, "output": "3 passed"}),
        },
        {
            "role": "assistant",
            "content": "Final check with chat reasoning field.",
            "reasoning_content": "Internal deepseek chain of thought.",
            "reasoning": "Summary reasoning text.",
            "responses_output": [
                {"type": "reasoning", "id": "rs_002", "encrypted_content": enc_blob},
                {
                    "type": "message",
                    "id": "msg_002",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Final check with chat reasoning field."}],
                },
            ],
        },
    ]
    snapshot = copy.deepcopy(msgs)

    tail, tail_tokens = select_raw_tail(msgs, tail_tokens=4_000, portable=portable)

    # Original messages are never mutated.
    assert msgs == snapshot
    assert len(tail) == 4  # user + assistant(call_1) + tool(call_1) + assistant(final)
    assert tail_tokens < 1_000  # 400KB of encrypted_content did NOT inflate tail token count.

    assistant_msgs = [m for m in tail if m.get("role") == "assistant"]
    assert len(assistant_msgs) == 2
    for am in assistant_msgs:
        assert "responses_output" not in am

    # Tool-calling assistant message retains content & tool_calls intact.
    assert assistant_msgs[0]["content"] == "Running unit tests now."
    assert assistant_msgs[0]["tool_calls"] == [_make_tool_call("call_resp_1", "bash", {"command": "pytest -q"})]

    # Non-Responses reasoning fields stay when portable=False and are stripped when portable=True.
    assert assistant_msgs[1]["content"] == "Final check with chat reasoning field."
    if portable:
        assert "reasoning_content" not in assistant_msgs[1]
        assert "reasoning" not in assistant_msgs[1]
    else:
        assert assistant_msgs[1]["reasoning_content"] == "Internal deepseek chain of thought."
        assert assistant_msgs[1]["reasoning"] == "Summary reasoning text."


@pytest.mark.parametrize("portable", [False, True])
def test_compact_tier2_responses_emits_stateless_id_free_wire_input(tmp_path: Path, portable: bool) -> None:
    provider = Provider.openai_gpt_62_sol()
    enc_blob = "gAAAAAB" + ("Z" * 180_000)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "SYSTEM_INSTRUCTIONS"},
        {"role": "user", "content": "Solve the physics simulation task."},
    ]
    for idx in range(1, 5):
        cid = f"call_step_{idx}"
        messages.append(
            _make_responses_assistant_turn(
                idx=idx,
                text=f"Executing step {idx}.",
                call_id=cid,
                tool_name="read_file",
                tool_args={"path": f"src/step_{idx}.py"},
                encrypted_blob=enc_blob,
            )
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": cid,
                "content": encode({"path": f"src/step_{idx}.py", "output": f"STEP_{idx}_CONTENT " + ("x" * 1_200)}),
            }
        )

    def mock_transport(_prov: Provider, _sid: str, _body: str, observed: dict[str, Any]) -> dict[str, Any]:
        observed["http_status"] = 200
        observed["done"] = True
        observed["finish"] = "stop"
        observed["usage"] = {"input_tokens": 1_500, "output_tokens": 120}
        return {"role": "assistant", "content": _five_section_summary()}

    with archive(tmp_path / f"sess-portable-{portable}") as db:
        res = compact_tier2(
            messages,
            provider,
            session_id="sess-responses-compact",
            db=db,
            snapshot_callback=lambda: "[Arm: pf]\n### pf status\nsession: w1",
            tail_tokens=2_000,
            transport=mock_transport,
            portable=portable,
        )

    assert res.kept_tail_messages >= 2
    tail_assistants = [m for m in res.messages[2:] if m.get("role") == "assistant"]
    assert tail_assistants
    for am in tail_assistants:
        assert "responses_output" not in am
        assert am["content"].startswith("Executing step ")
        assert len(am["tool_calls"]) == 1

    # Re-encode rebuilt messages through Provider.openai_gpt_62_sol().body(...)
    wire_payload = provider.body(res.messages, TOOLS)
    wire_items = wire_payload["input"]
    wire_items_json = encode(wire_items)

    # No server-issued IDs, reasoning items, or encrypted blobs leak into the post-compaction request.
    assert "rs_" not in wire_items_json
    assert "fc_" not in wire_items_json
    assert "msg_" not in wire_items_json
    assert "encrypted_content" not in wire_items_json
    for item in wire_items:
        assert item.get("type") != "reasoning"
        assert "id" not in item
        assert "status" not in item

    # Assistant text, function_call, and function_call_output items are clean and paired.
    fn_calls = [item for item in wire_items if item.get("type") == "function_call"]
    fn_outputs = [item for item in wire_items if item.get("type") == "function_call_output"]
    assistant_text_items = [item for item in wire_items if item.get("role") == "assistant"]

    assert len(fn_calls) == len(tail_assistants)
    assert len(fn_outputs) == len(fn_calls)
    assert len(assistant_text_items) == len(tail_assistants)
    assert [c["call_id"] for c in fn_calls] == [o["call_id"] for o in fn_outputs]
    for call_item in fn_calls:
        assert set(call_item.keys()) == {"type", "call_id", "name", "arguments"}
    for text_item in assistant_text_items:
        assert set(text_item.keys()) == {"role", "content"}


def test_estimate_messages_tokens_strips_encrypted_content_without_mutation() -> None:
    enc_blob = "E" * 400_000
    msg_with_enc = _make_responses_assistant_turn(
        idx=1,
        text="Inspecting file.",
        call_id="call_est_1",
        tool_name="read_file",
        tool_args={"path": "main.py"},
        encrypted_blob=enc_blob,
    )
    msg_without_enc = copy.deepcopy(msg_with_enc)
    del msg_without_enc["responses_output"][0]["encrypted_content"]

    before = copy.deepcopy(msg_with_enc)
    est_with = estimate_messages_tokens([{"role": "system", "content": "SYS"}, msg_with_enc])
    est_without = estimate_messages_tokens([{"role": "system", "content": "SYS"}, msg_without_enc])

    assert est_with == est_without
    assert est_with < 500
    assert msg_with_enc == before  # Original message untouched.


# ---------------------------------------------------------------------------
# 2. `host_archive` token estimation stripping opaque `encrypted_content`
# ---------------------------------------------------------------------------


def _build_responses_body_pair(
    provider: Provider,
    *,
    blob_bytes: int = 300_000,
    max_output_tokens: int = 1_024,
) -> tuple[str, str]:
    """Return `(plain_body, enc_body)` differing ONLY by multi-hundred-KB `encrypted_content` blobs."""
    msgs_enc: list[dict[str, Any]] = [
        {"role": "system", "content": "SYS_PROMPT"},
        {"role": "user", "content": "Solve differential equation accurately."},
        _make_responses_assistant_turn(
            idx=1,
            text="Step 1 check",
            call_id="call_a",
            tool_name="bash",
            tool_args={"command": "python3 solve.py"},
            encrypted_blob="A" * blob_bytes,
        ),
        {"role": "tool", "tool_call_id": "call_a", "content": encode({"exit_code": 0, "output": "ok-1"})},
        _make_responses_assistant_turn(
            idx=2,
            text="Step 2 check",
            call_id="call_b",
            tool_name="read_file",
            tool_args={"path": "solve.py"},
            encrypted_blob="B" * blob_bytes,
        ),
        {"role": "tool", "tool_call_id": "call_b", "content": encode({"path": "solve.py", "output": "print(42)"})},
    ]
    msgs_plain = copy.deepcopy(msgs_enc)
    for m in msgs_plain:
        if isinstance(m.get("responses_output"), list):
            for item in m["responses_output"]:
                if isinstance(item, dict):
                    item.pop("encrypted_content", None)

    plain_body = encode(provider.body(msgs_plain, TOOLS, max_output_tokens=max_output_tokens))
    enc_body = encode(provider.body(msgs_enc, TOOLS, max_output_tokens=max_output_tokens))
    return plain_body, enc_body


def test_estimate_body_tokens_strips_encrypted_content_and_keeps_compat() -> None:
    provider = Provider.openai_gpt_62_sol()
    plain_body, enc_body = _build_responses_body_pair(provider, blob_bytes=300_000)

    raw_unstripped_est = (len(enc_body.encode("utf-8")) + 3) // 4
    plain_est = estimate_body_tokens(plain_body)
    enc_est = estimate_body_tokens(enc_body)

    assert raw_unstripped_est > 150_000
    assert plain_est < 5_000
    assert enc_est == plain_est

    # Passing pre-parsed dict matches single-arg call and does NOT mutate `parsed`.
    parsed_enc = json.loads(enc_body)
    parsed_snapshot = copy.deepcopy(parsed_enc)
    assert estimate_body_tokens(enc_body, parsed=parsed_enc) == plain_est
    assert parsed_enc == parsed_snapshot

    # Edge cases: empty string, invalid JSON, and Chat Completions body mentioning "encrypted_content" in text.
    assert estimate_body_tokens("") == 0
    bad_json = 'not-json "encrypted_content": "' + ("X" * 100) + '"'
    assert estimate_body_tokens(bad_json) == (len(bad_json.encode("utf-8")) + 3) // 4

    chat_body = encode(
        {
            "model": "deepseek-v4.1-flash",
            "messages": [{"role": "user", "content": 'Inspect "encrypted_content" handling in logs.'}],
        }
    )
    assert estimate_body_tokens(chat_body) == (len(chat_body.encode("utf-8")) + 3) // 4


def test_archive_attempt_and_summary_ignore_encrypted_content_inflation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = Provider.openai_gpt_62_sol()
    max_out = 1_024
    plain_body, enc_body = _build_responses_body_pair(provider, blob_bytes=300_000, max_output_tokens=max_out)
    expected_in = estimate_body_tokens(plain_body)
    assert expected_in < 5_000

    # Verify start_attempt parses JSON only once (passes `parsed=parsed` into estimate_body_tokens).
    real_loads = json.loads
    loads_calls = 0

    def counting_loads(s: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal loads_calls
        loads_calls += 1
        return real_loads(s, *args, **kwargs)

    with archive(tmp_path / "sess_enc") as db:
        monkeypatch.setattr(host_archive.json, "loads", counting_loads)
        with db:
            a1, bh1 = start_attempt(db, "log-stall", enc_body, provider.identity, now=100.0, purpose="turn")
        monkeypatch.setattr(host_archive.json, "loads", real_loads)

        assert loads_calls == 1

        # 1. Initial in_flight charge_for_fuse uses stripped input estimate + max_output_tokens.
        in_flight_row = db.execute("SELECT charge_for_fuse, body_hash FROM attempts WHERE id = ?", (a1,)).fetchone()
        assert in_flight_row["charge_for_fuse"] == expected_in + max_out

        # Lossless body storage still retains the full original request JSON verbatim.
        stored_body = db.execute("SELECT json FROM bodies WHERE hash = ?", (bh1,)).fetchone()["json"]
        assert stored_body == enc_body

        # 2. HTTP 200 stalled/transient without upstream usage -> estimated input_tokens & fuse charge are NOT inflated.
        with db:
            u1 = finish_attempt(
                db,
                a1,
                25.0,
                "transient",
                {
                    "http_status": 200,
                    "stream_stats": {"partial_content_chars": 80, "partial_reasoning_chars": 40},
                },
                error="stream stalled",
            )

        expected_out_1 = (80 + 40 + 3) // 4  # 30
        assert u1.input_tokens == expected_in
        assert u1.output_tokens == expected_out_1
        row1 = db.execute(
            "SELECT status, usage_estimated, input_tokens, output_tokens, charge_for_fuse, observed "
            "FROM attempts WHERE id = ?",
            (a1,),
        ).fetchone()
        assert row1["status"] == "transient"
        assert row1["usage_estimated"] == 1
        assert row1["input_tokens"] == expected_in
        assert row1["output_tokens"] == expected_out_1
        assert row1["charge_for_fuse"] == expected_in + expected_out_1
        obs1 = json.loads(row1["observed"])
        assert obs1["estimated_usage"]["input_tokens"] == expected_in
        assert obs1["estimated_usage"]["output_tokens"] == expected_out_1

        # 3. HTTP 200 interrupted without upstream usage (with partial tool_call response).
        with db:
            a2, _ = start_attempt(db, "log-cancel", enc_body, provider.identity, now=130.0, purpose="turn")
            u2 = finish_attempt(
                db,
                a2,
                10.0,
                "interrupted",
                {"http_status": 200},
                response={"role": "assistant", "content": "partial text"},
                error="operator stop",
            )

        expected_out_2 = (len(b"partial text") + 3) // 4
        assert u2.input_tokens == expected_in
        assert u2.output_tokens == expected_out_2
        row2 = db.execute(
            "SELECT usage_estimated, input_tokens, output_tokens, charge_for_fuse FROM attempts WHERE id = ?",
            (a2,),
        ).fetchone()
        assert row2["usage_estimated"] == 1
        assert row2["input_tokens"] == expected_in
        assert row2["output_tokens"] == expected_out_2
        assert row2["charge_for_fuse"] == expected_in + expected_out_2

        # 4. Legacy row fallback in summarize_session_usage() (usage=NULL, input_tokens=NULL, output_tokens=NULL).
        with db:
            a3, _ = start_attempt(db, "log-legacy", enc_body, provider.identity, now=150.0, purpose="turn")
            db.execute(
                """
                UPDATE attempts
                SET status = 'interrupted',
                    latency_s = 8.0,
                    observed = ?,
                    response = NULL,
                    usage = NULL,
                    input_tokens = NULL,
                    output_tokens = NULL,
                    charge_for_fuse = 0
                WHERE id = ?
                """,
                (encode({"http_status": 200}), a3),
            )

        # 5. Summary totals reflect stripped input tokens across all three attempts without 600KB blob inflation.
        summary = summarize_session_usage(db)
        expected_waste = (expected_in + expected_out_1) + (expected_in + expected_out_2) + expected_in
        expected_fuse = (expected_in + expected_out_1) + (expected_in + expected_out_2)
        assert summary.failed_attempts == 3
        assert summary.waste_tokens == expected_waste
        assert summary.total_tokens == expected_waste
        assert summary.total_fuse_charge == expected_fuse
        assert summary.waste_tokens < 20_000
        assert summary.total_fuse_charge < 20_000
