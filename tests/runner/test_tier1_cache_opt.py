"""Focused unit and integration tests for WP-B Tier 1 cache-friendly optimization and bug fixes."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from pf_runner.compaction import (
    DEFAULT_TIER1_FOLD_MIN_SAVINGS_RATIO,
    compact_tier1,
    estimate_messages_tokens,
    estimate_tier1_foldable_chars,
    estimate_tier1_foldable_savings,
    should_run_tier1_fold,
)
from pf_runner.host_archive import archive, encode
from pf_runner.host_loop import run_session
from pf_runner.host_provider import Provider


def _make_tool_call(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def _five_section_summary(tag: str = "tier2") -> str:
    return (
        f"## 当前目标与子单\n- {tag} target\n\n"
        "## 已完成改动与产物\n- updated module\n\n"
        "## 已验证通过与失败项\n- tests ok\n\n"
        "## 已排除的死胡同与约束\n- none\n\n"
        "## 未决问题与下一步\n- finish\n"
    )


# ---------------------------------------------------------------------------
# 1. `_strip_encrypted_for_estimate` Responses API non-double-counting
# ---------------------------------------------------------------------------


def test_estimate_messages_tokens_does_not_double_count_responses_assistant_turn() -> None:
    visible_text = "Analyzing test failure across multiple modules. " * 30
    tool_args = {"command": "pytest -q " + " ".join(f"tests/test_mod_{i}.py" for i in range(40))}
    tool_args_json = json.dumps(tool_args)
    reasoning_text = "Step-by-step chain of thought summary. " * 25

    stripped_output_items = [
        {
            "type": "reasoning",
            "id": "rs_001",
            "summary": [{"type": "summary_text", "text": "Checked modules"}],
        },
        {
            "type": "message",
            "id": "msg_001",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": visible_text}],
        },
        {
            "type": "function_call",
            "id": "fc_001",
            "call_id": "call_resp_1",
            "name": "bash",
            "arguments": tool_args_json,
        },
    ]
    full_output_items = copy.deepcopy(stripped_output_items)
    full_output_items[0]["encrypted_content"] = "E" * 200_000

    responses_assistant_msg: dict[str, Any] = {
        "role": "assistant",
        "content": visible_text,
        "reasoning": reasoning_text,
        "reasoning_content": reasoning_text,
        "tool_calls": [_make_tool_call("call_resp_1", "bash", tool_args)],
        "responses_output": full_output_items,
    }
    responses_only_msg: dict[str, Any] = {
        "role": "assistant",
        "responses_output": stripped_output_items,
    }

    before = copy.deepcopy(responses_assistant_msg)
    est_full = estimate_messages_tokens([responses_assistant_msg])
    est_only = estimate_messages_tokens([responses_only_msg])

    # Must equal the wire-equivalent responses_output-only estimate (no double-counting).
    assert est_full == est_only
    # Original message must remain untouched.
    assert responses_assistant_msg == before

    # Naive encoding keeping content + tool_calls + reasoning + responses_output would inflate significantly.
    naive_duplicate = copy.deepcopy(responses_assistant_msg)
    del naive_duplicate["responses_output"][0]["encrypted_content"]
    naive_est = (len(encode([naive_duplicate]).encode("utf-8")) + 3) // 4
    assert naive_est > int(est_full * 1.5)

    # Non-Responses assistant messages (Chat Completions) continue to count content, tool_calls, and reasoning_content.
    chat_msg = {
        "role": "assistant",
        "content": visible_text,
        "reasoning_content": reasoning_text,
        "tool_calls": [_make_tool_call("call_cc_1", "bash", tool_args)],
    }
    chat_est = estimate_messages_tokens([chat_msg])
    chat_expected = (len(encode([chat_msg]).encode("utf-8")) + 3) // 4
    assert chat_est == chat_expected


# ---------------------------------------------------------------------------
# 2. Net savings measurement & 25% ratio threshold boundary
# ---------------------------------------------------------------------------


def test_net_savings_vs_raw_chars_gating_and_ratio_boundary() -> None:
    assert DEFAULT_TIER1_FOLD_MIN_SAVINGS_RATIO == 0.25

    # Case A: An older tool message >= fold_min_chars whose folded payload is NOT strictly shorter
    # must be excluded from estimate_tier1_foldable_savings (while backward-compat chars still sees raw).
    non_shrinking_msgs = [
        {"role": "system", "content": "sys"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_make_tool_call("c_ns", "bash", {"command": "x" * 240})],
        },
        {
            "role": "tool",
            "tool_call_id": "c_ns",
            "content": encode({"exit_code": 1, "error": "E" * 220, "output": "O" * 350}),
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_make_tool_call("c_keep", "bash", {"command": "echo ok"})],
        },
        {
            "role": "tool",
            "tool_call_id": "c_keep",
            "content": encode({"exit_code": 0, "output": "ok"}),
        },
    ]
    raw_len_ns = len(non_shrinking_msgs[2]["content"])
    assert raw_len_ns >= 600
    compat_cnt, compat_raw = estimate_tier1_foldable_chars(
        non_shrinking_msgs, fold_min_chars=600, keep_recent_tools=1
    )
    assert compat_cnt == 1 and compat_raw == raw_len_ns
    sav_cnt, sav_raw, sav_net = estimate_tier1_foldable_savings(
        non_shrinking_msgs, fold_min_chars=600, keep_recent_tools=1
    )
    assert (sav_cnt, sav_raw, sav_net) == (0, 0, 0)
    assert not should_run_tier1_fold(
        non_shrinking_msgs,
        estimated_prompt_tokens=50_000,
        trigger_tokens=1_000,
        min_batch_chars=0,
        fold_min_chars=600,
        keep_recent_tools=1,
        min_savings_ratio=0.0,
    )

    # Case B: Multiple medium tool outputs where raw_chars >= min_batch_chars but net_chars_saved < min_batch_chars.
    msgs_medium: list[dict[str, Any]] = [{"role": "system", "content": "sys"}]
    for i in range(6):
        msgs_medium.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [_make_tool_call(f"m{i}", "bash", {"command": f"cmd_{i}"})],
            }
        )
        msgs_medium.append(
            {
                "role": "tool",
                "tool_call_id": f"m{i}",
                "content": encode({"exit_code": 0, "output": f"START_{i}_" + ("M" * 950) + f"_END_{i}"}),
            }
        )

    cnt, raw_chars, net_saved = estimate_tier1_foldable_savings(
        msgs_medium, fold_min_chars=800, keep_recent_tools=1
    )
    assert cnt == 5
    assert raw_chars > 4_800
    assert 0 < net_saved < raw_chars - 2_000

    # Set min_batch_chars strictly between net_saved and raw_chars: must NOT fold!
    mid_batch = net_saved + 100
    assert mid_batch < raw_chars
    assert not should_run_tier1_fold(
        msgs_medium,
        estimated_prompt_tokens=10_000,
        trigger_tokens=1_000,
        min_batch_chars=mid_batch,
        fold_min_chars=800,
        keep_recent_tools=1,
        min_savings_ratio=0.0,
    )
    gated = compact_tier1(
        msgs_medium,
        fold_min_chars=800,
        keep_recent_tools=1,
        min_batch_chars=mid_batch,
    )
    assert gated.folded_count == 0

    # Case C: Exact 25% ratio threshold boundary.
    tokens_saved = (net_saved + 3) // 4
    exact_prompt_for_25pct = tokens_saved * 4  # int(exact_prompt * 0.25) == tokens_saved
    too_large_prompt = (tokens_saved + 1) * 4  # int(too_large * 0.25) == tokens_saved + 1

    assert should_run_tier1_fold(
        msgs_medium,
        estimated_prompt_tokens=exact_prompt_for_25pct,
        trigger_tokens=100,
        min_batch_chars=net_saved,
        fold_min_chars=800,
        keep_recent_tools=1,
        min_savings_ratio=0.25,
    )
    assert not should_run_tier1_fold(
        msgs_medium,
        estimated_prompt_tokens=too_large_prompt,
        trigger_tokens=100,
        min_batch_chars=net_saved,
        fold_min_chars=800,
        keep_recent_tools=1,
        min_savings_ratio=0.25,
    )
    # Disabling ratio gate allows folding at too_large_prompt.
    assert should_run_tier1_fold(
        msgs_medium,
        estimated_prompt_tokens=too_large_prompt,
        trigger_tokens=100,
        min_batch_chars=net_saved,
        fold_min_chars=800,
        keep_recent_tools=1,
        min_savings_ratio=0.0,
    )
    # Trigger floor still blocks even when ratio >= 25%.
    assert not should_run_tier1_fold(
        msgs_medium,
        estimated_prompt_tokens=exact_prompt_for_25pct,
        trigger_tokens=exact_prompt_for_25pct + 1,
        min_batch_chars=net_saved,
        fold_min_chars=800,
        keep_recent_tools=1,
        min_savings_ratio=0.25,
    )


# ---------------------------------------------------------------------------
# 3. `compact_tier1` JSON truncation corruption bug fix
# ---------------------------------------------------------------------------


def test_compact_tier1_preserves_valid_json_when_escaping_pushes_over_max_tool_chars() -> None:
    max_chars = 1_000
    # Text field itself is <= max_chars (900 chars), but JSON escaping (\n -> \\n, " -> \")
    # plus wrapper keys pushes encoded JSON strictly above max_tool_chars.
    escaped_body = ('"line"\n' * 128)[:900]
    assert len(escaped_body) <= max_chars
    payload_dict = {
        "exit_code": 0,
        "path": "src/example.py",
        "tier1_truncated": True,
        "output": escaped_body,
    }
    raw_json = encode(payload_dict)
    assert len(raw_json) > max_chars

    # Also include a dict whose output is max_chars + 2 so truncate_tool_result sets did_trunc=True
    # and adds "tier1_truncated":true, potentially keeping encoded length >= orig_len.
    barely_over_dict = {"exit_code": 0, "output": "A" * (max_chars + 2)}
    barely_over_json = encode(barely_over_dict)
    assert len(barely_over_json) > max_chars

    # And include a plain non-JSON oversized string that SHOULD still be head/tail truncated.
    plain_raw = "RAW_HEAD " + ("Z" * (max_chars + 500)) + " RAW_TAIL"

    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "assistant", "content": "", "tool_calls": [_make_tool_call("j1", "bash", {"command": "a"})]},
        {"role": "tool", "tool_call_id": "j1", "content": raw_json},
        {"role": "assistant", "content": "", "tool_calls": [_make_tool_call("j2", "bash", {"command": "b"})]},
        {"role": "tool", "tool_call_id": "j2", "content": barely_over_json},
        {"role": "assistant", "content": "", "tool_calls": [_make_tool_call("j3", "bash", {"command": "c"})]},
        {"role": "tool", "tool_call_id": "j3", "content": plain_raw},
    ]

    res = compact_tier1(msgs, max_tool_chars=max_chars, keep_recent_tools=4)
    # j1: untouched valid JSON
    assert res.messages[2]["content"] == raw_json
    assert json.loads(res.messages[2]["content"]) == payload_dict
    # j2: valid JSON (never corrupted by raw-string truncate_head_tail)
    parsed_j2 = json.loads(res.messages[4]["content"])
    assert isinstance(parsed_j2, dict)
    assert parsed_j2["exit_code"] == 0
    # j3: plain string was truncated
    assert res.truncated_count == 1
    assert "[truncated " in res.messages[6]["content"]
    assert len(res.messages[6]["content"]) < len(plain_raw)


# ---------------------------------------------------------------------------
# 4. Monotonic Frontier protection in `compact_tier1`
# ---------------------------------------------------------------------------


def test_compact_tier1_frontier_protects_prefix_from_both_folding_and_truncation() -> None:
    msgs = [
        {"role": "system", "content": "sys"},
        # Index 1-2: older bulky tool message (would normally be folded)
        {"role": "assistant", "content": "", "tool_calls": [_make_tool_call("p1", "bash", {"command": "old1"})]},
        {"role": "tool", "tool_call_id": "p1", "content": encode({"exit_code": 0, "output": "P1_" + ("A" * 3_000)})},
        # Index 3-4: oversized tool message (would normally be truncated or folded)
        {"role": "assistant", "content": "", "tool_calls": [_make_tool_call("p2", "bash", {"command": "old2"})]},
        {"role": "tool", "tool_call_id": "p2", "content": "RAW_OVERSIZED_" + ("B" * 5_000)},
        # Frontier = 5: everything >= 5 is mutable
        {"role": "assistant", "content": "", "tool_calls": [_make_tool_call("n1", "bash", {"command": "new1"})]},
        {"role": "tool", "tool_call_id": "n1", "content": encode({"exit_code": 0, "output": "N1_" + ("C" * 3_000)})},
        {"role": "assistant", "content": "", "tool_calls": [_make_tool_call("n2", "bash", {"command": "new2"})]},
        {"role": "tool", "tool_call_id": "n2", "content": encode({"exit_code": 0, "output": "N2_" + ("D" * 4_000)})},
    ]
    frontier = 5

    # Read-only helpers respect min_msg_index
    cnt_chars, _ = estimate_tier1_foldable_chars(msgs, fold_min_chars=500, keep_recent_tools=1, min_msg_index=frontier)
    cnt_sav, _, net_sav = estimate_tier1_foldable_savings(
        msgs, fold_min_chars=500, keep_recent_tools=1, min_msg_index=frontier
    )
    assert cnt_chars == 1
    assert cnt_sav == 1
    assert net_sav > 2_000

    res = compact_tier1(
        msgs,
        max_tool_chars=1_000,
        fold_min_chars=500,
        keep_recent_tools=1,
        min_msg_index=frontier,
    )
    # Prefix before frontier is 100% byte-identical (neither folded nor truncated)
    assert res.messages[:frontier] == msgs[:frontier]
    # Post-frontier older tool n1 (idx 6) is folded; recent n2 (idx 8) is truncated
    assert res.folded_count == 1
    assert res.truncated_count == 1
    assert json.loads(res.messages[6]["content"])["folded_tier1"] is True
    assert json.loads(res.messages[8]["content"])["tier1_truncated"] is True


# ---------------------------------------------------------------------------
# 5. Monotonic Frontier end-to-end in `run_session` (advance, resume, Tier 2 & reasoning resets)
# ---------------------------------------------------------------------------


def test_run_session_monotonic_frontier_advances_persists_across_resume_and_resets(tmp_path: Path) -> None:
    class _StubWS:
        identity = {"kind": "stub_frontier", "workdir": "/app"}

        def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
            cmd = str(arguments.get("command") or name)
            return {"exit_code": 0, "output": f"{cmd}_HEAD\n" + ("X" * 3_200) + f"\n{cmd}_TAIL"}

    ws = _StubWS()
    provider = Provider.opencode_deepseek_v41_flash(compact_threshold_tokens=200_000)

    seen_wire_msgs: list[list[dict[str, Any]]] = []
    turn = 0

    def transport_part1(_prov: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal turn
        parsed = json.loads(body)
        seen_wire_msgs.append(parsed["messages"])
        turn += 1
        observed["http_status"] = 200
        observed["done"] = True
        observed["finish"] = "tool_calls"
        # Small prompt_tokens (~3,000) so 25% threshold is 750 tokens (~3,000 chars);
        # 2 foldable tools save ~5,200 chars (~1,300 tokens > 25%)!
        observed["usage"] = {"prompt_tokens": 3_000, "completion_tokens": 20}
        return {
            "role": "assistant",
            "content": f"step {turn}",
            "reasoning_content": f"thought {turn}",
            "tool_calls": [_make_tool_call(f"t{turn}", "bash", {"command": f"step_{turn}"})],
        }

    sess_dir = tmp_path / "sess_frontier"
    # Run 4 turns -> pauses after turn 4; fold #1 triggers before turn 4 (after 3 tool outputs with keep_recent_tools=1).
    st1 = run_session(
        sess_dir,
        provider,
        ws,
        task="Test monotonic frontier across resume.",
        transport=transport_part1,
        wait=lambda _s: None,
        compact_threshold_tokens=200_000,
        tier1_max_tool_chars=10_000,
        tier1_fold_min_chars=500,
        tier1_keep_recent_tools=1,
        tier1_fold_trigger_tokens=2_000,
        tier1_fold_min_batch_chars=2_000,
        tier1_fold_min_savings_ratio=0.25,
        stop_after_turns=4,
    )
    assert st1["pause"] == "fork_checkpoint"
    frontier_1 = st1["tier1_fold_frontier"]
    assert frontier_1 > 0
    prefix_at_frontier_1 = copy.deepcopy(st1["messages"][:frontier_1])

    with archive(sess_dir) as db:
        t1_events = [
            json.loads(r["detail"])
            for r in db.execute("SELECT detail FROM events WHERE kind='compaction_tier1' ORDER BY id").fetchall()
        ]
    assert len(t1_events) == 1
    ev1 = t1_events[0]
    assert ev1["mode"] == "batch_fold"
    assert ev1["frontier_msg_index"] == frontier_1
    assert ev1["prompt_tokens_est"] >= 2_000
    assert isinstance(ev1["net_savings_ratio"], float)
    assert ev1["net_savings_ratio"] >= 0.25

    # Resume session (no task): run 3 more tool turns to trigger fold #2 and finish.
    def transport_part2(_prov: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal turn
        parsed = json.loads(body)
        msgs = parsed["messages"]
        # Prefix before frontier_1 must NEVER mutate on resume or during fold #2!
        assert msgs[:frontier_1] == prefix_at_frontier_1
        seen_wire_msgs.append(msgs)
        turn += 1
        observed["http_status"] = 200
        observed["done"] = True
        if turn <= 7:
            observed["finish"] = "tool_calls"
            observed["usage"] = {"prompt_tokens": 3_000, "completion_tokens": 20}
            return {
                "role": "assistant",
                "content": f"step {turn}",
                "reasoning_content": f"thought {turn}",
                "tool_calls": [_make_tool_call(f"t{turn}", "bash", {"command": f"step_{turn}"})],
            }
        observed["finish"] = "stop"
        observed["usage"] = {"prompt_tokens": 3_000, "completion_tokens": 20}
        return {"role": "assistant", "content": "DONE_FRONTIER"}

    st2 = run_session(
        sess_dir,
        provider,
        ws,
        task=None,
        transport=transport_part2,
        wait=lambda _s: None,
        compact_threshold_tokens=200_000,
        tier1_max_tool_chars=10_000,
        tier1_fold_min_chars=500,
        tier1_keep_recent_tools=1,
        tier1_fold_trigger_tokens=2_000,
        tier1_fold_min_batch_chars=2_000,
        tier1_fold_min_savings_ratio=0.25,
    )
    assert st2["phase"] == "complete"
    frontier_2 = st2["tier1_fold_frontier"]
    assert frontier_2 > frontier_1
    assert st2["messages"][:frontier_1] == prefix_at_frontier_1

    # Verify new `task` on chat_completions strips historical reasoning_content AND resets frontier to 0.
    def transport_followup(_prov: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        observed["http_status"] = 200
        observed["done"] = True
        observed["finish"] = "stop"
        observed["usage"] = {"prompt_tokens": 1_000, "completion_tokens": 20}
        return {"role": "assistant", "content": "FOLLOWUP_DONE"}

    st3 = run_session(
        sess_dir,
        provider,
        ws,
        task="Follow-up task that strips chat_completions reasoning.",
        transport=transport_followup,
        wait=lambda _s: None,
        compact_threshold_tokens=200_000,
        tier1_fold_trigger_tokens=999_999,
    )
    assert st3["phase"] == "complete"
    assert st3["tier1_fold_frontier"] == 0

    # Verify legacy checkpoint without `tier1_fold_frontier` key resumes cleanly.
    with archive(sess_dir) as db, db:
        ckpt = json.loads(db.execute("SELECT state FROM checkpoint WHERE id=1").fetchone()["state"])
        ckpt.pop("tier1_fold_frontier", None)
        ckpt["phase"] = "model"
        db.execute("UPDATE checkpoint SET state = ? WHERE id = 1", (encode(ckpt),))

    st_legacy = run_session(
        sess_dir,
        provider,
        ws,
        task=None,
        transport=transport_followup,
        wait=lambda _s: None,
        compact_threshold_tokens=200_000,
        tier1_fold_trigger_tokens=999_999,
    )
    assert st_legacy["phase"] == "complete"


def test_run_session_tier2_compaction_resets_frontier_to_zero(tmp_path: Path) -> None:
    class _StubWS:
        identity = {"kind": "stub_t2_reset", "workdir": "/app"}

        def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
            cmd = str(arguments.get("command") or name)
            return {"exit_code": 0, "output": f"{cmd}_HEAD\n" + ("Y" * 3_200) + f"\n{cmd}_TAIL"}

    ws = _StubWS()
    provider = Provider.opencode_deepseek_v41_flash(compact_threshold_tokens=10_000, compact_tail_tokens=400)
    turn = 0
    saw_tier2 = False

    def transport(_prov: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal turn, saw_tier2
        parsed = json.loads(body)
        observed["http_status"] = 200
        observed["done"] = True
        if "当前目标与子单" in parsed["messages"][0]["content"]:
            saw_tier2 = True
            observed["finish"] = "stop"
            observed["usage"] = {"prompt_tokens": 500, "completion_tokens": 100}
            return {"role": "assistant", "content": _five_section_summary("reset")}
        turn += 1
        if turn <= 3:
            observed["finish"] = "tool_calls"
            observed["usage"] = {"prompt_tokens": 3_000, "completion_tokens": 20}
            return {
                "role": "assistant",
                "content": f"t{turn}",
                "tool_calls": [_make_tool_call(f"c{turn}", "bash", {"command": f"cmd{turn}"})],
            }
        if turn == 4:
            # Turn 4 runs right after Tier 1 batch fold advanced frontier > 0;
            # return high prompt_tokens to trigger Tier 2 before Turn 5.
            observed["finish"] = "tool_calls"
            observed["usage"] = {"prompt_tokens": 15_000, "completion_tokens": 20}
            return {
                "role": "assistant",
                "content": "trigger tier2",
                "tool_calls": [_make_tool_call("c4", "bash", {"command": "cmd4"})],
            }
        observed["finish"] = "stop"
        observed["usage"] = {"prompt_tokens": 1_000, "completion_tokens": 20}
        return {"role": "assistant", "content": "AFTER_TIER2"}

    sess_dir = tmp_path / "sess_t2_reset"
    st = run_session(
        sess_dir,
        provider,
        ws,
        task="Trigger Tier 1 fold then Tier 2 reset.",
        transport=transport,
        wait=lambda _s: None,
        compact_threshold_tokens=10_000,
        compact_tail_tokens=400,
        tier1_max_tool_chars=10_000,
        tier1_fold_min_chars=500,
        tier1_keep_recent_tools=1,
        tier1_fold_trigger_tokens=2_000,
        tier1_fold_min_batch_chars=2_000,
        tier1_fold_min_savings_ratio=0.25,
    )
    assert st["phase"] == "complete"
    assert saw_tier2 is True
    assert st["compaction_tier1_count"] >= 1
    assert st["compaction_tier2_count"] == 1
    # Tier 2 rewrote state["messages"] and must have reset tier1_fold_frontier to 0!
    assert st["tier1_fold_frontier"] == 0
