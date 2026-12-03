"""Unit & integration tests for two-tier compaction and `pf_runner.host_loop`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pf_runner.compaction import (
    COMPACTION_SECTION_TITLES,
    build_git_workspace_snapshot,
    build_pf_workspace_snapshot,
    compact_tier1,
    compact_tier2,
    estimate_messages_tokens,
    select_raw_tail,
)
from pf_runner.contracts import DEFAULT_COMPACT_TAIL_TOKENS, PauseReason
from pf_runner.host_archive import archive, encode, summarize_session_usage
from pf_runner.host_loop import LocalToolWorkspace, run_session
from pf_runner.host_provider import GoUsageLimitError, Provider, ProviderError


def _make_tool_call(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def _five_section_mock_summary(tag: str = "handoff") -> str:
    return (
        f"## 当前目标与子单\n- 完成 {tag} 验证任务\n\n"
        "## 已完成改动与产物\n- 修改 `app.py` 并生成 `out.txt`\n\n"
        "## 已验证通过与失败项\n- `pytest` 通过 3 项，失败 0 项\n\n"
        "## 已排除的死胡同与约束\n- 避免重复全量扫描大文件\n\n"
        "## 未决问题与下一步\n- 提交最终总结\n"
    )


# ---------------------------------------------------------------------------
# Tier 1 Compaction Tests
# ---------------------------------------------------------------------------


def test_tier1_folds_older_bulky_tool_outputs_and_preserves_recent() -> None:
    bulky_out = "HEAD_LINE_ALPHA\n" + ("x" * 2000) + "\nTAIL_LINE_OMEGA"
    recent_out = "RECENT_START\n" + ("y" * 2000) + "\nRECENT_END"
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "do work"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_make_tool_call("c1", "bash", {"command": "pytest -q tests/old"})],
        },
        {
            "role": "tool",
            "tool_call_id": "c1",
            "content": encode({"exit_code": 1, "output": bulky_out, "bytes": len(bulky_out)}),
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_make_tool_call("c2", "read_file", {"path": "src/main.py"})],
        },
        {
            "role": "tool",
            "tool_call_id": "c2",
            "content": encode({"path": "src/main.py", "start_line": 1, "end_line": 80, "output": recent_out}),
        },
    ]

    res = compact_tier1(msgs, keep_recent_tools=1, fold_min_chars=500, max_tool_chars=12_000)
    assert res.folded_count == 1
    assert res.chars_saved > 1000

    # Older tool output (c1) is folded preserving command, exit_code, head & tail
    old_folded = json.loads(res.messages[3]["content"])
    assert old_folded["folded_tier1"] is True
    assert old_folded["tool"] == "bash"
    assert old_folded["command"] == "pytest -q tests/old"
    assert old_folded["exit_code"] == 1
    assert "HEAD_LINE_ALPHA" in old_folded["head"]
    assert "TAIL_LINE_OMEGA" in old_folded["tail"]

    # Recent tool output (c2) is preserved intact
    recent_loaded = json.loads(res.messages[5]["content"])
    assert "folded_tier1" not in recent_loaded
    assert "RECENT_START" in recent_loaded["output"]
    assert "RECENT_END" in recent_loaded["output"]

    # Idempotency: running Tier 1 again folds 0 additional messages
    res2 = compact_tier1(res.messages, keep_recent_tools=1, fold_min_chars=500, max_tool_chars=12_000)
    assert res2.folded_count == 0
    assert res2.truncated_count == 0


# ---------------------------------------------------------------------------
# Tier 2 Compaction: 5 sections, Git vs PF snapshot callbacks, ~16K raw tail
# ---------------------------------------------------------------------------


def test_tier2_compaction_template_git_vs_pf_and_16k_tail(tmp_path: Path) -> None:
    provider = Provider.opencode_deepseek_v41_flash(compact_threshold_tokens=64_000)

    # Build a history exceeding 16K tokens (~30K tokens across 10 tool turns)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "SYSTEM_PROMPT_MARKER"},
        {"role": "user", "content": "Initial task instructions"},
    ]
    for idx in range(1, 11):
        cid = f"call_{idx}"
        messages.append(
            {
                "role": "assistant",
                "content": f"Turn {idx} reasoning.",
                "tool_calls": [_make_tool_call(cid, "bash", {"command": f"echo step-{idx}"})],
            }
        )
        # ~12,000 chars (~3,000 tokens) per turn -> 10 turns ~= 30,000 tokens
        messages.append(
            {
                "role": "tool",
                "tool_call_id": cid,
                "content": encode({"exit_code": 0, "output": f"STEP_{idx}_HEAD " + ("A" * 11_800) + f" STEP_{idx}_TAIL"}),
            }
        )

    def mock_transport(_prov: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        parsed = json.loads(body)
        assert "当前目标与子单" in parsed["messages"][0]["content"]
        observed["http_status"] = 200
        observed["done"] = True
        observed["finish"] = "stop"
        observed["usage"] = {
            "prompt_tokens": 5_400,
            "completion_tokens": 350,
            "prompt_tokens_details": {"cached_tokens": 1_000},
        }
        return {"role": "assistant", "content": _five_section_mock_summary("tier2-test")}

    git_snap_cb = lambda: build_git_workspace_snapshot(  # noqa: E731
        lambda: " M app.py\n?? out.txt",
        board_list_fn=lambda: "t1 [in_progress] w1: implement core",
    )
    pf_snap_cb = lambda: build_pf_workspace_snapshot(  # noqa: E731
        lambda: "session: w1_s1 | basis: #1 | head: #1\nDRAFTS: app.py@v2 [source]\nSTALE ARTIFACTS: out.bin@v1 (from app.py@v1, now @v2)",
        board_list_fn=lambda: "t1 [in_progress] w1: implement core",
    )

    with archive(tmp_path / "sess_git") as db_git:
        res_git = compact_tier2(
            messages,
            provider,
            session_id="s-git",
            db=db_git,
            snapshot_callback=git_snap_cb,
            tail_tokens=DEFAULT_COMPACT_TAIL_TOKENS,
            transport=mock_transport,
        )
        usage_git = summarize_session_usage(db_git)

    with archive(tmp_path / "sess_pf") as db_pf:
        res_pf = compact_tier2(
            messages,
            provider,
            session_id="s-pf",
            db=db_pf,
            snapshot_callback=pf_snap_cb,
            tail_tokens=DEFAULT_COMPACT_TAIL_TOKENS,
            transport=mock_transport,
        )

    # 1. Exact rebuilt template: [System] + [5-section summary] + [Objective snapshot] + [~16K raw tail]
    assert res_git.messages[0] == {"role": "system", "content": "SYSTEM_PROMPT_MARKER"}
    for title in COMPACTION_SECTION_TITLES:
        assert f"## {title}" in res_git.messages[1]["content"]
    assert "[Host Objective Workspace Snapshot]" in res_git.messages[2]["content"]

    # 2. Git vs PF snapshot differentiation
    assert "[Arm: git]" in res_git.messages[2]["content"]
    assert "git status -s" in res_git.messages[2]["content"]
    assert "M app.py" in res_git.messages[2]["content"]
    assert "board list" in res_git.messages[2]["content"]

    assert "[Arm: pf]" in res_pf.messages[2]["content"]
    assert "pf status" in res_pf.messages[2]["content"]
    assert "STALE ARTIFACTS" in res_pf.messages[2]["content"]
    assert "board list" in res_pf.messages[2]["content"]

    # 3. Raw tail stays <= 16K tokens, preserves recent turns intact, and never starts with an orphan `tool` message
    raw_tail = res_git.messages[3:]
    assert len(raw_tail) >= 4  # Multiple recent assistant+tool pairs kept
    assert raw_tail[0]["role"] == "assistant"
    assert res_git.tail_tokens_est <= DEFAULT_COMPACT_TAIL_TOKENS
    assert res_git.tail_tokens_est >= 8_000  # Substantial recent tail retained (~15K)
    assert "STEP_10_TAIL" in raw_tail[-1]["content"]

    # 4. Compaction tokens are accurately accounted in `attempts`
    assert res_git.attempt_id is not None
    assert usage_git.compaction_attempts == 1
    assert usage_git.compaction_input_tokens == 5_400
    assert usage_git.compaction_output_tokens == 350
    assert usage_git.compaction_tokens == 5_750
    assert usage_git.total_tokens == 5_750


def test_select_raw_tail_never_splits_tool_groups() -> None:
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "assistant", "content": "", "tool_calls": [_make_tool_call("c1", "read_file", {"path": "a.py"})]},
        {"role": "tool", "tool_call_id": "c1", "content": "A" * 2000},
        {"role": "assistant", "content": "", "tool_calls": [_make_tool_call("c2", "read_file", {"path": "b.py"})]},
        {"role": "tool", "tool_call_id": "c2", "content": "B" * 2000},
    ]
    tail, tokens = select_raw_tail(msgs, tail_tokens=800)
    assert len(tail) == 2
    assert tail[0]["role"] == "assistant"
    assert tail[1]["role"] == "tool"
    assert tail[1]["tool_call_id"] == "c2"
    assert tokens <= 800
    assert estimate_messages_tokens(tail) == tokens


# ---------------------------------------------------------------------------
# End-to-end `run_session` with LocalToolWorkspace (real C11 pf-fsop + pf-trace)
# ---------------------------------------------------------------------------


def test_run_session_low_threshold_tier1_tier2_and_native_tools(tmp_path: Path) -> None:
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    (ws_dir / "hello.txt").write_text("alpha\nbeta\ngamma\n", encoding="utf-8")

    workspace = LocalToolWorkspace(
        ws_dir,
        trace_enabled=True,
        trace_dir=tmp_path / "traces",
        snapshot_callback=lambda: build_pf_workspace_snapshot(
            lambda: "session: local_s1 | drafts: 1",
            board_list_fn=lambda: "t1 [in_progress] w1: smoke",
        ),
    )

    provider = Provider.opencode_deepseek_v41_flash(compact_threshold_tokens=1_200, compact_tail_tokens=400)
    turn_idx = 0
    compaction_calls = 0

    def mock_transport(_prov: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal turn_idx, compaction_calls
        parsed = json.loads(body)
        sys_prompt = parsed["messages"][0]["content"]
        observed["http_status"] = 200
        observed["done"] = True

        # Detect Tier 2 compaction prompt vs normal agent turn
        if "5 Markdown level-2 section headings" in sys_prompt or "当前目标与子单" in sys_prompt:
            compaction_calls += 1
            observed["finish"] = "stop"
            observed["usage"] = {"prompt_tokens": 900, "completion_tokens": 180}
            return {"role": "assistant", "content": _five_section_mock_summary("low-threshold")}

        turn_idx += 1
        if turn_idx == 1:
            observed["finish"] = "tool_calls"
            observed["usage"] = {"prompt_tokens": 300, "completion_tokens": 40}
            return {
                "role": "assistant",
                "content": "Writing large file and running bash.",
                "tool_calls": [
                    _make_tool_call("t1", "write_file", {"path": "big.txt", "content": "LINE_START\n" + ("Z" * 3500) + "\nLINE_END\n"}),
                ],
            }
        if turn_idx == 2:
            observed["finish"] = "tool_calls"
            observed["usage"] = {"prompt_tokens": 600, "completion_tokens": 40}
            return {
                "role": "assistant",
                "content": "Reading big.txt via C11 pf-fsop.",
                "tool_calls": [_make_tool_call("t2", "read_file", {"path": "big.txt", "start_line": 1, "end_line": 5})],
            }
        if turn_idx == 3:
            observed["finish"] = "tool_calls"
            observed["usage"] = {"prompt_tokens": 1_500, "completion_tokens": 40}
            return {
                "role": "assistant",
                "content": "Editing hello.txt and running bash under pf-trace.",
                "tool_calls": [
                    _make_tool_call("t3", "edit_file", {"path": "hello.txt", "old": "beta", "new": "BETA_EDITED"}),
                    _make_tool_call("t4", "bash", {"command": "echo TRACED_OK && cat hello.txt"}),
                ],
            }
        if turn_idx == 4:
            observed["finish"] = "tool_calls"
            observed["usage"] = {"prompt_tokens": 1_400, "completion_tokens": 40}
            return {
                "role": "assistant",
                "content": "Searching and globbing files.",
                "tool_calls": [
                    _make_tool_call("t5", "search_files", {"pattern": "BETA_EDITED"}),
                    _make_tool_call("t6", "glob_files", {"pattern": "*.txt"}),
                ],
            }
        # Turn 5: verify compacted messages arrived!
        assert any("[Compacted Session Handoff Summary]" in str(m.get("content", "")) for m in parsed["messages"])
        assert any("[Arm: pf]" in str(m.get("content", "")) for m in parsed["messages"])
        observed["finish"] = "stop"
        observed["usage"] = {"prompt_tokens": 500, "completion_tokens": 50}
        return {"role": "assistant", "content": "ALL_SIX_TOOLS_AND_COMPACTION_DONE"}

    sess_dir = tmp_path / "session"
    state = run_session(
        sess_dir,
        provider,
        workspace,
        task="Run all 6 native tools and trigger low-threshold Tier 1 + Tier 2 compaction.",
        transport=mock_transport,
        wait=lambda _s: None,
        compact_threshold_tokens=1_200,
        compact_tail_tokens=400,
        tier1_fold_min_chars=500,
        tier1_keep_recent_tools=1,
    )

    assert state["phase"] == "complete"
    assert state["answer"] == "ALL_SIX_TOOLS_AND_COMPACTION_DONE"
    assert state["compaction_tier1_count"] >= 1
    assert state["compaction_tier2_count"] >= 1
    assert compaction_calls >= 1
    assert (ws_dir / "hello.txt").read_text(encoding="utf-8") == "alpha\nBETA_EDITED\ngamma\n"
    assert list((tmp_path / "traces").glob("*.jsonl")), "pf-trace JSONL file must be produced"

    with archive(sess_dir) as db:
        usage = summarize_session_usage(db)
        assert usage.compaction_attempts == compaction_calls
        assert usage.compaction_tokens == compaction_calls * (900 + 180)
        assert usage.retained_input_tokens > 0
        assert usage.total_tokens == (
            usage.retained_input_tokens + usage.retained_output_tokens + usage.compaction_tokens + usage.waste_tokens
        )


def test_run_session_go_usage_limit_backoff_and_operator_sovereignty_resume(tmp_path: Path) -> None:
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    ws1 = LocalToolWorkspace(ws_dir, trace_enabled=False)
    provider = Provider.openai_gpt_62_sol(max_retries=None)

    attempts = 0
    slept: list[float] = []

    def flaky_then_usage_limit(_prov: Provider, _sid: str, _body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise ProviderError("transient", "HTTP 502 bad gateway", retryable=True)
        raise GoUsageLimitError("HTTP 402 GoUsageLimitError: usage limit reached")

    sess_dir = tmp_path / "sess"
    st1 = run_session(
        sess_dir,
        provider,
        ws1,
        task="Start task",
        transport=flaky_then_usage_limit,
        wait=slept.append,
        git_commit_short="aaaa111",
    )
    assert attempts == 3
    assert slept == [2.0, 4.0]
    assert st1["pause"] == str(PauseReason.USAGE_LIMIT)
    assert st1["phase"] == "model"

    # Now resume with a DIFFERENT workspace identity & DIFFERENT git commit -> must succeed with IntegrityWarning!
    ws_dir2 = tmp_path / "ws_moved"
    ws_dir2.mkdir()
    ws2 = LocalToolWorkspace(ws_dir2, trace_enabled=False)

    def ok_transport(_prov: Provider, _sid: str, _body: str, observed: dict[str, Any]) -> dict[str, Any]:
        observed["http_status"] = 200
        observed["done"] = True
        observed["finish"] = "stop"
        observed["usage"] = {"input_tokens": 250, "output_tokens": 30}
        return {"role": "assistant", "content": "RESUMED_OK"}

    st2 = run_session(
        sess_dir,
        provider,
        ws2,
        task=None,  # Resume!
        transport=ok_transport,
        wait=lambda _s: None,
        git_commit_short="bbbb222",
    )
    assert st2["phase"] == "complete"
    assert st2["answer"] == "RESUMED_OK"
    warning_codes = {w["code"] for w in st2["warnings"]}
    assert "workspace_identity_drift" in warning_codes
    assert "git_commit_drift" in warning_codes
