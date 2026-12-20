"""Unit & integration tests for two-tier compaction and `pf_runner.host_loop`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from pf_runner.compaction import (
    COMPACTION_SECTION_TITLES,
    build_git_workspace_snapshot,
    build_pf_workspace_snapshot,
    compact_tier1,
    compact_tier2,
    estimate_messages_tokens,
    estimate_tier1_foldable_chars,
    select_raw_tail,
    should_run_tier1_fold,
)
from pf_runner.contracts import DEFAULT_COMPACT_TAIL_TOKENS, PauseReason
from pf_runner.host_archive import archive, encode, summarize_session_usage
from pf_runner.host_loop import (
    ContainerToolWorkspace,
    LocalToolWorkspace,
    _validate_workspace_relpath,
    run_session,
)
from pf_runner.host_provider import GoUsageLimitError, Provider, ProviderError

pytestmark = pytest.mark.real_stack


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
        assert "当前目标与进展" in parsed["messages"][0]["content"]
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

    # 1. Exact rebuilt template: [System] + [5-section summary + Objective snapshot (single user msg)] + [~16K raw tail]
    assert res_git.messages[0] == {"role": "system", "content": "SYSTEM_PROMPT_MARKER"}
    assert res_git.messages[1]["role"] == "user"
    assert res_git.messages[1]["content"] == f"{res_git.summary_text}\n\n{res_git.workspace_snapshot}"
    for title in COMPACTION_SECTION_TITLES:
        assert f"## {title}" in res_git.messages[1]["content"]
    assert "[Host Objective Workspace Snapshot]" in res_git.messages[1]["content"]

    # 2. Git vs PF snapshot differentiation (both inside the single merged user message & `workspace_snapshot`)
    assert "[Arm: git]" in res_git.messages[1]["content"]
    assert "git status -s" in res_git.messages[1]["content"]
    assert "M app.py" in res_git.messages[1]["content"]
    assert "board list" in res_git.messages[1]["content"]

    assert res_pf.messages[1]["content"] == f"{res_pf.summary_text}\n\n{res_pf.workspace_snapshot}"
    assert "[Arm: pf]" in res_pf.messages[1]["content"]
    assert "pf status" in res_pf.messages[1]["content"]
    assert "STALE ARTIFACTS" in res_pf.messages[1]["content"]
    assert "board list" in res_pf.messages[1]["content"]

    # 3. Raw tail stays <= 16K tokens, preserves recent turns intact, and never starts with an orphan `tool` or duplicate `user` message
    raw_tail = res_git.messages[2:]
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
        tier1_fold_min_batch_chars=500,
        tier1_fold_min_savings_ratio=0.0,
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


# ---------------------------------------------------------------------------
# P1-1: Workspace-absolute path normalization & escape rejection
# ---------------------------------------------------------------------------


def test_validate_workspace_relpath_accepts_workdir_abs_and_rejects_escapes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Direct helper checks for container workdir `/app`
    assert _validate_workspace_relpath("src/main.py", workdir="/app") == "src/main.py"
    assert _validate_workspace_relpath("./src/main.py", workdir="/app") == "src/main.py"
    assert _validate_workspace_relpath(".", workdir="/app") == "."
    assert _validate_workspace_relpath("/app/src/main.py", workdir="/app") == "src/main.py"
    assert _validate_workspace_relpath("/app//src//main.py", workdir="/app") == "src/main.py"
    assert _validate_workspace_relpath("/app/sub/../main.py", workdir="/app") == "main.py"
    assert _validate_workspace_relpath("/app", workdir="/app") == "."
    assert _validate_workspace_relpath("/app/", workdir="/app") == "."

    for bad in (
        "",
        "/app/a\x00b",
        "/etc/passwd",
        "/tmp/foo",
        "/app2/main.py",
        "/app/../etc/passwd",
        "/app/../app/main.py",
        "/app/a/../../etc/passwd",
        "//app/main.py",
        "../etc/passwd",
        "a/../../etc/passwd",
    ):
        with pytest.raises(ValueError):
            _validate_workspace_relpath(bad, workdir="/app")

    # Without workdir, absolute paths remain rejected.
    with pytest.raises(ValueError):
        _validate_workspace_relpath("/app/src/main.py")

    # LocalToolWorkspace end-to-end with real C11 pf-fsop using absolute paths inside workdir
    ws_dir = tmp_path / "app"
    ws_dir.mkdir()
    local_ws = LocalToolWorkspace(ws_dir, trace_enabled=False)

    abs_file = f"{ws_dir}/nested/demo.txt"
    w_res = local_ws.call("write_file", {"path": abs_file, "content": "one\ntwo\nthree\n"})
    assert "error" not in w_res
    assert w_res.get("path") == "nested/demo.txt"

    r_res = local_ws.call("read_file", {"path": abs_file, "start_line": 1, "end_line": 10})
    assert "error" not in r_res
    assert "two" in str(r_res.get("output", ""))

    e_res = local_ws.call("edit_file", {"path": abs_file, "old": "two", "new": "TWO"})
    assert "error" not in e_res

    s_res = local_ws.call("search_files", {"pattern": "TWO", "path": str(ws_dir)})
    assert "error" not in s_res
    assert "nested/demo.txt" in str(s_res.get("output", ""))

    g_res = local_ws.call("glob_files", {"pattern": "**/*.txt", "path": f"{ws_dir}/"})
    assert "error" not in g_res
    assert "nested/demo.txt" in str(g_res.get("output", ""))

    for bad_path in ("/etc/passwd", "/tmp/outside.txt", f"{ws_dir}/../outside.txt", "../outside.txt"):
        err_res = local_ws.call("read_file", {"path": bad_path})
        assert "error" in err_res

    # ContainerToolWorkspace path normalization symmetry (mocking _run_fsop_json)
    captured_fsop_calls: list[tuple[str, dict[str, Any]]] = []

    def fake_fsop(
        _exec_prefix: Any,
        _fsop_bin: str,
        tool_name: str,
        args: dict[str, Any],
        **_kwargs: Any,
    ) -> dict[str, Any]:
        captured_fsop_calls.append((tool_name, dict(args)))
        return {"ok": True, "path": args.get("path", ".")}

    monkeypatch.setattr("pf_runner.host_loop._run_fsop_json", fake_fsop)
    cws = object.__new__(ContainerToolWorkspace)
    cws._workdir = "/app"
    cws._fsop_bin = "/e2e_workspace/bin/pf-fsop"
    cws._fsop_timeout_sec = 30.0
    cws._boundary = None
    cws.exec_prefix = ["docker", "exec", "-i", "-w", "/app", "cid-test"]

    assert cws.call("read_file", {"path": "/app/src/app.py"})["path"] == "src/app.py"
    assert cws.call("search_files", {"pattern": "foo", "path": "/app"})["path"] == "."
    assert captured_fsop_calls == [
        ("read_file", {"path": "src/app.py"}),
        ("search_files", {"pattern": "foo", "path": "."}),
    ]
    assert "error" in cws.call("read_file", {"path": "/etc/passwd"})
    assert "error" in cws.call("read_file", {"path": "/app/../etc/passwd"})
    assert "error" in cws.call("read_file", {"path": "/tmp/scratch.txt"})
    assert len(captured_fsop_calls) == 2


# ---------------------------------------------------------------------------
# P1-2: Cache-friendly Tier 1 batch/threshold gating
# ---------------------------------------------------------------------------


def test_tier1_batch_gating_preserves_prefix_on_small_prompts_and_batches_large(tmp_path: Path) -> None:
    class _BulkyToolWorkspace:
        identity = {"kind": "mock_bulky", "workdir": "/app"}

        def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
            tag = str(arguments.get("command") or arguments.get("path") or name)
            if tag == "huge":
                return {"exit_code": 0, "output": "HUGE_START\n" + ("H" * 20_000) + "\nHUGE_END"}
            return {"exit_code": 0, "output": f"{tag}_HEAD\n" + ("x" * 1_600) + f"\n{tag}_TAIL"}

    ws = _BulkyToolWorkspace()
    provider = Provider.opencode_deepseek_v41_flash(compact_threshold_tokens=128_000)

    # Part 1: Small prompt (< 40K tokens) over 8 tool turns -> ZERO historical prefix mutations!
    seen_messages_small: list[list[dict[str, Any]]] = []
    turn = 0

    def small_prompt_transport(_prov: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal turn
        parsed = json.loads(body)
        msgs = parsed["messages"]
        if seen_messages_small:
            prev = seen_messages_small[-1]
            # Exact prefix invariance: no earlier message was rewritten!
            assert msgs[: len(prev)] == prev
        seen_messages_small.append(msgs)
        turn += 1
        observed["http_status"] = 200
        observed["done"] = True
        if turn <= 7:
            observed["finish"] = "tool_calls"
            observed["usage"] = {"prompt_tokens": 3_000 + turn * 600, "completion_tokens": 30}
            return {
                "role": "assistant",
                "content": f"step {turn}",
                "tool_calls": [_make_tool_call(f"c{turn}", "bash", {"command": f"cmd_{turn}"})],
            }
        observed["finish"] = "stop"
        observed["usage"] = {"prompt_tokens": 9_000, "completion_tokens": 30}
        return {"role": "assistant", "content": "SMALL_PROMPT_CACHE_PRESERVED"}

    st_small = run_session(
        tmp_path / "sess_small",
        provider,
        ws,
        task="Run 7 tool turns under 40K prompt tokens.",
        transport=small_prompt_transport,
        wait=lambda _s: None,
        compact_threshold_tokens=128_000,
    )
    assert st_small["phase"] == "complete"
    assert st_small["compaction_tier1_count"] == 0
    assert len(seen_messages_small) == 8

    # Part 2: Direct helper & min_batch_chars gating + coarse batch folding when prompt >= trigger_tokens
    turn2 = 0
    tier1_fold_turns: list[int] = []

    def large_prompt_transport(_prov: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal turn2
        parsed = json.loads(body)
        msgs = parsed["messages"]
        folded_now = sum(
            1 for m in msgs if m.get("role") == "tool" and '"folded_tier1":true' in str(m.get("content", ""))
        )
        turn2 += 1
        if folded_now > 0:
            tier1_fold_turns.append(turn2)
        observed["http_status"] = 200
        observed["done"] = True
        if turn2 == 1:
            # Verify append-only single-output head/tail truncation still happens on huge tool result!
            observed["finish"] = "tool_calls"
            observed["usage"] = {"prompt_tokens": 42_000, "completion_tokens": 30}
            return {
                "role": "assistant",
                "content": "huge output",
                "tool_calls": [_make_tool_call("h1", "bash", {"command": "huge"})],
            }
        if turn2 <= 8:
            observed["finish"] = "tool_calls"
            observed["usage"] = {"prompt_tokens": 45_000, "completion_tokens": 30}
            return {
                "role": "assistant",
                "content": f"batch step {turn2}",
                "tool_calls": [_make_tool_call(f"b{turn2}", "bash", {"command": f"batch_{turn2}"})],
            }
        observed["finish"] = "stop"
        observed["usage"] = {"prompt_tokens": 46_000, "completion_tokens": 30}
        return {"role": "assistant", "content": "BATCH_FOLD_DONE"}

    st_large = run_session(
        tmp_path / "sess_large",
        provider,
        ws,
        task="Test coarse Tier 1 batching on large prompt.",
        transport=large_prompt_transport,
        wait=lambda _s: None,
        compact_threshold_tokens=200_000,
        tier1_max_tool_chars=6_000,
        tier1_fold_min_chars=800,
        tier1_keep_recent_tools=2,
        tier1_fold_trigger_tokens=40_000,
        tier1_fold_min_batch_chars=8_000,
        tier1_fold_min_savings_ratio=0.0,
    )
    assert st_large["phase"] == "complete"
    with archive(tmp_path / "sess_large") as db:
        t1_events = db.execute("SELECT detail FROM events WHERE kind='compaction_tier1' ORDER BY id").fetchall()
    # 1 single-tool truncation event (turn 1 `huge`) + 1 batch fold event (multi-message batch >= 8000 chars).
    details = [json.loads(r["detail"]) for r in t1_events]
    assert len(details) == st_large["compaction_tier1_count"] == 2
    batch_events = [d for d in details if d.get("mode") == "batch_fold"]
    single_events = [d for d in details if d.get("mode") == "single_tool_truncation"]
    assert len(single_events) == 1
    assert len(batch_events) == 1
    ev_detail = batch_events[0]
    assert ev_detail["folded_count"] >= 2
    assert ev_detail["chars_saved"] > 6_000

    # Verify estimate_tier1_foldable_chars + should_run_tier1_fold + compact_tier1(min_batch_chars=...)
    sample_msgs = [
        {"role": "system", "content": "sys"},
        {"role": "assistant", "content": "", "tool_calls": [_make_tool_call("x1", "bash", {"command": "echo 1"})]},
        {"role": "tool", "tool_call_id": "x1", "content": encode({"exit_code": 0, "output": "A" * 2_000})},
        {"role": "assistant", "content": "", "tool_calls": [_make_tool_call("x2", "bash", {"command": "echo 2"})]},
        {"role": "tool", "tool_call_id": "x2", "content": encode({"exit_code": 0, "output": "B" * 2_000})},
    ]
    cnt, chars = estimate_tier1_foldable_chars(sample_msgs, fold_min_chars=800, keep_recent_tools=1)
    assert cnt == 1 and chars > 1_500
    assert not should_run_tier1_fold(
        sample_msgs,
        estimated_prompt_tokens=10_000,
        trigger_tokens=40_000,
        min_batch_chars=1_000,
        keep_recent_tools=1,
        min_savings_ratio=0.0,
    )
    assert not should_run_tier1_fold(
        sample_msgs,
        estimated_prompt_tokens=50_000,
        trigger_tokens=40_000,
        min_batch_chars=16_000,
        keep_recent_tools=1,
        min_savings_ratio=0.0,
    )
    assert should_run_tier1_fold(
        sample_msgs,
        estimated_prompt_tokens=50_000,
        trigger_tokens=40_000,
        min_batch_chars=1_000,
        keep_recent_tools=1,
        min_savings_ratio=0.0,
    )
    gated = compact_tier1(sample_msgs, keep_recent_tools=1, fold_min_chars=800, min_batch_chars=16_000)
    assert gated.folded_count == 0


# ---------------------------------------------------------------------------
# P0-2: Live `on_progress` callback per turn and after Tier 2 compaction
# ---------------------------------------------------------------------------


def test_run_session_on_progress_fires_per_turn_and_enforces_live_stop(tmp_path: Path) -> None:
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    ws = LocalToolWorkspace(ws_dir, trace_enabled=False)
    provider = Provider.opencode_deepseek_v41_flash(compact_threshold_tokens=1_000, compact_tail_tokens=300)

    progress_log: list[tuple[int, int]] = []
    stop_flag = False
    turn = 0

    def mock_transport(_prov: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal turn
        parsed = json.loads(body)
        observed["http_status"] = 200
        observed["done"] = True
        if "当前目标与进展" in parsed["messages"][0]["content"]:
            observed["finish"] = "stop"
            observed["usage"] = {"prompt_tokens": 500, "completion_tokens": 100}
            return {"role": "assistant", "content": _five_section_mock_summary("progress")}
        turn += 1
        if turn == 1:
            observed["finish"] = "tool_calls"
            observed["usage"] = {"prompt_tokens": 400, "completion_tokens": 50}
            return {
                "role": "assistant",
                "content": "step 1",
                "tool_calls": [_make_tool_call("p1", "write_file", {"path": "a.txt", "content": "A" * 200})],
            }
        if turn == 2:
            observed["finish"] = "tool_calls"
            observed["usage"] = {"prompt_tokens": 1_200, "completion_tokens": 50}
            return {
                "role": "assistant",
                "content": "step 2",
                "tool_calls": [_make_tool_call("p2", "read_file", {"path": "a.txt"})],
            }
        observed["finish"] = "stop"
        observed["usage"] = {"prompt_tokens": 600, "completion_tokens": 40}
        return {"role": "assistant", "content": "SHOULD_NOT_REACH_TURN_3_IF_STOPPED"}

    def on_progress(turns_val: int, tokens_val: int) -> None:
        nonlocal stop_flag
        progress_log.append((turns_val, tokens_val))
        # Trip live token fuse right after Tier 2 compaction completes!
        if tokens_val >= 2_200:
            stop_flag = True

    state = run_session(
        tmp_path / "sess",
        provider,
        ws,
        task="Track live progress across turns and compaction.",
        transport=mock_transport,
        wait=lambda _s: None,
        compact_threshold_tokens=1_000,
        compact_tail_tokens=300,
        pause_requested=lambda: stop_flag,
        on_progress=on_progress,
    )

    # Fired after turn 1 (450), turn 2 (450+1250=1700), and Tier 2 compaction (1700+600=2300)!
    assert progress_log == [(1, 450), (2, 1_700), (2, 2_300)]
    assert state["pause"] == str(PauseReason.OPERATOR_STOP)
    assert turn == 2  # Turn 3 was prevented live mid-session!


# ---------------------------------------------------------------------------
# P0-1: `should_cancel` forwarding & clean `interrupted` attempt cleanup
# ---------------------------------------------------------------------------


def test_run_session_should_cancel_forwarding_and_clean_interrupted_cleanup(tmp_path: Path) -> None:
    class RequestCancelled(ProviderError):
        def __init__(self, message: str = "request cancelled") -> None:
            super().__init__("interrupted", message, retryable=False)

    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    ws = LocalToolWorkspace(ws_dir, trace_enabled=False)
    provider = Provider.opencode_deepseek_v41_flash()

    cancel_flag = False
    received_cancel_cb: list[Any] = []

    def cancellable_transport(
        _prov: Provider,
        _sid: str,
        _body: str,
        observed: dict[str, Any],
        *,
        should_cancel: Any = None,
    ) -> dict[str, Any]:
        nonlocal cancel_flag
        received_cancel_cb.append(should_cancel)
        assert callable(should_cancel)
        assert should_cancel() is False
        observed["http_status"] = 200  # After HTTP 200 SSE open, estimated input+output tokens are accounted.
        cancel_flag = True
        assert should_cancel() is True
        raise RequestCancelled("operator stop during SSE stream")

    sess_dir = tmp_path / "sess_cancel"
    st_paused = run_session(
        sess_dir,
        provider,
        ws,
        task="Run request that gets cancelled mid-stream.",
        transport=cancellable_transport,
        wait=lambda _s: None,
        pause_requested=lambda: cancel_flag,
    )

    assert len(received_cancel_cb) == 1
    assert st_paused["phase"] == "paused"
    assert st_paused["pause"] == str(PauseReason.OPERATOR_STOP)

    with archive(sess_dir) as db:
        rows = db.execute(
            "SELECT status, usage, usage_estimated, input_tokens, output_tokens, charge_for_fuse FROM attempts ORDER BY id"
        ).fetchall()
        assert len(rows) == 1
        assert rows[0]["status"] == "interrupted"
        assert rows[0]["usage"] is None
        assert rows[0]["usage_estimated"] == 1
        assert rows[0]["input_tokens"] > 0
        assert rows[0]["output_tokens"] == 0
        assert rows[0]["charge_for_fuse"] == rows[0]["input_tokens"] + rows[0]["output_tokens"]
        ev_rows = db.execute("SELECT kind, detail FROM events WHERE kind='request_cancelled'").fetchall()
        assert len(ev_rows) == 1

    # Resume the paused session -> cleanly restores phase and finishes!
    def resume_ok(_prov: Provider, _sid: str, _body: str, observed: dict[str, Any]) -> dict[str, Any]:
        observed["http_status"] = 200
        observed["done"] = True
        observed["finish"] = "stop"
        observed["usage"] = {"prompt_tokens": 200, "completion_tokens": 25}
        return {"role": "assistant", "content": "RESUMED_AFTER_CANCEL"}

    st_resumed = run_session(
        sess_dir,
        provider,
        ws,
        task=None,
        transport=resume_ok,
        wait=lambda _s: None,
    )
    assert st_resumed["phase"] == "complete"
    assert st_resumed["answer"] == "RESUMED_AFTER_CANCEL"

    # Also test wall_timeout cancellation via ProviderError when wall_deadline expires
    # using a 4-arg transport (no should_cancel parameter)
    import time as _time

    def slow_wall_transport(_prov: Provider, _sid: str, _body: str, observed: dict[str, Any]) -> dict[str, Any]:
        observed["http_status"] = 200
        _time.sleep(0.06)
        raise ProviderError("transient", "closed at wall deadline", retryable=True)

    sess_wall = tmp_path / "sess_wall"
    st_wall = run_session(
        sess_wall,
        provider,
        ws,
        task="Wall deadline expiry during in-flight request",
        transport=slow_wall_transport,
        wait=lambda _s: None,
        wall_timeout_sec=0.03,
    )
    assert st_wall["phase"] == "paused"
    assert st_wall["pause"] == str(PauseReason.WALL_TIMEOUT)
    with archive(sess_wall) as db:
        rows = db.execute(
            "SELECT status, usage, usage_estimated, input_tokens, output_tokens, charge_for_fuse FROM attempts ORDER BY id"
        ).fetchall()
        assert len(rows) == 1
        assert rows[0]["status"] == "interrupted"
        assert rows[0]["usage"] is None
        assert rows[0]["usage_estimated"] == 1
        assert rows[0]["input_tokens"] > 0
        assert rows[0]["output_tokens"] == 0
        assert rows[0]["charge_for_fuse"] == rows[0]["input_tokens"] + rows[0]["output_tokens"]


# ---------------------------------------------------------------------------
# P2-2: Container recreation on resume -> /tmp notice without false drift warning
# ---------------------------------------------------------------------------


def test_resume_container_recreated_emits_tmp_notice_without_false_drift_warning(tmp_path: Path) -> None:
    class _DockerMockWorkspace:
        def __init__(self, *, container_id: str, workdir: str = "/app", arm: str = "pf") -> None:
            self.identity = {
                "kind": "docker_native",
                "container_id": container_id,
                "workdir": workdir,
                "user": "root",
                "trace_enabled": True,
                "arm": arm,
                "pf_session_id": "w1_s1",
            }

        def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
            return {"exit_code": 0, "output": f"{name}:{arguments}"}

    provider = Provider.opencode_deepseek_v41_flash()
    sess_dir = tmp_path / "sess_resume"

    # Initial run pauses after Turn 1 (operator_stop before Turn 2)
    ws1 = _DockerMockWorkspace(container_id="cid-aaaa1111")
    stop_after_t1 = False

    def turn1_transport(_prov: Provider, _sid: str, _body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal stop_after_t1
        observed["http_status"] = 200
        observed["done"] = True
        observed["finish"] = "tool_calls"
        observed["usage"] = {"prompt_tokens": 200, "completion_tokens": 20}
        return {
            "role": "assistant",
            "content": "run tool",
            "tool_calls": [_make_tool_call("r1", "bash", {"command": "echo hi"})],
        }

    def stop_on_progress(turns: int, _tokens: int) -> None:
        nonlocal stop_after_t1
        if turns >= 1:
            stop_after_t1 = True

    st1 = run_session(
        sess_dir,
        provider,
        ws1,
        task="Initial work",
        transport=turn1_transport,
        wait=lambda _s: None,
        pause_requested=lambda: stop_after_t1,
        on_progress=stop_on_progress,
    )
    # Note: st1 paused right after Turn 1 while tool `r1` is still in `queue` (phase="tools")!
    assert st1["phase"] == "tools"
    assert st1["pause"] == str(PauseReason.OPERATOR_STOP)

    # Resume with a NEW container_id (normal container recreation on resume) while tool queue is pending!
    ws2 = _DockerMockWorkspace(container_id="cid-bbbb2222")
    resumed_payloads: list[list[dict[str, Any]]] = []

    def turn2_transport(_prov: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        parsed = json.loads(body)
        resumed_payloads.append(parsed["messages"])
        observed["http_status"] = 200
        observed["done"] = True
        observed["finish"] = "stop"
        observed["usage"] = {"prompt_tokens": 300, "completion_tokens": 20}
        return {"role": "assistant", "content": "RESUMED_CLEAN"}

    st2 = run_session(
        sess_dir,
        provider,
        ws2,
        task=None,
        transport=turn2_transport,
        wait=lambda _s: None,
    )
    assert st2["phase"] == "complete"
    assert st2["answer"] == "RESUMED_CLEAN"

    # 1. No false `workspace_identity_drift` warning!
    warning_codes = {w["code"] for w in st2["warnings"]}
    assert "workspace_identity_drift" not in warning_codes
    with archive(sess_dir) as db:
        drift_events = db.execute(
            "SELECT detail FROM events WHERE kind='integrity_warning' AND detail LIKE '%workspace_identity_drift%'"
        ).fetchall()
        assert drift_events == []
        recreated_events = db.execute("SELECT detail FROM events WHERE kind='container_recreated'").fetchall()
        assert len(recreated_events) == 1
        rec = json.loads(recreated_events[0]["detail"])
        assert rec["previous_container_id"] == "cid-aaaa1111"
        assert rec["new_container_id"] == "cid-bbbb2222"

    # 2. Resume notice was deferred until after tool reply (preserving valid assistant->tool->user order)
    #    and mentions both `/tmp` and `/app` exactly ONCE!
    assert len(resumed_payloads) == 1
    msgs_sent = resumed_payloads[0]
    roles = [m["role"] for m in msgs_sent]
    assert roles == ["system", "user", "assistant", "tool", "user"]
    notices = [m["content"] for m in msgs_sent if "[Resume Notice]" in str(m.get("content", ""))]
    assert len(notices) == 1
    assert "/tmp" in notices[0]
    assert "/app" in notices[0]

    # 3. Subsequent resume on the SAME container_id does NOT duplicate the notice!
    st3 = run_session(
        sess_dir,
        provider,
        ws2,
        task="Follow-up on same container",
        transport=turn2_transport,
        wait=lambda _s: None,
    )
    assert st3["phase"] == "complete"
    notices_after_same = [m["content"] for m in st3["messages"] if "[Resume Notice]" in str(m.get("content", ""))]
    assert len(notices_after_same) == 1

    # 4. Real drift (changing `arm` or `workdir`) STILL emits `workspace_identity_drift`!
    ws_drifted = _DockerMockWorkspace(container_id="cid-cccc3333", workdir="/workspace", arm="git")
    st4 = run_session(
        sess_dir,
        provider,
        ws_drifted,
        task="Resume on drifted workspace",
        transport=turn2_transport,
        wait=lambda _s: None,
    )
    assert st4["phase"] == "complete"
    assert "workspace_identity_drift" in {w["code"] for w in st4["warnings"]}
