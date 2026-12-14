"""WP-2 tests for Tier-2 compaction task-context pinning and synthetic block dedup."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from pf_runner.compaction import (
    COMPACTION_SECTION_TITLES,
    FORK_CONTINUATION_HEADER,
    ORIGINAL_TASK_HEADER,
    compact_tier2,
    select_raw_tail,
)
from pf_runner.host_archive import archive, encode
from pf_runner.host_loop import run_session
from pf_runner.host_provider import Provider


class _StubWorkspace:
    """In-memory workspace stub avoiding external C11 binary dependencies in unit tests."""

    def __init__(self, snapshot: str) -> None:
        self.identity = {"kind": "stub_workspace", "workdir": "/workspace"}
        self._snapshot = snapshot
        self.files: dict[str, str] = {}

    def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "read_file":
            path = str(args.get("path") or "")
            return {"path": path, "output": self.files.get(path, "")}
        if name == "write_file":
            path = str(args.get("path") or "")
            content = str(args.get("content") or "")
            self.files[path] = content
            return {"path": path, "bytes_written": len(content.encode("utf-8"))}
        return {"exit_code": 0, "output": "ok"}

    def compaction_status(self) -> str:
        return self._snapshot


def _make_tool_call(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def _five_section_summary(tag: str) -> str:
    return (
        f"## 当前目标与子单\n- 目标阶段 {tag}\n\n"
        f"## 已完成改动与产物\n- 修改 `src/{tag}.py`\n\n"
        f"## 已验证通过与失败项\n- `pytest` ({tag}) 通过\n\n"
        f"## 已排除的死胡同与约束\n- 排除方案 {tag}\n\n"
        f"## 未决问题与下一步\n- 继续推进 {tag}\n"
    )


def _mock_summary_transport(tag: str):
    def _transport(_prov: Provider, _sid: str, _body: str, observed: dict[str, Any]) -> dict[str, Any]:
        observed["http_status"] = 200
        observed["done"] = True
        observed["finish"] = "stop"
        observed["usage"] = {"prompt_tokens": 600, "completion_tokens": 120}
        return {"role": "assistant", "content": _five_section_summary(tag)}

    return _transport


# ---------------------------------------------------------------------------
# Constants & legacy behavior (`pinned_task_context=None` / empty)
# ---------------------------------------------------------------------------


def test_header_constants_exact_values() -> None:
    assert ORIGINAL_TASK_HEADER == "[Original Task Requirements]"
    assert FORK_CONTINUATION_HEADER == "[Session Continuation Handoff]"


@pytest.mark.parametrize("pinned", [None, "", "   \n\t  "])
def test_compact_tier2_without_pinned_preserves_legacy_layout(
    tmp_path: Path,
    pinned: str | None,
) -> None:
    provider = Provider.opencode_deepseek_v41_flash()
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "Implement solver"},
        {"role": "assistant", "content": "Working on solver"},
    ]

    with archive(tmp_path / f"legacy-{pinned is None}-{len(pinned or '')}") as db:
        res = compact_tier2(
            msgs,
            provider,
            session_id="s-legacy",
            db=db,
            snapshot_callback=lambda: "[Arm: git]\n### git status -s\n M solver.py",
            tail_tokens=4_000,
            transport=_mock_summary_transport("legacy"),
            pinned_task_context=pinned,
        )
        ev = json.loads(
            db.execute("SELECT detail FROM events WHERE kind='compaction_tier2'").fetchone()["detail"]
        )

    assert res.messages[0] == {"role": "system", "content": "SYS"}
    assert res.messages[1]["role"] == "user"
    assert res.messages[1]["content"] == f"{res.summary_text}\n\n{res.workspace_snapshot}"
    assert res.messages[1]["content"].startswith("[Compacted Session Handoff Summary]")
    assert ORIGINAL_TASK_HEADER not in res.messages[1]["content"]
    assert ev["has_pinned_task_context"] is False


def test_compact_tier2_empty_snapshot_has_no_trailing_blank_lines(tmp_path: Path) -> None:
    provider = Provider.opencode_deepseek_v41_flash()
    pinned = f"{ORIGINAL_TASK_HEADER}\nBuild CLI with --fast flag."
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "Build CLI with --fast flag."},
        {"role": "assistant", "content": "Checking files."},
    ]

    with archive(tmp_path / "empty-snap-pinned") as db:
        res_pinned = compact_tier2(
            msgs,
            provider,
            session_id="s-empty-snap-1",
            db=db,
            snapshot_callback=lambda: "   \n  ",
            tail_tokens=0,
            transport=_mock_summary_transport("no-snap"),
            pinned_task_context=pinned,
        )

    assert res_pinned.workspace_snapshot == ""
    assert res_pinned.messages[1]["content"] == f"{pinned}\n\n{res_pinned.summary_text}"
    assert not res_pinned.messages[1]["content"].endswith("\n")

    with archive(tmp_path / "empty-snap-unpinned") as db:
        res_unpinned = compact_tier2(
            msgs,
            provider,
            session_id="s-empty-snap-2",
            db=db,
            snapshot_callback=lambda: "",
            tail_tokens=0,
            transport=_mock_summary_transport("no-snap-2"),
            pinned_task_context=None,
        )

    assert res_unpinned.workspace_snapshot == ""
    assert res_unpinned.messages[1]["content"] == res_unpinned.summary_text
    assert not res_unpinned.messages[1]["content"].endswith("\n")


# ---------------------------------------------------------------------------
# `select_raw_tail()` synthetic block filtering
# ---------------------------------------------------------------------------


def test_select_raw_tail_skips_original_task_and_continuation_headers() -> None:
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": f"{ORIGINAL_TASK_HEADER}\nFix parser bug."},
        {
            "role": "user",
            "content": (
                f"{FORK_CONTINUATION_HEADER}\n"
                "## 当前目标与子单\n- Continue from fork\n\n"
                "[Host Objective Workspace Snapshot]\n[Arm: pf]\nold"
            ),
        },
        {
            "role": "user",
            "content": (
                f"  \n{ORIGINAL_TASK_HEADER}\nFix parser bug.\n\n"
                "[Compacted Session Handoff Summary]\n## 当前目标与子单\n- old"
            ),
        },
        {
            "role": "user",
            "content": (
                "Custom pinned preface\n\n"
                "[Compacted Session Handoff Summary]\n## 当前目标与子单\n- old custom"
            ),
        },
        {"role": "user", "content": "Normal user follow-up message"},
        {
            "role": "assistant",
            "content": "Running test",
            "tool_calls": [_make_tool_call("c1", "bash", {"command": "pytest -q"})],
        },
        {"role": "tool", "tool_call_id": "c1", "content": encode({"exit_code": 0, "output": "ok"})},
    ]

    tail, tail_tokens = select_raw_tail(msgs, tail_tokens=8_000)

    assert tail_tokens > 0
    assert len(tail) == 3  # normal user follow-up + assistant + tool
    assert tail[0] == {"role": "user", "content": "Normal user follow-up message"}
    assert tail[1]["role"] == "assistant"
    assert tail[2]["role"] == "tool"
    combined = "\n".join(str(m.get("content") or "") for m in tail)
    assert ORIGINAL_TASK_HEADER not in combined
    assert FORK_CONTINUATION_HEADER not in combined
    assert "[Compacted Session Handoff Summary]" not in combined
    assert "[Host Objective Workspace Snapshot]" not in combined


# ---------------------------------------------------------------------------
# Single and repeated (2x / 3x) Tier-2 compactions with `pinned_task_context`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tail_tokens", [0, 8_000])
def test_compact_tier2_single_and_repeated_3x_preserves_pinned_once(
    tmp_path: Path,
    tail_tokens: int,
) -> None:
    provider = Provider.opencode_deepseek_v41_flash()
    pinned = f"{ORIGINAL_TASK_HEADER}\nImplement lock-free ring buffer in `ring.c` with zero warnings."

    # Start from a post-fork style conversation whose initial user message contains
    # both `[Original Task Requirements]` and `[Session Continuation Handoff]`.
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "SYS_PROMPT"},
        {
            "role": "user",
            "content": (
                f"{pinned}\n\n"
                f"{FORK_CONTINUATION_HEADER}\n"
                "## 当前目标与子单\n- Prefix work\n\n"
                "[Host Objective Workspace Snapshot]\n[Arm: pf]\nSNAPSHOT_V0"
            ),
        },
        {
            "role": "assistant",
            "content": "Post-fork turn 1",
            "tool_calls": [_make_tool_call("c1", "read_file", {"path": "ring.c"})],
        },
        {"role": "tool", "tool_call_id": "c1", "content": encode({"path": "ring.c", "output": "int x = 1;"})},
    ]

    with archive(tmp_path / f"repeat-tail-{tail_tokens}") as db:
        for round_idx in (1, 2, 3):
            res = compact_tier2(
                messages,
                provider,
                session_id="s-repeat",
                db=db,
                snapshot_callback=lambda r=round_idx: f"[Arm: pf]\n### pf status\nSNAPSHOT_V{r}",
                tail_tokens=tail_tokens,
                transport=_mock_summary_transport(f"round{round_idx}"),
                pinned_task_context=f"  {pinned}\n\n",
            )

            assert res.messages[0] == {"role": "system", "content": "SYS_PROMPT"}
            compacted_msg = res.messages[1]
            assert compacted_msg["role"] == "user"
            expected_content = f"{pinned}\n\n{res.summary_text}\n\n{res.workspace_snapshot}"
            assert compacted_msg["content"] == expected_content
            assert compacted_msg["content"].startswith(ORIGINAL_TASK_HEADER)
            assert f"目标阶段 round{round_idx}" in compacted_msg["content"]
            assert f"SNAPSHOT_V{round_idx}" in compacted_msg["content"]
            assert FORK_CONTINUATION_HEADER not in compacted_msg["content"]
            if round_idx > 1:
                assert f"SNAPSHOT_V{round_idx - 1}" not in compacted_msg["content"]

            # Across the ENTIRE rebuilt message list, `[Original Task Requirements]` appears exactly once,
            # and `[Session Continuation Handoff]` never leaks into raw_tail.
            all_text = "\n".join(str(m.get("content") or "") for m in res.messages)
            assert all_text.count(ORIGINAL_TASK_HEADER) == 1
            assert all_text.count("[Compacted Session Handoff Summary]") == 1
            assert all_text.count("[Host Objective Workspace Snapshot]") == 1
            assert FORK_CONTINUATION_HEADER not in all_text

            if tail_tokens == 0:
                assert len(res.messages) == 2
                assert res.kept_tail_messages == 0
            else:
                assert len(res.messages) >= 4
                assert res.messages[2]["role"] == "assistant"
                for tail_msg in res.messages[2:]:
                    tail_content = str(tail_msg.get("content") or "")
                    assert ORIGINAL_TASK_HEADER not in tail_content
                    assert FORK_CONTINUATION_HEADER not in tail_content

            # Append another turn and feed into the next compaction cycle.
            next_call = f"c_next_{round_idx}"
            messages = [
                *res.messages,
                {
                    "role": "assistant",
                    "content": f"Post-compaction turn {round_idx}",
                    "tool_calls": [_make_tool_call(next_call, "bash", {"command": f"echo round-{round_idx}"})],
                },
                {
                    "role": "tool",
                    "tool_call_id": next_call,
                    "content": encode({"exit_code": 0, "output": f"round-{round_idx}"}),
                },
            ]


def test_compact_tier2_post_fork_continuation_header_only_and_empty_fallback(tmp_path: Path) -> None:
    provider = Provider.opencode_deepseek_v41_flash()
    pinned = f"{ORIGINAL_TASK_HEADER}\nOptimize matrix multiplication kernel."
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "SYS"},
        {
            "role": "user",
            "content": (
                f"{FORK_CONTINUATION_HEADER}\n"
                "Continue from the silent prefix checkpoint.\n\n"
                "## 当前目标与子单\n- Optimize GEMM tiling\n\n"
                "## 已完成改动与产物\n- gemm.c@v3\n\n"
                "## 已验证通过与失败项\n- bench ok\n\n"
                "## 已排除的死胡同与约束\n- 16x16 tile too slow\n\n"
                "## 未决问题与下一步\n- try 64x64 tile\n\n"
                "[Host Objective Workspace Snapshot]\nOLD_SNAP_MUST_NOT_LEAK"
            ),
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_make_tool_call("c1", "edit_file", {"path": "gemm.c"})],
        },
        {"role": "tool", "tool_call_id": "c1", "content": encode({"path": "gemm.c", "replacements": 1})},
    ]

    def empty_transport(_prov: Provider, _sid: str, _body: str, observed: dict[str, Any]) -> dict[str, Any]:
        observed["http_status"] = 200
        observed["done"] = True
        observed["finish"] = "length"
        observed["usage"] = {"prompt_tokens": 500, "completion_tokens": 50}
        return {"role": "assistant", "content": "   "}

    with archive(tmp_path / "fork-empty-fallback") as db:
        res = compact_tier2(
            msgs,
            provider,
            session_id="s-fork-fallback",
            db=db,
            snapshot_callback=lambda: "[Arm: git]\n### git status -s\n M gemm.c\nFRESH_SNAP",
            tail_tokens=4_000,
            transport=empty_transport,
            pinned_task_context=pinned,
        )

    assert res.messages[1]["content"].startswith(pinned)
    assert "Optimize GEMM tiling" in res.sections[COMPACTION_SECTION_TITLES[0]]
    assert "gemm.c@v3" in res.sections[COMPACTION_SECTION_TITLES[1]]
    assert "16x16 tile too slow" in res.sections[COMPACTION_SECTION_TITLES[3]]
    assert "OLD_SNAP_MUST_NOT_LEAK" not in res.messages[1]["content"]
    assert "FRESH_SNAP" in res.messages[1]["content"]
    all_text = "\n".join(str(m.get("content") or "") for m in res.messages)
    assert all_text.count(ORIGINAL_TASK_HEADER) == 1
    assert FORK_CONTINUATION_HEADER not in all_text


# ---------------------------------------------------------------------------
# `run_session()` threading & resume persistence of `pinned_task_context`
# ---------------------------------------------------------------------------


def test_run_session_threads_pinned_task_context_into_tier2_compaction(tmp_path: Path) -> None:
    workspace = _StubWorkspace("[Arm: pf]\n### pf status\nSNAPSHOT_LIVE")
    workspace.files["app.py"] = "x = 1\n"
    provider = Provider.opencode_deepseek_v41_flash(compact_threshold_tokens=1_000, compact_tail_tokens=300)
    pinned = f"{ORIGINAL_TASK_HEADER}\nAdd `subtract(a, b)` to `app.py` and verify output."

    turn_requests: list[list[dict[str, Any]]] = []
    compaction_calls = 0

    def mock_transport(_prov: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal compaction_calls
        parsed = json.loads(body)
        msgs = parsed["messages"]
        observed["http_status"] = 200
        observed["done"] = True

        if "5 Markdown level-2 section headings" in msgs[0]["content"]:
            compaction_calls += 1
            observed["finish"] = "stop"
            observed["usage"] = {"prompt_tokens": 500, "completion_tokens": 100}
            return {"role": "assistant", "content": _five_section_summary(f"run-c{compaction_calls}")}

        turn_requests.append(msgs)
        idx = len(turn_requests)
        if idx == 1:
            observed["finish"] = "tool_calls"
            observed["usage"] = {"prompt_tokens": 400, "completion_tokens": 40}
            return {
                "role": "assistant",
                "content": "Reading app.py.",
                "tool_calls": [_make_tool_call("t1", "read_file", {"path": "app.py", "start_line": 1, "end_line": 10})],
            }
        if idx == 2:
            observed["finish"] = "tool_calls"
            # Report > compact_threshold_tokens with >4 messages so Tier-2 compaction triggers before turn 3.
            observed["usage"] = {"prompt_tokens": 1_500, "completion_tokens": 40}
            return {
                "role": "assistant",
                "content": "Checking app.py again.",
                "tool_calls": [_make_tool_call("t2", "read_file", {"path": "app.py", "start_line": 1, "end_line": 10})],
            }
        if idx == 3:
            observed["finish"] = "tool_calls"
            # Trigger a SECOND Tier-2 compaction before turn 4.
            observed["usage"] = {"prompt_tokens": 1_600, "completion_tokens": 40}
            return {
                "role": "assistant",
                "content": "Updating app.py.",
                "tool_calls": [
                    _make_tool_call("t3", "write_file", {"path": "app.py", "content": "def subtract(a, b): return a - b\n"})
                ],
            }
        observed["finish"] = "stop"
        observed["usage"] = {"prompt_tokens": 400, "completion_tokens": 30}
        return {"role": "assistant", "content": "Done implementing subtract."}

    session_dir = tmp_path / "sess"
    state = run_session(
        session_dir,
        provider,
        workspace,
        task="Initial task text",
        transport=mock_transport,
        pinned_task_context=pinned,
    )

    assert state["phase"] == "complete"
    assert state["compaction_tier2_count"] == 2
    assert compaction_calls == 2
    assert len(turn_requests) == 4

    # Both post-compaction turns (turn 3 and turn 4) must see `pinned_task_context`
    # anchored at index 1 exactly once, followed by summary + fresh snapshot.
    for post_compact_msgs, expected_tag in ((turn_requests[2], "run-c1"), (turn_requests[3], "run-c2")):
        assert post_compact_msgs[1]["role"] == "user"
        c1 = post_compact_msgs[1]["content"]
        assert c1.startswith(f"{pinned}\n\n[Compacted Session Handoff Summary]")
        assert f"目标阶段 {expected_tag}" in c1
        assert "[Host Objective Workspace Snapshot]\n[Arm: pf]\n### pf status\nSNAPSHOT_LIVE" in c1
        joined = "\n".join(str(m.get("content") or "") for m in post_compact_msgs)
        assert joined.count(ORIGINAL_TASK_HEADER) == 1
        assert joined.count("[Compacted Session Handoff Summary]") == 1


def test_run_session_persists_pinned_task_context_across_pause_and_resume(tmp_path: Path) -> None:
    workspace = _StubWorkspace("[Arm: git]\n### git status -s\n(clean)")
    workspace.files["note.txt"] = "hello\n"
    provider = Provider.opencode_deepseek_v41_flash(compact_threshold_tokens=900, compact_tail_tokens=300)
    pinned = f"{ORIGINAL_TASK_HEADER}\nPreserve me across pause and resume."

    post_resume_requests: list[list[dict[str, Any]]] = []
    compactions = 0

    phase1_turns = 0

    def phase1_transport(_prov: Provider, _sid: str, _body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal phase1_turns
        phase1_turns += 1
        observed["http_status"] = 200
        observed["done"] = True
        observed["finish"] = "tool_calls"
        observed["usage"] = {"prompt_tokens": 400 if phase1_turns == 1 else 1_200, "completion_tokens": 30}
        return {
            "role": "assistant",
            "content": f"Checking note.txt step {phase1_turns}",
            "tool_calls": [_make_tool_call(f"r{phase1_turns}", "read_file", {"path": "note.txt", "start_line": 1, "end_line": 5})],
        }

    session_dir = tmp_path / "sess_resume"
    paused_state = run_session(
        session_dir,
        provider,
        workspace,
        task="Read note.txt",
        transport=phase1_transport,
        stop_after_turns=2,
        pinned_task_context=pinned,
    )
    assert paused_state["pause"] == "fork_checkpoint"
    assert paused_state["pinned_task_context"] == pinned

    def phase2_transport(_prov: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal compactions
        parsed = json.loads(body)
        msgs = parsed["messages"]
        observed["http_status"] = 200
        observed["done"] = True
        if "5 Markdown level-2 section headings" in msgs[0]["content"]:
            compactions += 1
            observed["finish"] = "stop"
            observed["usage"] = {"prompt_tokens": 400, "completion_tokens": 80}
            return {"role": "assistant", "content": _five_section_summary("after-resume")}
        post_resume_requests.append(msgs)
        observed["finish"] = "stop"
        observed["usage"] = {"prompt_tokens": 300, "completion_tokens": 20}
        return {"role": "assistant", "content": "Resumed and finished."}

    # Resume WITHOUT re-passing `pinned_task_context`; checkpointed value must still apply.
    resumed_state = run_session(
        session_dir,
        provider,
        workspace,
        task=None,
        transport=phase2_transport,
    )

    assert resumed_state["phase"] == "complete"
    assert compactions == 1
    assert len(post_resume_requests) == 1
    assert post_resume_requests[0][1]["content"].startswith(f"{pinned}\n\n[Compacted Session Handoff Summary]")
    joined = "\n".join(str(m.get("content") or "") for m in post_resume_requests[0])
    assert joined.count(ORIGINAL_TASK_HEADER) == 1
