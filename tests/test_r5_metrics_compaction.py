"""Regression tests for R5 metrics accuracy, Tier 2 compaction hardening, and 220K threshold cap."""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from pf_core.contracts import STORE_DB_FILENAME
from pf_runner.compaction import (
    COMPACTION_SECTION_TITLES,
    DEFAULT_COMPACTION_MAX_OUTPUT_TOKENS,
    compact_tier2,
)
from pf_runner.contracts import (
    PF_STATE_DIRNAME,
    RUN_STATE_FILENAME,
    WORKERS_DIRNAME,
    Arm,
    RunMode,
    RunState,
    RunStatus,
)
from pf_runner.host_archive import archive, encode
from pf_runner.host_provider import DEFAULT_COMPACT_MAX_TOKENS, Provider
from pf_runner.metrics import _count_stale_mentions, collect_summary_metrics


def _make_run_state(run_dir: Path, *, arm: Arm = Arm.PF, run_id: str = "TB4-R1-4.3-PF-001") -> RunState:
    run_dir.mkdir(parents=True, exist_ok=True)
    rs = RunState(
        run_id=run_id,
        task_slug="biped-contact-dynamics",
        arm=arm,
        mode=RunMode.TRACK_A,
        status=RunStatus.COMPLETED,
        workers_count=3,
        model="deepseek-v4.1-flash",
        provider="opencode",
        git_commit_short="f2b990e",
    )
    (run_dir / RUN_STATE_FILENAME).write_text(rs.to_json(), encoding="utf-8")
    return rs


def _insert_receipt(
    db: sqlite3.Connection,
    logical_id: str,
    call_id: str,
    name: str,
    args: dict[str, Any],
    result: dict[str, Any],
) -> None:
    db.execute(
        "INSERT INTO receipts(logical_id, call_id, name, arguments, result) VALUES(?, ?, ?, ?, ?)",
        (logical_id, call_id, name, encode(args), encode(result)),
    )


def _make_tool_call(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


# ---------------------------------------------------------------------------
# 1. PF merge_conflicts operation-count semantics & honest stale mentions
# ---------------------------------------------------------------------------


def test_pf_merge_conflicts_uses_event_tables_and_ignores_live_path_row_counts(tmp_path: Path) -> None:
    run_dir = tmp_path / "pf-conflict-events"
    rs = _make_run_state(run_dir)
    store_path = run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME
    store_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(store_path))
    try:
        conn.executescript(
            """
            CREATE TABLE pf_sync_events(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                state TEXT NOT NULL
            );
            CREATE TABLE pf_conflict_events(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                op TEXT NOT NULL,
                conflict_count INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE pf_conflicts(
                session TEXT NOT NULL,
                path TEXT NOT NULL
            );
            """
        )
        # 1 sync conflict event + 1 publish conflict event = 2 operations in pf_conflict_events,
        # 1 conflict in pf_sync_events, and 5 live path rows in pf_conflicts.
        # Operation-count semantics MUST yield 2 (NOT 5!).
        conn.execute("INSERT INTO pf_sync_events(session_id, state) VALUES('w1', 'synced')")
        conn.execute("INSERT INTO pf_sync_events(session_id, state) VALUES('w1', 'conflict')")
        conn.execute("INSERT INTO pf_conflict_events(session_id, op, conflict_count) VALUES('w1', 'sync', 3)")
        conn.execute("INSERT INTO pf_conflict_events(session_id, op, conflict_count) VALUES('w2', 'publish', 2)")
        for i in range(5):
            conn.execute("INSERT INTO pf_conflicts(session, path) VALUES('w1', ?)", (f"file_{i}.py",))
        conn.commit()
    finally:
        conn.close()

    summary = collect_summary_metrics(run_dir, run_state=rs, wall_clock_ms=100)
    assert summary.collaboration.trunk_syncs == 2
    assert summary.collaboration.merge_conflicts == 2


def test_pf_merge_conflicts_counts_sync_events_even_when_live_conflicts_resolved(tmp_path: Path) -> None:
    run_dir = tmp_path / "pf-sync-only"
    rs = _make_run_state(run_dir)
    store_path = run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME
    store_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(store_path))
    try:
        conn.executescript(
            """
            CREATE TABLE pf_sync_events(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                state TEXT NOT NULL
            );
            CREATE TABLE pf_conflicts(
                session TEXT NOT NULL,
                path TEXT NOT NULL
            );
            """
        )
        for state in ("synced", "noop", "conflict", "conflict", "synced", "conflict"):
            conn.execute("INSERT INTO pf_sync_events(session_id, state) VALUES('w1', ?)", (state,))
        conn.commit()
    finally:
        conn.close()

    summary = collect_summary_metrics(run_dir, run_state=rs, wall_clock_ms=100)
    assert summary.collaboration.trunk_syncs == 5
    assert summary.collaboration.merge_conflicts == 3


def test_pf_merge_conflicts_expanded_receipt_regex_caps_at_one_per_receipt(tmp_path: Path) -> None:
    run_dir = tmp_path / "pf-receipt-regex"
    rs = _make_run_state(run_dir)
    w1_dir = run_dir / WORKERS_DIRNAME / "w1"
    with archive(w1_dir) as db, db:
        # Single receipt with multiple CONFLICT lines + sync header -> MUST count as +1, not +3!
        _insert_receipt(
            db,
            "L1",
            "c1",
            "bash",
            {"command": "pf sync"},
            {
                "exit_code": 1,
                "output": (
                    "sync: conflict (3 path(s)) | basis #1 -> head #2\n"
                    "CONFLICT (binary): model.bin | base=v1 | draft=v2 | public=v3\n"
                    "CONFLICT (delete/modify): old.py | base=v1 | draft=absent | public=v2\n"
                ),
            },
        )
        # Publish conflict header on a non-first line -> +1
        _insert_receipt(
            db,
            "L1",
            "c2",
            "bash",
            {"command": "pf publish -m 'x'"},
            {
                "exit_code": 1,
                "output": "[notice]\npublish: conflict (1 path(s)) | basis #2 -> head #3\n",
            },
        )
        # Additional PF conflict kinds -> +1 each
        for idx, kind in enumerate(("type", "mode", "link target", "directory/file"), start=3):
            _insert_receipt(
                db,
                "L1",
                f"c{idx}",
                "bash",
                {"command": "pf sync"},
                {"exit_code": 1, "output": f"CONFLICT ({kind}): item_{idx}\n"},
            )
        # Non-conflict output -> +0
        _insert_receipt(
            db,
            "L1",
            "c9",
            "bash",
            {"command": "pf status"},
            {"exit_code": 0, "output": "CONFLICTS: none\n"},
        )

    summary = collect_summary_metrics(run_dir, run_state=rs, wall_clock_ms=100)
    assert summary.collaboration.merge_conflicts == 6


def test_pf_merge_conflicts_legacy_db_fallback_without_event_tables(tmp_path: Path) -> None:
    run_dir = tmp_path / "pf-legacy-db"
    rs = _make_run_state(run_dir)
    store_path = run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME
    store_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(store_path))
    try:
        conn.execute("CREATE TABLE pf_conflicts(session TEXT NOT NULL, path TEXT NOT NULL)")
        # 4 live path rows in a legacy DB without event tables -> fallback caps at 1 operation.
        for i in range(4):
            conn.execute("INSERT INTO pf_conflicts(session, path) VALUES('w1', ?)", (f"p{i}.py",))
        conn.commit()
    finally:
        conn.close()

    summary = collect_summary_metrics(run_dir, run_state=rs, wall_clock_ms=100)
    assert summary.collaboration.merge_conflicts == 1


def test_honest_count_stale_mentions_ignores_truncated_top_counters() -> None:
    truncated = (
        "session: w2 | basis: #8 | head: #8\n"
        "drafts: 8 | stale_artifacts: 2 | stale_commands: 10 | stale_tests: 4\n"
        "DRAFTS (8):\n"
        "  results/run.npz@v4\n"
    )
    assert _count_stale_mentions(truncated) == (0, 0)

    rendered = (
        "drafts: 8 | stale_artifacts: 2 | stale_commands: 10\n"
        "STALE ARTIFACTS (2):\n"
        "  results/run.npz@v4\n"
        "STALE COMMANDS (1):\n"
        "  act_1: python3 sim.py\n"
        "STALE TESTS (1):\n"
        "  act_2: pytest\n"
    )
    assert _count_stale_mentions(rendered) == (1, 2)


# ---------------------------------------------------------------------------
# 2. Tier 2 compaction hardening (16384 max_out, low effort, empty fallback, single user msg)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("provider", "expected_effort_path"),
    [
        (Provider.opencode_deepseek_v41_flash(), ("chat_completions", "reasoning_effort", "max_tokens")),
        (Provider.openai_gpt_62_sol(), ("responses", "reasoning", "max_output_tokens")),
    ],
)
def test_compact_tier2_uses_low_reasoning_effort_and_16384_max_output(
    tmp_path: Path,
    provider: Provider,
    expected_effort_path: tuple[str, str, str],
) -> None:
    assert DEFAULT_COMPACTION_MAX_OUTPUT_TOKENS == 16_384
    protocol, effort_key, max_tok_key = expected_effort_path
    orig_effort = provider.reasoning_effort
    captured: list[tuple[Provider, dict[str, Any]]] = []

    def mock_transport(prov: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        captured.append((prov, json.loads(body)))
        observed["http_status"] = 200
        observed["done"] = True
        observed["finish"] = "stop"
        observed["usage"] = {"prompt_tokens": 200, "completion_tokens": 80}
        return {
            "role": "assistant",
            "content": (
                "## 当前目标与子单\n- Goal A\n\n"
                "## 已完成改动与产物\n- app.py\n\n"
                "## 已验证通过与失败项\n- pytest ok\n\n"
                "## 已排除的死胡同与约束\n- none\n\n"
                "## 未决问题与下一步\n- finish\n"
            ),
        }

    msgs = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "Solve task"},
        {"role": "assistant", "content": "Working"},
    ]
    with archive(tmp_path / f"sess-{protocol}") as db:
        res = compact_tier2(
            msgs,
            provider,
            session_id=f"s-{protocol}",
            db=db,
            snapshot_callback=lambda: "[Arm: pf]\n### pf status\nsession: w1",
            transport=mock_transport,
        )

    assert len(captured) == 1
    used_prov, req_json = captured[0]
    assert provider.reasoning_effort == orig_effort  # Original provider untouched
    assert used_prov.reasoning_effort == "low"
    assert used_prov.protocol == provider.protocol
    assert used_prov.endpoint == provider.endpoint
    assert used_prov.api_key_env == provider.api_key_env
    assert req_json[max_tok_key] == 16_384
    if protocol == "chat_completions":
        assert req_json[effort_key] == "low"
    else:
        assert req_json[effort_key] == {"effort": "low"}

    # Merged single user message containing BOTH summary and workspace snapshot!
    assert res.messages[0] == {"role": "system", "content": "SYS"}
    assert res.messages[1]["role"] == "user"
    assert res.messages[1]["content"] == f"{res.summary_text}\n\n{res.workspace_snapshot}"
    # Verify NO consecutive user messages between summary and snapshot
    assert all(
        not (res.messages[i]["role"] == "user" and res.messages[i + 1]["role"] == "user")
        for i in range(len(res.messages) - 1)
        if i == 1 and len(res.messages) > 2 and res.messages[2]["role"] != "user"
    )


def test_compact_tier2_empty_summary_fallback_preserves_prior_summary_and_recent_tools(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    provider = replace(Provider.opencode_deepseek_v41_flash(), max_output_tokens=8_192)
    captured_max_tokens: list[int] = []

    def empty_transport(_prov: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        captured_max_tokens.append(json.loads(body)["max_tokens"])
        observed["http_status"] = 200
        observed["done"] = True
        observed["finish"] = "length"
        observed["usage"] = {"prompt_tokens": 1_000, "completion_tokens": 8_192}
        return {"role": "assistant", "content": "   \n\t  ", "reasoning_content": "long thinking..."}

    # Case 1: First compaction (no prior summary) -> preserves task + write/edit paths + bash results.
    msgs_first = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "Implement biped jump controller in submission/jump.py"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_make_tool_call("c1", "write_file", {"path": "submission/jump.py", "content": "x = 1"})],
        },
        {"role": "tool", "tool_call_id": "c1", "content": encode({"path": "submission/jump.py", "bytes_written": 5})},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_make_tool_call("c2", "bash", {"command": "pytest -q tests/test_jump.py"})],
        },
        {"role": "tool", "tool_call_id": "c2", "content": encode({"exit_code": 1, "output": "AssertionError"})},
    ]

    with caplog.at_level(logging.WARNING), archive(tmp_path / "sess-empty-1") as db1:
        res1 = compact_tier2(
            msgs_first,
            provider,
            session_id="s-empty-1",
            db=db1,
            snapshot_callback=lambda: "[Arm: git]\n### git status -s\n M submission/jump.py",
            transport=empty_transport,
        )
        ev1 = json.loads(
            db1.execute("SELECT detail FROM events WHERE kind='compaction_tier2'").fetchone()["detail"]
        )

    assert captured_max_tokens == [8_192]  # Capped by provider.max_output_tokens < 16_384
    assert not all(v.strip() == "- (无)" for v in res1.sections.values())
    assert "Implement biped jump controller" in res1.sections[COMPACTION_SECTION_TITLES[0]]
    assert "submission/jump.py" in res1.sections[COMPACTION_SECTION_TITLES[1]]
    assert "pytest -q tests/test_jump.py" in res1.sections[COMPACTION_SECTION_TITLES[2]]
    assert "exit=1" in res1.sections[COMPACTION_SECTION_TITLES[3]]
    assert "Fallback Notice" in res1.sections[COMPACTION_SECTION_TITLES[4]]
    assert ev1["empty_summary_fallback"] is True
    assert "fallback_note" in ev1
    assert any("empty summary content" in rec.message for rec in caplog.records)

    # Case 2: Subsequent compaction where a prior merged summary+snapshot message exists.
    prior_merged_user = {
        "role": "user",
        "content": (
            "[Compacted Session Handoff Summary]\n\n"
            "## 当前目标与子单\n- Claimed t3: stabilize jump landing\n\n"
            "## 已完成改动与产物\n- submission/biped_core.py@v6\n\n"
            "## 已验证通过与失败项\n- smoke test passed\n\n"
            "## 已排除的死胡同与约束\n- dt=0.05 diverged\n\n"
            "## 未决问题与下一步\n- tune apex height\n\n"
            "[Host Objective Workspace Snapshot]\n"
            "OLD_SNAPSHOT_SHOULD_NOT_LEAK_INTO_SUMMARY"
        ),
    }
    msgs_second = [
        {"role": "system", "content": "SYS"},
        prior_merged_user,
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_make_tool_call("c3", "edit_file", {"path": "submission/jump.py"})],
        },
        {"role": "tool", "tool_call_id": "c3", "content": encode({"path": "submission/jump.py", "replacements": 1})},
    ]
    with archive(tmp_path / "sess-empty-2") as db2:
        res2 = compact_tier2(
            msgs_second,
            provider,
            session_id="s-empty-2",
            db=db2,
            snapshot_callback=lambda: "[Arm: pf]\n### pf status\nFRESH_SNAPSHOT",
            transport=empty_transport,
        )

    assert "Claimed t3: stabilize jump landing" in res2.sections[COMPACTION_SECTION_TITLES[0]]
    assert "submission/biped_core.py@v6" in res2.sections[COMPACTION_SECTION_TITLES[1]]
    assert "submission/jump.py" in res2.sections[COMPACTION_SECTION_TITLES[1]]
    assert "dt=0.05 diverged" in res2.sections[COMPACTION_SECTION_TITLES[3]]
    assert "OLD_SNAPSHOT_SHOULD_NOT_LEAK_INTO_SUMMARY" not in res2.summary_text
    assert "FRESH_SNAPSHOT" in res2.messages[1]["content"]


# ---------------------------------------------------------------------------
# 3. Provider effective_compact_threshold_tokens 220K cap
# ---------------------------------------------------------------------------


def test_provider_effective_compact_threshold_220k_cap_and_overrides() -> None:
    assert DEFAULT_COMPACT_MAX_TOKENS == 220_000

    p_200k = Provider.opencode_deepseek_v41_flash(context_window=200_000)
    assert p_200k.effective_compact_threshold_tokens == 140_000

    p_1m_chat = Provider.opencode_deepseek_v41_flash(context_window=1_000_000)
    assert p_1m_chat.effective_compact_threshold_tokens == 220_000

    p_1m_resp = Provider.openai_gpt_62_sol(context_window=1_000_000)
    assert p_1m_resp.effective_compact_threshold_tokens == 220_000

    p_explicit_low = Provider.opencode_deepseek_v41_flash(context_window=1_000_000, compact_threshold_tokens=64_000)
    assert p_explicit_low.effective_compact_threshold_tokens == 64_000

    p_explicit_high = Provider.opencode_deepseek_v41_flash(context_window=1_000_000, compact_threshold_tokens=350_000)
    assert p_explicit_high.effective_compact_threshold_tokens == 350_000
