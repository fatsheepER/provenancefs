"""Unit & regression tests for TB4-R3-3.4 ledger CLI attribution and board/prompt UX fixes.

Covers:
1. `pf_runner/ledger.py` compound-bash CLI duration attribution (Bug A):
   - Pure single-family CLI commands (including `cd`, `echo`, `true`, redirects, subshells,
     wrappers, and piped `head`/`tail`/`wc` sinks) attribute receipt duration once per receipt.
   - Compound commands mixed with arbitrary commands (`python`, `pytest`, `cat`, `diff`, `ls`,
     standalone `head`/`tail`, etc.) or multiple CLI families (`pf` + `board`, `board` + `git`)
     still count calls in `cli_calls_by_family` but set `duration_attributed=False` and do NOT
     inflate `cli_exec_ms_by_family`.
2. `pf_runner/ledger.py` piped/chained CLI error detection (Bug B):
   - Preserves objective bash `exit_code` while recording deterministic `cli_error` and
     `exit_code_masked` when piped/chained `board`/`pf`/`git` commands emit their deterministic
     error prefix or JSON error payload under bash `exit_code == 0`, with zero false positives
     on raw file contents (`pf show`/`pf cat`), `pf run`, or multi-line successful notes.
3. Prompt/Help Friction #1 (`board note` 1200-char limit):
   - N=3 `Peer Collaboration` prompt documents `<= 1200 chars` symmetrically across Git and PF
     (with zero leakage into N=1).
   - `free_board.py` CLI help concisely states `max <N> chars` across `note`, `wait`, `ready`,
     `wake`, and `finalize`.
4. Prompt/UX Friction #2 (`board status` `in_flight_writes` disambiguation):
   - `board status` displays `trunk: <ver> (in_flight_writes: <N>)` instead of `(in_flight: <N>)`,
     eliminating collision with PF's `IN-FLIGHT` unpublished peer draft banner while preserving
     JSON fields unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from pf_runner.contracts import (
    DEFAULT_BOARD_NOTE_MAX_CHARS,
    RUN_STATE_FILENAME,
    SESSION_DB_FILENAME,
    WORKERS_DIRNAME,
    Arm,
    RunMode,
    RunState,
    RunStatus,
    SummaryMetrics,
    WorkerStateSnapshot,
    WorkerStatus,
)
from pf_runner.free_board import (
    FreeCollabBoardService,
    dispatch_free_collab_cli,
    format_free_help_text,
)
from pf_runner.host_archive import archive, encode, finish_attempt, save, start_attempt
from pf_runner.ledger import collect_session_traceability, extract_shell_cli_invocations
from pf_runner.level1_prompts import (
    assemble_group_initial_messages,
    build_free_collab_task_prompt,
    build_shared_collaboration_boundary,
)
from pf_runner.metrics import collect_summary_metrics


def _make_session_with_receipts(
    tmp_path: Path,
    receipts: list[tuple[str, str, str, dict[str, Any], dict[str, Any]]],
    *,
    worker_id: str = "w1",
) -> Path:
    sess_dir = tmp_path / WORKERS_DIRNAME / worker_id
    with archive(sess_dir) as db, db:
        body = encode({"model": "gpt-6.2-sol", "messages": [{"role": "user", "content": "run"}]})
        att_id, _ = start_attempt(db, "lid_1", body, {"provider": "openai", "model": "gpt-6.2-sol"}, now=100.0)
        finish_attempt(
            db,
            att_id,
            1.0,
            "ok",
            {
                "http_status": 200,
                "done": True,
                "finish": "stop",
                "model": "gpt-6.2-sol",
                "usage": {"input_tokens": 100, "output_tokens": 20, "cost": 0.001},
            },
            response={"role": "assistant", "content": "done"},
        )
        for lid, cid, name, args, res in receipts:
            db.execute(
                "INSERT INTO receipts(logical_id, call_id, name, arguments, result) VALUES(?, ?, ?, ?, ?)",
                (lid, cid, name, encode(args), encode(res)),
            )
        save(db, {"id": worker_id, "phase": "complete", "turns": 1})
    return sess_dir / SESSION_DB_FILENAME


# ---------------------------------------------------------------------------
# 1. Ledger Bug A: Compound-bash CLI duration attribution
# ---------------------------------------------------------------------------


def test_ledger_pure_cli_commands_attribute_duration_once_per_receipt(tmp_path: Path) -> None:
    db_path = _make_session_with_receipts(
        tmp_path,
        [
            # Pure PF with cd, redirects, pipe sinks (head/wc), echo, and two PF calls -> 109ms once.
            (
                "lid_1",
                "c1",
                "bash",
                {"command": "cd /app && pf diff 2>&1 | head -80; echo ---; pf status 2>/dev/null | wc -l"},
                {"exit_code": 0, "output": "ok\n", "duration_ms": 109},
            ),
            # Pure PF inside subshell parens piped with |& into tail -> 55ms.
            (
                "lid_1",
                "c2",
                "bash",
                {"command": "(cd /app && pf publish -m 'fix') |& tail -5"},
                {"exit_code": 0, "output": "published #2\n", "duration_ms": 55},
            ),
            # Pure board with timeout wrapper, head sink, and echo exit -> 6ms.
            (
                "lid_1",
                "c3",
                "bash",
                {"command": 'timeout 60 board wait -m "waiting" 2>&1 | head -60; echo "exit:$?"'},
                {"exit_code": 0, "output": "wait: w1\nexit:0\n", "duration_ms": 6},
            ),
            # Pure board with || true -> 4ms.
            (
                "lid_1",
                "c4",
                "bash",
                {"command": "board status 2>/dev/null || true"},
                {"exit_code": 0, "output": "phase: running\n", "duration_ms": 4},
            ),
            # Pure git with env wrapper -> 12ms.
            (
                "lid_1",
                "c5",
                "bash",
                {"command": "FOO=1 env BAR=2 git -C /app status -sb"},
                {"exit_code": 0, "output": "## main\n", "duration_ms": 12},
            ),
        ],
    )

    tr = collect_session_traceability(db_path, worker_id="w1")
    assert tr["cli_calls_by_family"] == {"board": 2, "git": 1, "pf": 3}
    assert tr["cli_exec_ms_by_family"] == {"board": 10, "git": 12, "pf": 164}
    assert all(inv["duration_attributed"] is True for inv in tr["cli_invocations"])


def test_ledger_compound_and_multi_family_commands_do_not_inflate_cli_duration(tmp_path: Path) -> None:
    db_path = _make_session_with_receipts(
        tmp_path,
        [
            # Exact TB4-R3-3.4 inflation case: PF + Python test suite (2018ms).
            (
                "lid_1",
                "c_py",
                "bash",
                {
                    "command": (
                        "cd /app && pf status 2>/dev/null | head -10; echo ---; "
                        "cd /tmp/wtest && python test_recovery.py && python test_engine.py 2>&1 | tail -3"
                    )
                },
                {"exit_code": 0, "output": "ALL PASS\n", "duration_ms": 2018},
            ),
            # Compound with pytest / cat / diff / ls / standalone head (not piped).
            (
                "lid_1",
                "c_pytest",
                "bash",
                {"command": "pf status && pytest -q"},
                {"exit_code": 0, "output": "5 passed\n", "duration_ms": 1400},
            ),
            (
                "lid_1",
                "c_cat",
                "bash",
                {"command": "pf diff | cat"},
                {"exit_code": 0, "output": "diff\n", "duration_ms": 80},
            ),
            (
                "lid_1",
                "c_diff",
                "bash",
                {"command": "pf status && diff -u a.py b.py"},
                {"exit_code": 0, "output": "", "duration_ms": 90},
            ),
            (
                "lid_1",
                "c_standalone_head",
                "bash",
                {"command": "head -100 big.log && pf status"},
                {"exit_code": 0, "output": "clean\n", "duration_ms": 70},
            ),
            # Multi-family command (pf + board): must NOT attribute 58ms to both pf and board.
            (
                "lid_1",
                "c_multi",
                "bash",
                {"command": "cd /app && pf status --all 2>&1 | head -40; echo ---; board status --full 2>&1 | head -120"},
                {"exit_code": 0, "output": "ok\n", "duration_ms": 58},
            ),
            # Unclosed quote fallback: must not crash and must not attribute duration.
            (
                "lid_1",
                "c_unclosed",
                "bash",
                {"command": 'board note "unclosed quote'},
                {"exit_code": 2, "output": "syntax error\n", "duration_ms": 30},
            ),
            # One pure PF command to confirm attribution still works alongside excluded ones.
            (
                "lid_1",
                "c_pure",
                "bash",
                {"command": "cd /app && pf status"},
                {"exit_code": 0, "output": "clean\n", "duration_ms": 54},
            ),
        ],
    )

    tr = collect_session_traceability(db_path, worker_id="w1")
    assert tr["cli_calls_by_family"] == {"board": 2, "pf": 7}
    assert tr["cli_exec_ms_by_family"] == {"pf": 54}

    by_cid = {}
    for inv in tr["cli_invocations"]:
        by_cid.setdefault(inv["call_id"], []).append(inv)
    assert by_cid["c_py"][0]["duration_attributed"] is False
    assert by_cid["c_py"][0]["duration_ms"] == 2018
    assert by_cid["c_pytest"][0]["duration_attributed"] is False
    assert by_cid["c_cat"][0]["duration_attributed"] is False
    assert by_cid["c_diff"][0]["duration_attributed"] is False
    assert by_cid["c_standalone_head"][0]["duration_attributed"] is False
    assert all(item["duration_attributed"] is False for item in by_cid["c_multi"])
    assert by_cid["c_unclosed"][0]["duration_attributed"] is False
    assert by_cid["c_pure"][0]["duration_attributed"] is True


def test_extract_shell_cli_invocations_handles_redirections_cleanly() -> None:
    assert extract_shell_cli_invocations("pf 2>/dev/null") == [("pf", "bare")]
    assert extract_shell_cli_invocations("2>/dev/null pf status 2>&1 | head -5") == [("pf", "status")]
    assert extract_shell_cli_invocations("pf status >/dev/null 2>&1 && board status |& tail -2") == [
        ("pf", "status"),
        ("board", "status"),
    ]


# ---------------------------------------------------------------------------
# 2. Ledger Bug B: Piped & chained CLI error masking detection
# ---------------------------------------------------------------------------


def test_ledger_detects_piped_and_chained_cli_errors_without_false_positives(tmp_path: Path) -> None:
    db_path = _make_session_with_receipts(
        tmp_path,
        [
            # 1. Exact TB4-R3-3.4 piped board note >1200-char failure masked as exit_code=0.
            (
                "lid_1",
                "c_board_piped_err",
                "bash",
                {"command": 'cd /app && board note "long..." 2>&1 | tail -2'},
                {
                    "exit_code": 0,
                    "output": (
                        "error: note exceeds 1200 character limit (got 1578 chars)\n"
                        "help: Keep notes short (<= 1200 characters) and attachment-free\n"
                    ),
                    "duration_ms": 4,
                },
            ),
            # 2. Piped board --json error masked as exit_code=0.
            (
                "lid_1",
                "c_board_json_err",
                "bash",
                {"command": 'board note "long..." --json 2>&1 | head -1'},
                {
                    "exit_code": 0,
                    "output": '{"error":"note exceeds 1200 character limit","error_code":"note_too_long"}\n',
                    "duration_ms": 5,
                },
            ),
            # 3. Piped board error preceded by [BOARD NOTICE].
            (
                "lid_1",
                "c_board_notice_err",
                "bash",
                {"command": 'board finalize --epoch 1 2>&1 | head -5'},
                {
                    "exit_code": 0,
                    "output": (
                        "[BOARD NOTICE] Trunk updated to pub:3\n"
                        "error: stale acceptance epoch 1\n"
                        "help: Run `board status`\n"
                    ),
                    "duration_ms": 5,
                },
            ),
            # 4. Piped board note SUCCEEDING (even with multiline body containing `error: `) -> NO false positive!
            (
                "lid_1",
                "c_board_ok_multiline",
                "bash",
                {"command": 'cd /app && board note "summary:\nerror: none found" 2>&1 | head -5'},
                {
                    "exit_code": 0,
                    "output": 'note: seq #1 (by w1) "summary:\nerror: none found"\n',
                    "duration_ms": 5,
                },
            ),
            # 5. Direct unpiped board failure -> cli_error=True, exit_code_masked=False.
            (
                "lid_1",
                "c_board_direct_err",
                "bash",
                {"command": 'board note "too long"'},
                {"exit_code": 1, "output": "error: note exceeds 1200 character limit\n", "duration_ms": 4},
            ),
            # 6. Chained pf diff where first fails and last succeeds -> only masked earlier segment flagged!
            (
                "lid_1",
                "c_pf_chain",
                "bash",
                {"command": "cd /app && pf diff a.py@v1 a.py@v2; pf diff b.py@v1 b.py@v2"},
                {
                    "exit_code": 0,
                    "output": (
                        "error: unknown file or version 'a.py@v2' in session 'w1'\n"
                        "b.py@v1 -> b.py@v2  +1/-0\n"
                        "+x = 2\n"
                    ),
                    "duration_ms": 100,
                },
            ),
            # 7. Piped `pf show` printing raw YAML file containing `error: bar` -> NO false positive!
            (
                "lid_1",
                "c_pf_show_yaml",
                "bash",
                {"command": "cd /app && pf show cfg.yaml@v1 | head -20"},
                {"exit_code": 0, "output": "name: demo\nerror: bar\n", "duration_ms": 50},
            ),
            # 8. Piped `pf show` failing with pure CLI error block -> flagged!
            (
                "lid_1",
                "c_pf_show_err",
                "bash",
                {"command": "cd /app && pf show missing.py@v9 2>&1 | head -5"},
                {"exit_code": 0, "output": "error: unknown file or version 'missing.py@v9'\n", "duration_ms": 48},
            ),
            # 9. Piped `pf run` where child command prints `error: ...` -> NEVER guessed as CLI error!
            (
                "lid_1",
                "c_pf_run",
                "bash",
                {"command": "pf run -- check_script | tail -5"},
                {"exit_code": 0, "output": "error: child check failed\n", "duration_ms": 120},
            ),
            # 10. Piped `git status` failing with `fatal:` -> flagged symmetrically!
            (
                "lid_1",
                "c_git_fatal",
                "bash",
                {"command": "cd /app && git status 2>&1 | head -5"},
                {"exit_code": 0, "output": "fatal: not a git repository\n", "duration_ms": 8},
            ),
            # 11. Compound `pf status && python failing.py` exiting 1 due to python -> NOT a PF cli_error!
            (
                "lid_1",
                "c_compound_py_fail",
                "bash",
                {"command": "cd /app && pf status && python failing.py"},
                {"exit_code": 1, "output": "AssertionError: boom\n", "duration_ms": 300},
            ),
        ],
    )

    tr = collect_session_traceability(db_path, worker_id="w1")
    by_cid: dict[str, list[dict[str, Any]]] = {}
    for inv in tr["cli_invocations"]:
        by_cid.setdefault(inv["call_id"], []).append(inv)

    assert by_cid["c_board_piped_err"][0]["exit_code"] == 0
    assert by_cid["c_board_piped_err"][0]["cli_error"] is True
    assert by_cid["c_board_piped_err"][0]["exit_code_masked"] is True
    assert by_cid["c_board_piped_err"][0]["duration_attributed"] is True

    assert by_cid["c_board_json_err"][0]["cli_error"] is True
    assert by_cid["c_board_json_err"][0]["exit_code_masked"] is True

    assert by_cid["c_board_notice_err"][0]["cli_error"] is True
    assert by_cid["c_board_notice_err"][0]["exit_code_masked"] is True

    assert by_cid["c_board_ok_multiline"][0]["cli_error"] is False
    assert by_cid["c_board_ok_multiline"][0]["exit_code_masked"] is False

    assert by_cid["c_board_direct_err"][0]["exit_code"] == 1
    assert by_cid["c_board_direct_err"][0]["cli_error"] is True
    assert by_cid["c_board_direct_err"][0]["exit_code_masked"] is False

    assert len(by_cid["c_pf_chain"]) == 2
    assert by_cid["c_pf_chain"][0]["cli_error"] is True
    assert by_cid["c_pf_chain"][0]["exit_code_masked"] is True
    assert by_cid["c_pf_chain"][1]["cli_error"] is False
    assert by_cid["c_pf_chain"][1]["exit_code_masked"] is False

    assert by_cid["c_pf_show_yaml"][0]["cli_error"] is False
    assert by_cid["c_pf_show_yaml"][0]["exit_code_masked"] is False

    assert by_cid["c_pf_show_err"][0]["cli_error"] is True
    assert by_cid["c_pf_show_err"][0]["exit_code_masked"] is True

    assert by_cid["c_pf_run"][0]["cli_error"] is False
    assert by_cid["c_pf_run"][0]["exit_code_masked"] is False

    assert by_cid["c_git_fatal"][0]["cli_error"] is True
    assert by_cid["c_git_fatal"][0]["exit_code_masked"] is True

    assert by_cid["c_compound_py_fail"][0]["exit_code"] == 1
    assert by_cid["c_compound_py_fail"][0]["duration_attributed"] is False
    assert by_cid["c_compound_py_fail"][0]["cli_error"] is False
    assert by_cid["c_compound_py_fail"][0]["exit_code_masked"] is False

    # End-to-end SummaryMetrics JSON round-trip with new cli_invocations fields.
    state = RunState(
        run_id="TB4-R3-3.4-unit-n1-PF-001",
        task_slug="unit-demo",
        arm=Arm.PF,
        mode=RunMode.SINGLE,
        status=RunStatus.COMPLETED,
        workers_count=1,
        model="gpt-6.2-sol",
        provider="openai",
        git_commit_short="abcdef0",
        started_at="2026-12-16T00:00:00Z",
        ended_at="2026-12-16T00:01:00Z",
        workers=(WorkerStateSnapshot(worker_id="w1", session_id="w1", status=WorkerStatus.DONE, turns=1),),
    )
    (tmp_path / RUN_STATE_FILENAME).write_text(state.to_json(), encoding="utf-8")
    summary = collect_summary_metrics(tmp_path)
    assert SummaryMetrics.from_json(summary.to_json()) == summary


# ---------------------------------------------------------------------------
# 3. Prompt / Help Friction #1: `board note` & `-m` 1200-char limit
# ---------------------------------------------------------------------------


def test_level1_prompts_document_board_1200_char_limit_symmetrically(tmp_path: Path) -> None:
    spec = SimpleNamespace(
        slug="demo-task",
        task_dir=tmp_path,
        instruction_text="Implement feature X.",
        workdir="/app",
        artifacts=(),
    )

    n3_git = assemble_group_initial_messages(spec, arm=Arm.GIT, workers_count=3)
    n3_pf = assemble_group_initial_messages(spec, arm=Arm.PF, workers_count=3)
    assert n3_git[1] == n3_pf[1]  # 100% byte-for-byte symmetric across Git and PF

    expected_limit = f"<= {DEFAULT_BOARD_NOTE_MAX_CHARS} chars"
    assert expected_limit in n3_git[1]["content"]
    assert expected_limit in build_shared_collaboration_boundary(workdir="/app", workers_count=3)
    assert expected_limit in build_free_collab_task_prompt(spec, workers_count=3)

    # N=1 has ZERO board or 1200-char text.
    n1_git = assemble_group_initial_messages(spec, arm=Arm.GIT, workers_count=1)
    n1_pf = assemble_group_initial_messages(spec, arm=Arm.PF, workers_count=1)
    assert n1_git[1] == n1_pf[1]
    assert "1200" not in n1_git[1]["content"]
    assert "board" not in n1_git[1]["content"].lower()


def test_free_board_help_texts_state_max_char_limit_for_all_message_subcommands(tmp_path: Path) -> None:
    top = format_free_help_text(None)
    assert f"max {DEFAULT_BOARD_NOTE_MAX_CHARS} chars" in top

    for subcmd in ("note", "wait", "ready", "wake", "finalize"):
        default_help = format_free_help_text(subcmd)
        assert f"max {DEFAULT_BOARD_NOTE_MAX_CHARS} chars" in default_help, subcmd
        custom_help = format_free_help_text(subcmd, max_note_chars=500)
        assert "max 500 chars" in custom_help, subcmd

    board = FreeCollabBoardService(
        tmp_path / "board.sqlite3",
        run_id="TB4-R3-3.4-help-n3-PF-001",
        worker_ids=["w1", "w2", "w3"],
        max_note_chars=900,
    )
    try:
        for subcmd in ("note", "wait", "ready", "wake", "finalize"):
            resp = dispatch_free_collab_cli(board, [subcmd, "--help"], worker_id="w1")
            assert resp.exit_code == 0
            assert "max 900 chars" in resp.stdout
    finally:
        board.close()


# ---------------------------------------------------------------------------
# 4. Prompt / UX Friction #2: `board status` `in_flight_writes` label
# ---------------------------------------------------------------------------


def test_board_status_uses_in_flight_writes_label_without_pf_collision(tmp_path: Path) -> None:
    active_writes: list[dict[str, Any]] = []
    board = FreeCollabBoardService(
        tmp_path / "board.sqlite3",
        run_id="TB4-R3-3.4-status-n3-PF-001",
        worker_ids=["w1", "w2", "w3"],
        get_trunk_version_fn=lambda: "pub:2",
        get_in_flight_writes_fn=lambda: tuple(active_writes),
    )
    try:
        resp0 = dispatch_free_collab_cli(board, ["status"], worker_id="w1")
        assert resp0.exit_code == 0
        assert "trunk: pub:2 (in_flight_writes: 0)" in resp0.stdout
        assert "(in_flight:" not in resp0.stdout

        active_writes.append({"worker_id": "w2", "op": "publish"})
        resp1 = dispatch_free_collab_cli(board, ["status"], worker_id="w1")
        assert resp1.exit_code == 0
        assert "trunk: pub:2 (in_flight_writes: 1)" in resp1.stdout
        assert "(in_flight:" not in resp1.stdout

        resp_json = dispatch_free_collab_cli(board, ["status", "--json"], worker_id="w1")
        assert resp_json.exit_code == 0
        payload = json.loads(resp_json.stdout)
        assert payload["in_flight_count"] == 1
        assert payload["in_flight_writes"] == [{"worker_id": "w2", "op": "publish"}]
    finally:
        board.close()
