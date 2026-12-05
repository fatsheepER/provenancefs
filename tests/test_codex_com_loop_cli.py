"""Tests for OpenAI Responses API tool placeholder normalization and CLI `--resume` config preservation."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import pf_runner.cli as cli_mod
from pf_runner.contracts import (
    DEFAULT_COMPACT_TAIL_TOKENS,
    SUMMARY_FILENAME,
    OutcomeMetrics,
    RunMode,
    RunState,
    RunStatus,
    SummaryMetrics,
    utc_now_iso,
)
from pf_runner.host_loop import (
    DEFAULT_HOST_NATIVE_BIN_DIR,
    LocalToolWorkspace,
    validate_tool_args,
)
from pf_runner.orchestrator import RUN_CONFIG_FILENAME, RunConfig, RunResult


def _make_fake_task_dir(tmp_path: Path, slug: str = "demo-task") -> Path:
    task_dir = tmp_path / slug
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "task.toml").write_text('[task]\nname = "demo-task"\n', encoding="utf-8")
    return task_dir


def _make_fake_run_result(cfg: RunConfig, *, task_slug: str = "demo-task") -> RunResult:
    rs = RunState(
        run_id=cfg.run_id,
        task_slug=task_slug,
        arm=cfg.arm,
        mode=RunMode.TRACK_A,
        status=RunStatus.COMPLETED,
        workers_count=cfg.workers_count,
        model=cfg.provider.model,
        provider=cfg.provider.provider,
        git_commit_short="abcdef1",
        wall_timeout_sec=cfg.wall_timeout_sec,
    )
    sm = SummaryMetrics(
        run_id=cfg.run_id,
        task_slug=task_slug,
        arm=cfg.arm,
        mode=RunMode.TRACK_A,
        status=RunStatus.COMPLETED,
        workers_count=cfg.workers_count,
        model=cfg.provider.model,
        provider=cfg.provider.provider,
        git_commit_short="abcdef1",
        started_at=utc_now_iso(),
        outcome=OutcomeMetrics(reward=1.0, verified=True, cap_reached=False),
    )
    return RunResult(
        run_dir=cfg.run_dir,
        run_state=rs,
        summary=sm,
        summary_path=cfg.run_dir / SUMMARY_FILENAME,
    )


# ---------------------------------------------------------------------------
# 1. `validate_tool_args()` — OpenAI Responses API nullable/placeholder inputs
# ---------------------------------------------------------------------------


def test_validate_edit_file_responses_placeholders_and_conflicts() -> None:
    # Single-edit mode with empty edits=[] placeholder -> drops edits, keeps old/new.
    c1 = validate_tool_args(
        "edit_file",
        {"path": "pkg/mod.py", "old": "a = 1", "new": "a = 2", "replace_all": False, "edits": []},
    )
    assert c1 == {"path": "pkg/mod.py", "old": "a = 1", "new": "a = 2", "replace_all": False}

    # Single-edit mode with nullable None optionals.
    c2 = validate_tool_args(
        "edit_file",
        {"path": "pkg/mod.py", "old": "a = 1", "new": "a = 2", "replace_all": None, "edits": None},
    )
    assert c2 == {"path": "pkg/mod.py", "old": "a = 1", "new": "a = 2"}

    # Legitimate single-edit deletion (new="") with edits=[] or edits=None.
    c_del_list = validate_tool_args(
        "edit_file",
        {"path": "pkg/mod.py", "old": "dead_code()\n", "new": "", "replace_all": False, "edits": []},
    )
    assert c_del_list == {"path": "pkg/mod.py", "old": "dead_code()\n", "new": "", "replace_all": False}

    c_del_null = validate_tool_args(
        "edit_file",
        {"path": "pkg/mod.py", "old": "dead_code()\n", "new": "", "replace_all": None, "edits": None},
    )
    assert c_del_null == {"path": "pkg/mod.py", "old": "dead_code()\n", "new": ""}

    # Multi-edit mode with empty old="" / new="" placeholders -> NOT a conflict; drops old/new.
    c_multi_empty = validate_tool_args(
        "edit_file",
        {
            "path": "pkg/mod.py",
            "old": "",
            "new": "",
            "replace_all": False,
            "edits": [
                {"old": "x = 1", "new": "x = 10", "replace_all": False},
                {"old": "y = 2", "new": "y = 20", "replace_all": None},
            ],
        },
    )
    assert c_multi_empty == {
        "path": "pkg/mod.py",
        "replace_all": False,
        "edits": [
            {"old": "x = 1", "new": "x = 10", "replace_all": False},
            {"old": "y = 2", "new": "y = 20"},
        ],
    }

    # Multi-edit mode with old=None / new=None and nested replace_all=None.
    c_multi_null = validate_tool_args(
        "edit_file",
        {
            "path": "pkg/mod.py",
            "old": None,
            "new": None,
            "replace_all": None,
            "edits": [{"old": "x = 1", "new": "x = 10", "replace_all": None}],
        },
    )
    assert c_multi_null == {
        "path": "pkg/mod.py",
        "edits": [{"old": "x = 1", "new": "x = 10"}],
    }

    # Real conflicts between non-empty old/new and non-empty edits MUST still be rejected.
    for conflict_payload in (
        {"path": "a.py", "old": "x", "new": "", "edits": [{"old": "a", "new": "b"}]},
        {"path": "a.py", "old": "", "new": "y", "edits": [{"old": "a", "new": "b"}]},
        {"path": "a.py", "old": "x", "new": "y", "edits": [{"old": "a", "new": "b"}]},
        {"path": "a.py", "old": "x", "new": None, "edits": [{"old": "a", "new": "b"}]},
    ):
        with pytest.raises(ValueError, match="Cannot combine 'edits' with top-level 'old'/'new'"):
            validate_tool_args("edit_file", conflict_payload)

    # Half single-edit payloads MUST be rejected.
    for half_payload in (
        {"path": "a.py", "old": "x", "edits": []},
        {"path": "a.py", "old": "x", "new": None, "edits": None},
        {"path": "a.py", "new": "y", "edits": []},
        {"path": "a.py", "old": None, "new": "y"},
        {"path": "a.py", "old": ""},
    ):
        with pytest.raises(ValueError, match="Single-edit mode requires both 'old' and 'new'"):
            validate_tool_args("edit_file", half_payload)

    # Empty old="" with non-empty new MUST be rejected cleanly.
    with pytest.raises(ValueError, match="old text must be non-empty"):
        validate_tool_args("edit_file", {"path": "a.py", "old": "", "new": "inserted", "edits": []})

    # Both old="" and new="" (with edits=[] or omitted) MUST be rejected.
    for empty_payload in (
        {"path": "a.py", "old": "", "new": "", "edits": []},
        {"path": "a.py", "old": "", "new": "", "edits": None},
        {"path": "a.py", "old": "", "new": ""},
        {"path": "a.py", "edits": []},
        {"path": "a.py", "old": None, "new": None, "edits": None},
        {"path": "a.py"},
    ):
        with pytest.raises(ValueError, match="Provide either \\('old', 'new'\\) or non-empty 'edits'"):
            validate_tool_args("edit_file", empty_payload)


def test_validate_search_and_glob_normalizes_optional_path_and_glob() -> None:
    # search_files: empty / whitespace-only path and glob are removed; None optionals stripped.
    assert validate_tool_args(
        "search_files",
        {
            "pattern": "foo",
            "path": "",
            "glob": "",
            "context_lines": None,
            "ignore_case": None,
            "max_results": None,
        },
    ) == {"pattern": "foo"}

    assert validate_tool_args(
        "search_files",
        {"pattern": "foo", "path": "   \t ", "glob": "   ", "ignore_case": True},
    ) == {"pattern": "foo", "ignore_case": True}

    assert validate_tool_args(
        "search_files",
        {"pattern": "foo", "path": "  pkg/sub  ", "glob": " *.py "},
    ) == {"pattern": "foo", "path": "pkg/sub", "glob": "*.py"}

    assert validate_tool_args(
        "search_files",
        {"pattern": "foo", "path": None, "glob": None},
    ) == {"pattern": "foo"}

    # glob_files: empty / whitespace-only path removed; non-empty stripped; None optionals stripped.
    assert validate_tool_args("glob_files", {"pattern": "**/*.py", "path": "", "max_results": None}) == {
        "pattern": "**/*.py",
    }
    assert validate_tool_args("glob_files", {"pattern": "**/*.py", "path": "   ", "max_results": 50}) == {
        "pattern": "**/*.py",
        "max_results": 50,
    }
    assert validate_tool_args("glob_files", {"pattern": "**/*.py", "path": " src/ "}) == {
        "pattern": "**/*.py",
        "path": "src/",
    }
    assert validate_tool_args("glob_files", {"pattern": "**/*.py", "path": None, "max_results": None}) == {
        "pattern": "**/*.py",
    }


def test_validate_other_tools_and_required_path_strictness() -> None:
    # bash
    assert validate_tool_args("bash", {"command": "echo hi"}) == {"command": "echo hi"}
    with pytest.raises(ValueError, match="Missing required argument"):
        validate_tool_args("bash", {"command": None})

    # read_file with nullable optionals
    assert validate_tool_args("read_file", {"path": "a.py", "start_line": None, "end_line": None}) == {
        "path": "a.py",
    }

    # write_file with empty content is valid
    assert validate_tool_args("write_file", {"path": "pkg/__init__.py", "content": ""}) == {
        "path": "pkg/__init__.py",
        "content": "",
    }

    # Required `path` on read_file / write_file / edit_file is NEVER silently dropped.
    assert validate_tool_args("read_file", {"path": ""})["path"] == ""
    assert validate_tool_args("write_file", {"path": "", "content": "hi"})["path"] == ""
    assert validate_tool_args("edit_file", {"path": "", "old": "a", "new": "b"})["path"] == ""

    for tool_name, payload in (
        ("read_file", {"path": None}),
        ("write_file", {"path": None, "content": "hi"}),
        ("edit_file", {"path": None, "old": "a", "new": "b"}),
    ):
        with pytest.raises(ValueError, match="Missing required argument"):
            validate_tool_args(tool_name, payload)


# ---------------------------------------------------------------------------
# 2. End-to-end through `LocalToolWorkspace` + real C11 `native/build/pf-fsop`
# ---------------------------------------------------------------------------


def test_local_workspace_e2e_all_six_tools_with_responses_placeholders(tmp_path: Path) -> None:
    fsop_bin = DEFAULT_HOST_NATIVE_BIN_DIR / "pf-fsop"
    if not fsop_bin.is_file():
        pytest.skip(f"C11 static binary not built: {fsop_bin}")

    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    ws = LocalToolWorkspace(ws_dir, fsop_bin=fsop_bin, trace_enabled=False)

    # 1. write_file (normal + empty content)
    w1 = ws.call("write_file", {"path": "pkg/demo.py", "content": "alpha = 1\nbeta = 2\ngamma = 3\n"})
    assert "error" not in w1 and w1["path"] == "pkg/demo.py"
    w2 = ws.call("write_file", {"path": "pkg/__init__.py", "content": ""})
    assert "error" not in w2 and w2["bytes_written"] == 0

    # 2a. edit_file single-edit with Responses full-field edits=[] placeholder
    e1 = ws.call(
        "edit_file",
        {"path": "pkg/demo.py", "old": "alpha = 1", "new": "alpha = 10", "replace_all": False, "edits": []},
    )
    assert "error" not in e1 and e1["replacements"] == 1

    # 2b. edit_file single-edit deletion (new="") with edits=[] placeholder
    e_del = ws.call(
        "edit_file",
        {"path": "pkg/demo.py", "old": "gamma = 3\n", "new": "", "replace_all": False, "edits": []},
    )
    assert "error" not in e_del and e_del["replacements"] == 1
    assert (ws_dir / "pkg/demo.py").read_text(encoding="utf-8") == "alpha = 10\nbeta = 2\n"

    # 2c. edit_file multi-edit with old="" / new="" placeholders and nested replace_all=None
    e_multi = ws.call(
        "edit_file",
        {
            "path": "pkg/demo.py",
            "old": "",
            "new": "",
            "replace_all": False,
            "edits": [
                {"old": "alpha = 10", "new": "alpha = 100", "replace_all": False},
                {"old": "beta = 2", "new": "beta = 200", "replace_all": None},
            ],
        },
    )
    assert "error" not in e_multi and e_multi["replacements"] == 2
    assert (ws_dir / "pkg/demo.py").read_text(encoding="utf-8") == "alpha = 100\nbeta = 200\n"

    # 2d. edit_file real conflict rejected with error dict
    e_conflict = ws.call(
        "edit_file",
        {"path": "pkg/demo.py", "old": "alpha = 100", "new": "", "edits": [{"old": "beta = 200", "new": "beta = 300"}]},
    )
    assert "error" in e_conflict and "Cannot combine" in e_conflict["error"]

    # 3. read_file with nullable start_line=None, end_line=None
    r = ws.call("read_file", {"path": "pkg/demo.py", "start_line": None, "end_line": None})
    assert "error" not in r
    assert "alpha = 100" in r["output"] and "beta = 200" in r["output"]

    # 4. search_files with empty & whitespace-only path/glob and nullable optionals
    s_empty = ws.call(
        "search_files",
        {
            "pattern": "beta = 200",
            "path": "",
            "glob": "",
            "context_lines": None,
            "ignore_case": None,
            "max_results": None,
        },
    )
    assert "error" not in s_empty and "pkg/demo.py" in s_empty["output"]

    s_spaces = ws.call(
        "search_files",
        {
            "pattern": "ALPHA = 100",
            "path": "   ",
            "glob": "   ",
            "context_lines": 0,
            "ignore_case": True,
            "max_results": 20,
        },
    )
    assert "error" not in s_spaces and "pkg/demo.py" in s_spaces["output"]

    # 5. glob_files with empty & whitespace-only path and nullable max_results
    g_empty = ws.call("glob_files", {"pattern": "**/*.py", "path": "", "max_results": None})
    assert "error" not in g_empty and "pkg/demo.py" in g_empty["output"]

    g_spaces = ws.call("glob_files", {"pattern": "*.py", "path": "  pkg  ", "max_results": 20})
    assert "error" not in g_spaces and "pkg/demo.py" in g_spaces["output"]

    # 6. bash
    b = ws.call("bash", {"command": "cat pkg/demo.py"})
    assert b["exit_code"] == 0 and "alpha = 100" in b["output"]

    # Required empty path on read_file / write_file / edit_file is strictly rejected.
    for tool_name, payload in (
        ("read_file", {"path": ""}),
        ("write_file", {"path": "", "content": "x"}),
        ("edit_file", {"path": "", "old": "a", "new": "b"}),
    ):
        err = ws.call(tool_name, payload)
        assert "error" in err and "Path must be non-empty" in err["error"]


# ---------------------------------------------------------------------------
# 3. `pf_runner/cli.py` — `--resume` preservation of reasoning_effort & compact_tail_tokens
# ---------------------------------------------------------------------------


def test_cli_parser_defaults_and_help_text() -> None:
    parser = cli_mod.build_parser()
    parsed = parser.parse_args(["--resume", "/tmp/run-x"])
    assert parsed.reasoning_effort is None
    assert parsed.compact_tail_tokens is None

    help_text = " ".join(parser.format_help().split())
    assert "high for DeepSeek" in help_text
    assert "medium for gpt-6.2-sol" in help_text
    assert str(DEFAULT_COMPACT_TAIL_TOKENS) in help_text


def test_cli_resume_restores_reasoning_effort_and_compact_tail_tokens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    run_dir = tmp_path / "TB4-R1-4.2-PF-001"
    run_dir.mkdir(parents=True)
    (run_dir / RUN_CONFIG_FILENAME).write_text(
        json.dumps(
            {
                "run_id": "TB4-R1-4.2-PF-001",
                "task_dir": str(task_dir),
                "arm": "pf",
                "workers_count": 3,
                "model": "gpt-6.2-sol",
                "reasoning_effort": "high",
                "compact_tail_tokens": 12_345,
            }
        ),
        encoding="utf-8",
    )

    captured: list[RunConfig] = []

    def _fake_run(cfg: RunConfig) -> RunResult:
        captured.append(cfg)
        return _make_fake_run_result(cfg)

    monkeypatch.setattr(cli_mod, "run_multi_worker", _fake_run)

    # 1. Resume without explicit flags -> restores reasoning_effort="high" (NOT downgraded to "medium")
    #    and custom compact_tail_tokens=12345.
    rc = cli_mod.main(["--resume", str(run_dir), "--json"])
    assert rc == 0
    assert len(captured) == 1
    cfg = captured[-1]
    assert cfg.provider.model == "gpt-6.2-sol"
    assert cfg.provider.protocol == "responses"
    assert cfg.provider.reasoning_effort == "high"
    assert cfg.provider.compact_tail_tokens == 12_345
    assert cfg.compact_tail_tokens == 12_345

    # 2. Explicit CLI flags still override saved run_config.json values.
    rc_override = cli_mod.main(
        [
            "--resume",
            str(run_dir),
            "--reasoning-effort",
            "low",
            "--compact-tail-tokens",
            "4096",
            "--json",
        ]
    )
    assert rc_override == 0
    cfg_ov = captured[-1]
    assert cfg_ov.provider.reasoning_effort == "low"
    assert cfg_ov.provider.compact_tail_tokens == 4096
    assert cfg_ov.compact_tail_tokens == 4096

    # 3. Saved compact_tail_tokens=0 is respected (not conflated with falsy missing value).
    (run_dir / RUN_CONFIG_FILENAME).write_text(
        json.dumps(
            {
                "run_id": "TB4-R1-4.2-PF-001",
                "task_dir": str(task_dir),
                "arm": "pf",
                "model": "gpt-6.2-sol",
                "reasoning_effort": "   ",
                "compact_tail_tokens": 0,
            }
        ),
        encoding="utf-8",
    )
    rc_zero = cli_mod.main(["--resume", str(run_dir), "--json"])
    assert rc_zero == 0
    cfg_zero = captured[-1]
    # Blank saved reasoning_effort falls back to gpt-6.2-sol preset default ("medium").
    assert cfg_zero.provider.reasoning_effort == "medium"
    assert cfg_zero.provider.compact_tail_tokens == 0
    assert cfg_zero.compact_tail_tokens == 0

    # 4. Missing/invalid saved fields fall back cleanly to preset defaults.
    (run_dir / RUN_CONFIG_FILENAME).write_text(
        json.dumps(
            {
                "run_id": "TB4-R1-4.2-PF-001",
                "task_dir": str(task_dir),
                "arm": "pf",
                "model": "gpt-6.2-sol",
                "reasoning_effort": None,
                "compact_tail_tokens": True,
            }
        ),
        encoding="utf-8",
    )
    rc_fallback = cli_mod.main(["--resume", str(run_dir), "--json"])
    assert rc_fallback == 0
    cfg_fb = captured[-1]
    assert cfg_fb.provider.reasoning_effort == "medium"
    assert cfg_fb.provider.compact_tail_tokens == DEFAULT_COMPACT_TAIL_TOKENS
    assert cfg_fb.compact_tail_tokens == DEFAULT_COMPACT_TAIL_TOKENS


def test_cli_fresh_run_and_silent_prefix_default_compact_tail_tokens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_dir = _make_fake_task_dir(tmp_path)
    captured_cfgs: list[RunConfig] = []

    def _fake_run(cfg: RunConfig) -> RunResult:
        captured_cfgs.append(cfg)
        return _make_fake_run_result(cfg)

    monkeypatch.setattr(cli_mod, "run_multi_worker", _fake_run)

    # Fresh Track A run without --compact-tail-tokens -> DEFAULT_COMPACT_TAIL_TOKENS
    rc = cli_mod.main(
        [
            "--task",
            str(task_dir),
            "--arm",
            "git",
            "--model",
            "gpt-6.2-sol",
            "--run-dir",
            str(tmp_path / "fresh-run"),
            "--json",
        ]
    )
    assert rc == 0
    fresh_cfg = captured_cfgs[-1]
    assert fresh_cfg.provider.reasoning_effort == "medium"
    assert fresh_cfg.provider.compact_tail_tokens == DEFAULT_COMPACT_TAIL_TOKENS
    assert fresh_cfg.compact_tail_tokens == DEFAULT_COMPACT_TAIL_TOKENS

    # Track B --mode silent-prefix without --compact-tail-tokens -> DEFAULT_COMPACT_TAIL_TOKENS (never None)
    captured_prefix: list[dict[str, Any]] = []

    def _fake_silent_prefix(**kwargs: Any) -> Any:
        captured_prefix.append(kwargs)
        return SimpleNamespace(manifest=SimpleNamespace(to_dict=lambda: {"checkpoint_id": "ckpt-1"}))

    monkeypatch.setattr(cli_mod, "run_silent_prefix", _fake_silent_prefix)
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    ckpt_dir = tmp_path / "ckpt"

    rc_prefix = cli_mod.main(
        [
            "--mode",
            "silent-prefix",
            "--source-dir",
            str(src_dir),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--model",
            "gpt-6.2-sol",
            "--fork-at-turns",
            "3",
        ]
    )
    assert rc_prefix == 0
    assert len(captured_prefix) == 1
    assert captured_prefix[0]["compact_tail_tokens"] == DEFAULT_COMPACT_TAIL_TOKENS
    assert captured_prefix[0]["provider"].compact_tail_tokens == DEFAULT_COMPACT_TAIL_TOKENS
    assert captured_prefix[0]["provider"].reasoning_effort == "medium"

    # Track B --mode silent-prefix with explicit --compact-tail-tokens -> passes explicit override.
    rc_prefix_ov = cli_mod.main(
        [
            "--mode",
            "silent-prefix",
            "--source-dir",
            str(src_dir),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--model",
            "gpt-6.2-sol",
            "--reasoning-effort",
            "high",
            "--compact-tail-tokens",
            "7777",
            "--fork-at-turns",
            "3",
        ]
    )
    assert rc_prefix_ov == 0
    assert captured_prefix[1]["compact_tail_tokens"] == 7777
    assert captured_prefix[1]["provider"].compact_tail_tokens == 7777
    assert captured_prefix[1]["provider"].reasoning_effort == "high"
