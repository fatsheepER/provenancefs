"""Unit tests for R8 concise `pf` CLI error hints and `pf help` ergonomics."""

from __future__ import annotations

import json
from dataclasses import dataclass

import pytest

from pf_core.cli import _SUB_HELP, _TOP_HELP, VALID_COMMANDS, PFCliDispatcher


@dataclass
class _StubRunner:
    workspace_root: str = "/workspace"
    session: str = "w1"
    store: object | None = None
    boundary: object | None = None


def _dispatcher() -> PFCliDispatcher:
    return PFCliDispatcher(_StubRunner())


def _tail(text: str, n: int = 4) -> list[str]:
    return text.splitlines()[-n:]


# ---------------------------------------------------------------------------
# 1. `pf board ...` targeted misuse hint (PF-004 r#134-r#138 regression)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "argv",
    [
        ["board"],
        ["board", "list"],
        ["board", "note", "Claimed t1; working on parser"],
        ["board", "claim", "t1"],
        ["--", "board", "note", "hi"],
    ],
)
def test_pf_board_misuse_text_is_concise_and_tail4_visible(argv: list[str]) -> None:
    resp = _dispatcher().dispatch(argv)
    assert resp.exit_code == 2
    lines = resp.stdout.splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("error: unknown command 'board'")
    assert "standalone CLI" in lines[0]
    assert lines[1].startswith("hint: ")
    assert "board <subcmd>" in lines[1]
    assert "board status" in lines[1]
    assert "board list" not in lines[1]
    assert "pf --help" in lines[1]
    # Must never dump full _TOP_HELP (which caused `| tail -4` to hide the error).
    assert "examples:" not in resp.stdout
    assert "commands:\n" not in resp.stdout
    # `| tail -4` must preserve the full error + hint.
    tail4 = "\n".join(_tail(resp.stdout, 4))
    assert "error: unknown command 'board'" in tail4
    assert "standalone CLI" in tail4
    assert "board <subcmd>" in tail4


@pytest.mark.parametrize(
    "argv",
    [
        ["--json", "board", "note", "hi"],
        ["board", "note", "hi", "--json"],
        ["board", "--json"],
    ],
)
def test_pf_board_misuse_json_mode(argv: list[str]) -> None:
    resp = _dispatcher().dispatch(argv)
    assert resp.exit_code == 2
    payload = json.loads(resp.stdout)
    assert payload["kind"] == "usage"
    assert "unknown command 'board'" in payload["error"]
    assert "standalone CLI" in payload["error"]
    assert "board <subcmd>" in payload["help"]
    assert not payload["help"].startswith("hint: ")
    assert "examples:" not in payload["help"]


def test_pf_board_json_flag_after_double_dash_stays_text() -> None:
    resp = _dispatcher().dispatch(["board", "--", "--json"])
    assert resp.exit_code == 2
    assert resp.stdout.startswith("error: unknown command 'board'")


# ---------------------------------------------------------------------------
# 2. Arbitrary unknown subcommands
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_cmd", ["nonexistent", "commit", "push", "unknown_cmd"])
def test_unknown_subcommand_text_is_concise_and_lists_all_valid_commands(bad_cmd: str) -> None:
    resp = _dispatcher().dispatch([bad_cmd, "extra", "arg"])
    assert resp.exit_code == 2
    lines = resp.stdout.splitlines()
    assert len(lines) == 2
    assert lines[0] == f"error: unknown command {bad_cmd!r}"
    assert lines[1].startswith("hint: valid commands: ")
    for cmd in VALID_COMMANDS:
        assert cmd in lines[1]
    assert "pf --help" in lines[1]
    assert "examples:" not in resp.stdout

    tail4 = "\n".join(_tail(resp.stdout, 4))
    assert f"error: unknown command {bad_cmd!r}" in tail4
    assert "hint: valid commands:" in tail4


@pytest.mark.parametrize(
    "argv",
    [
        ["--json", "nonexistent"],
        ["nonexistent", "--json"],
        ["nonexistent", "arg", "--json"],
    ],
)
def test_unknown_subcommand_json_mode(argv: list[str]) -> None:
    resp = _dispatcher().dispatch(argv)
    assert resp.exit_code == 2
    payload = json.loads(resp.stdout)
    assert payload["kind"] == "usage"
    assert payload["error"] == "unknown command 'nonexistent'"
    assert "valid commands:" in payload["help"]
    for cmd in VALID_COMMANDS:
        assert cmd in payload["help"]
    assert "examples:" not in payload["help"]


# ---------------------------------------------------------------------------
# 3. `pf help` and `pf help <subcmd>` ergonomics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("argv", [["help"], ["help", "-h"], ["help", "--help"], ["help", "help"], ["--json", "help"]])
def test_pf_help_returns_top_help(argv: list[str]) -> None:
    resp = _dispatcher().dispatch(argv)
    assert resp.exit_code == 0
    assert resp.stdout == _TOP_HELP


@pytest.mark.parametrize("subcmd", VALID_COMMANDS)
def test_pf_help_subcommand_returns_sub_help(subcmd: str) -> None:
    resp = _dispatcher().dispatch(["help", subcmd])
    assert resp.exit_code == 0
    assert resp.stdout == _SUB_HELP[subcmd]


def test_pf_help_board_gives_targeted_standalone_hint() -> None:
    resp = _dispatcher().dispatch(["help", "board"])
    assert resp.exit_code == 2
    lines = resp.stdout.splitlines()
    assert len(lines) == 2
    assert "unknown command 'board'" in lines[0]
    assert "standalone CLI" in lines[0]
    assert "board <subcmd>" in lines[1]


def test_pf_help_unknown_and_invalid_usage() -> None:
    r_unknown = _dispatcher().dispatch(["help", "bogus"])
    assert r_unknown.exit_code == 2
    assert len(r_unknown.stdout.splitlines()) == 2
    assert "unknown command 'bogus'" in r_unknown.stdout
    assert "examples:" not in r_unknown.stdout

    r_many = _dispatcher().dispatch(["help", "status", "publish"])
    assert r_many.exit_code == 2
    assert len(r_many.stdout.splitlines()) == 2
    assert "at most one" in r_many.stdout

    r_flag = _dispatcher().dispatch(["help", "--bogus"])
    assert r_flag.exit_code == 2
    assert len(r_flag.stdout.splitlines()) == 2
    assert "unknown flag '--bogus'" in r_flag.stdout

    r_flag_json = _dispatcher().dispatch(["help", "--bogus", "--json"])
    assert r_flag_json.exit_code == 2
    payload = json.loads(r_flag_json.stdout)
    assert payload["kind"] == "usage"
    assert "unknown flag '--bogus'" in payload["error"]


# ---------------------------------------------------------------------------
# 4. Global flag errors & missing values stay concise (no _TOP_HELP dump)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("argv", [["--bogus"], ["--bogus", "status"], ["-x"]])
def test_unknown_global_flag_is_concise_and_tail4_visible(argv: list[str]) -> None:
    resp = _dispatcher().dispatch(argv)
    assert resp.exit_code == 2
    lines = resp.stdout.splitlines()
    assert len(lines) == 2
    assert lines[0] == f"error: unknown flag {argv[0]!r}"
    assert lines[1].startswith("hint: valid global flags:")
    assert "--json" in lines[1]
    assert "--cwd" in lines[1]
    assert "pf --help" in lines[1]
    assert "examples:" not in resp.stdout
    tail4 = "\n".join(_tail(resp.stdout, 4))
    assert lines[0] in tail4


def test_unknown_global_flag_json_mode() -> None:
    for argv in (["--json", "--bogus"], ["--bogus", "--json"]):
        resp = _dispatcher().dispatch(argv)
        assert resp.exit_code == 2
        payload = json.loads(resp.stdout)
        assert payload["kind"] == "usage"
        assert payload["error"] == "unknown flag '--bogus'"
        assert "valid global flags:" in payload["help"]
        assert "examples:" not in payload["help"]


def test_missing_global_cwd_value_reports_requires_value() -> None:
    resp = _dispatcher().dispatch(["--cwd"])
    assert resp.exit_code == 2
    lines = resp.stdout.splitlines()
    assert len(lines) == 2
    assert lines[0] == "error: --cwd requires a value"
    assert "valid global flags:" in lines[1]

    resp_json = _dispatcher().dispatch(["--json", "--cwd"])
    assert resp_json.exit_code == 2
    payload = json.loads(resp_json.stdout)
    assert payload["error"] == "--cwd requires a value"


# ---------------------------------------------------------------------------
# 5. Subcommand usage errors stay <= 4 lines (`tail -4` safe)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("subcmd", VALID_COMMANDS)
def test_all_subcommand_unknown_flag_errors_fit_in_tail4(subcmd: str) -> None:
    resp = _dispatcher().dispatch([subcmd, "--definitely-bogus-flag"])
    assert resp.exit_code == 2
    output = resp.stderr if subcmd == "cat" else resp.stdout
    lines = output.splitlines()
    assert 2 <= len(lines) <= 4, f"{subcmd} error exceeded 4 lines: {lines}"
    tail4 = "\n".join(_tail(output, 4))
    assert "error:" in tail4
    assert "--definitely-bogus-flag" in tail4
    assert f"usage: pf {subcmd}" in tail4
    assert "flags:" in tail4


@pytest.mark.parametrize("flag", ["--at", "--cwd", "--timeout"])
def test_run_missing_flag_value_reports_requires_value(flag: str) -> None:
    resp = _dispatcher().dispatch(["run", flag])
    assert resp.exit_code == 2
    lines = resp.stdout.splitlines()
    assert len(lines) <= 4
    assert lines[0] == f"error: {flag} requires a value"
    assert "usage: pf run" in resp.stdout


# ---------------------------------------------------------------------------
# 6. Normal `--help` / `-h` outputs remain completely unaffected
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("flag", ["--help", "-h"])
def test_top_level_help_unchanged(flag: str) -> None:
    resp = _dispatcher().dispatch([flag])
    assert resp.exit_code == 0
    assert resp.stdout == _TOP_HELP
    assert "usage: pf" in resp.stdout
    assert "commands:" in resp.stdout
    assert "examples:" in resp.stdout


@pytest.mark.parametrize("subcmd", VALID_COMMANDS)
@pytest.mark.parametrize("flag", ["--help", "-h"])
def test_subcommand_help_unchanged(subcmd: str, flag: str) -> None:
    resp = _dispatcher().dispatch([subcmd, flag])
    assert resp.exit_code == 0
    assert resp.stdout == _SUB_HELP[subcmd]
    assert f"usage: pf {subcmd}" in resp.stdout
    assert "flags:" in resp.stdout
