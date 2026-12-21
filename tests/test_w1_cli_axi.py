"""Unit & CLI tests for Wave 1 AXI fixes:
- W1-3: `pf show` help & text hint for `pf cat` (Tier 1 non-empty only, never Tier 2 binary).
- W1-6: `pf run --at-base` basis-behind note when `session.basis < trunk_head` without explicit `--at`.
"""

from __future__ import annotations

import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from pf_core.cli import _SUB_HELP, PFCliDispatcher
from pf_core.cli_format import format_show_version_text
from pf_core.contracts import Tier
from pf_core.publication import publish, sync
from pf_core.queries import FileQueries
from pf_core.store import Store
from pf_core.validation import AtBaseResult, ValidationRunner
from pf_core.view import View


def _make_store(tmp_path: Path, files: dict[str, bytes | str]) -> Store:
    seed = tmp_path / "seed"
    seed.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        target = seed / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_text(content, encoding="utf-8")
    db_path = tmp_path / "state" / "store.sqlite3"
    return Store.initialize(db_path, seed, origin="w1-cli-axi-test")


def _write_via_view(view: View, relpath: str, content: bytes | str) -> None:
    raw = content.encode("utf-8") if isinstance(content, str) else content
    pid = os.getpid()
    try:
        view.node(relpath)
        exists = True
    except OSError:
        exists = False
    if not exists:
        parts = relpath.split("/")[:-1]
        cur = ""
        for p in parts:
            cur = f"{cur}/{p}" if cur else p
            try:
                view.node(cur)
            except OSError:
                view.create(cur, stat.S_IFDIR | 0o755, pid)
        fh = view.create(relpath, stat.S_IFREG | 0o644, pid)
    else:
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, pid)
    view.write(fh, raw, 0, pid)
    view.release(fh, pid)


# ---------------------------------------------------------------------------
# W1-3: `pf show` hint for `pf cat`
# ---------------------------------------------------------------------------


def test_show_help_includes_pf_cat_guidance(tmp_path: Path) -> None:
    expected_line = "Use 'pf cat <path>[@vN]' for raw file contents without metadata headers."
    assert expected_line in _SUB_HELP["show"]

    store = _make_store(tmp_path, {"app.py": "x = 1\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        ws = tmp_path / "ws"
        ws.mkdir()
        disp = PFCliDispatcher(ValidationRunner(store, "w1", ws))

        r_flag = disp.dispatch(["show", "--help"])
        assert r_flag.exit_code == 0
        assert expected_line in r_flag.stdout

        r_help = disp.dispatch(["help", "show"])
        assert r_help.exit_code == 0
        assert expected_line in r_help.stdout
    finally:
        store.close()


def test_show_text_emits_pf_cat_hint_directly_above_content_for_tier1_only(tmp_path: Path) -> None:
    store = _make_store(
        tmp_path,
        {
            "src/app.py": "def greet():\n    return 'hi'\n",
            "src/empty.py": "",
            "results/walk.npz": b"PK\x03\x04\x00\x00binary-tier2-payload",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        ws = tmp_path / "ws-w2"
        ws.mkdir()
        disp = PFCliDispatcher(ValidationRunner(store, "w2", ws, boundary=v2))

        # 1. Non-empty Tier 1 file: hint appears directly above CONTENT:, lines after CONTENT: untouched.
        r_t1 = disp.dispatch(["show", "src/app.py"])
        assert r_t1.exit_code == 0
        lines = r_t1.stdout.splitlines()
        assert lines[0].startswith("version: src/app.py@v1 | tier=1 |")
        content_idx = lines.index("CONTENT:")
        assert lines[content_idx - 1] == "hint: raw content without headers -> pf cat src/app.py@v1"
        assert lines[content_idx + 1 :] == ["def greet():", "    return 'hi'"]

        # 2. Behind-trunk Tier 1 file: preserves lines[0] and lines[1] warning, hint stays directly above CONTENT:.
        _write_via_view(v1, "src/app.py", "def greet():\n    return 'hello'\n")
        pub = publish(store, "w1", reason="update greet")
        assert pub.state == "published" and pub.publication == 2

        r_behind = disp.dispatch(["show", "src/app.py"])
        assert r_behind.exit_code == 0
        behind_lines = r_behind.stdout.splitlines()
        assert behind_lines[0].startswith("version: src/app.py@v1 [local basis, pub #1] | tier=1 |")
        assert behind_lines[1].startswith("warning: trunk head is ahead at src/app.py@v2")
        behind_content_idx = behind_lines.index("CONTENT:")
        assert behind_lines[behind_content_idx - 1] == "hint: raw content without headers -> pf cat src/app.py@v1"
        assert behind_lines[behind_content_idx + 1 :] == ["def greet():", "    return 'hi'"]

        # 3. Empty Tier 1 file: no CONTENT: and no hint.
        r_empty = disp.dispatch(["show", "src/empty.py"])
        assert r_empty.exit_code == 0
        assert "CONTENT:" not in r_empty.stdout
        assert "hint: raw content without headers" not in r_empty.stdout

        # 4. Tier 2 binary artifact: must NOT emit pf cat hint.
        q2 = FileQueries(store, "w2")
        _, art_payload = q2.show("results/walk.npz")
        assert art_payload["tier"] == int(Tier.ARTIFACT)
        assert art_payload["content"]  # non-empty placeholder text

        r_t2 = disp.dispatch(["show", "results/walk.npz"])
        assert r_t2.exit_code == 0
        assert "CONTENT:" in r_t2.stdout
        assert "hint: raw content without headers" not in r_t2.stdout

        # Direct formatter check for Tier 2 dict as well.
        rendered_t2 = format_show_version_text(
            {
                "handle": "weights.npz@v1",
                "tier": 2,
                "size": 128,
                "sha256_short": "abcdef0",
                "content": "[tier2 artifact] weights.npz@v1 size=128 bytes sha256=abcdef0 (binary content omitted)",
            }
        )
        assert "CONTENT:" in rendered_t2
        assert "hint: raw content without headers" not in rendered_t2

        # 5. JSON mode stays clean JSON without text hint pollution.
        r_json = disp.dispatch(["show", "src/app.py", "--json"])
        assert r_json.exit_code == 0
        jdata = json.loads(r_json.stdout)
        assert jdata["kind"] == "version"
        assert jdata["handle"] == "src/app.py@v1"
        assert jdata["content"] == "def greet():\n    return 'hi'\n"
    finally:
        store.close()


# ---------------------------------------------------------------------------
# W1-6: `pf run --at-base` basis-behind note
# ---------------------------------------------------------------------------


def _make_stub_at_base_runner(
    *,
    stdout: str = "BASE_OUT\n",
    stderr: str = "",
    returncode: int = 0,
    calls: list[dict[str, Any]] | None = None,
) -> Any:
    def _runner(
        *,
        store: Any,
        publication: int,
        argv: list[str],
        command: str,
        cwd: str,
        extra_env: Any,
        timeout: Any,
        stdin_bytes: Any,
        cancel_event: Any,
    ) -> Any:
        if calls is not None:
            calls.append({"publication": publication, "argv": list(argv), "cwd": cwd})
        return SimpleNamespace(
            returncode=returncode,
            stdout=stdout,
            stderr=stderr,
            duration_ms=3,
            timed_out=False,
            cancelled=False,
        )

    return _runner


def test_pf_run_at_base_emits_basis_behind_note_and_clears_after_sync(tmp_path: Path) -> None:
    store = _make_store(tmp_path, {"app.py": "V = 1\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")

        # Peer publishes pub #2 so w2 (basis #1) is behind trunk head #2.
        _write_via_view(v1, "app.py", "V = 2\n")
        pub = publish(store, "w1", reason="advance trunk")
        assert pub.state == "published" and pub.publication == 2

        ws_w2 = tmp_path / "ws-w2"
        ws_w2.mkdir()
        calls: list[dict[str, Any]] = []
        runner = ValidationRunner(
            store,
            "w2",
            ws_w2,
            boundary=v2,
            at_base_runner=_make_stub_at_base_runner(stdout="baseline ok\n", stderr="warn\n", returncode=0, calls=calls),
        )
        disp = PFCliDispatcher(runner)

        expected_note = "note: --at-base ran at session basis #1 (behind trunk head #2; use --at 2 or pf sync first)"

        # 1. Behind trunk without --at -> emits factual note, exit_code=0, stderr untouched.
        r_behind = disp.dispatch(["run", "--at-base", "--", "pytest", "-q"])
        assert r_behind.exit_code == 0
        assert r_behind.stderr == "warn\n"
        assert r_behind.stdout == f"baseline ok\n{expected_note}\n"
        assert calls[-1]["publication"] == 1

        # 2. Explicit --at PUB (both trunk head #2 and basis #1, plus --at=1) -> silent.
        for argv, expected_pub in (
            (["run", "--at", "2", "--", "pytest", "-q"], 2),
            (["run", "--at", "1", "--", "pytest", "-q"], 1),
            (["run", "--at=1", "--", "pytest", "-q"], 1),
            (["run", "--at", "pub:2", "--", "pytest", "-q"], 2),
        ):
            r_exp = disp.dispatch(argv)
            assert r_exp.exit_code == 0
            assert r_exp.stdout == "baseline ok\n"
            assert "note: --at-base ran at session basis" not in r_exp.stdout
            assert calls[-1]["publication"] == expected_pub

        assert disp.dispatch(["run", "--at-base", "--at", "2", "--", "true"]).exit_code == 2
        assert disp.dispatch(["run", "--at", "1", "--at", "2", "--", "true"]).exit_code == 2
        # 3. --json mode stays valid JSON without appending raw text line.
        r_json = disp.dispatch(["run", "--at-base", "--json", "--", "pytest", "-q"])
        assert r_json.exit_code == 0
        payload = json.loads(r_json.stdout)
        assert payload["basis"] == 1
        assert payload["publication"] == 1
        assert payload["exit_code"] == 0
        assert payload["stdout"] == "baseline ok\n"

        # 4. After `pf sync` (session.basis == trunk_head == 2), --at-base is silent.
        sync_res = sync(store, "w2")
        assert sync_res.state == "synced"
        r_synced = disp.dispatch(["run", "--at-base", "--", "pytest", "-q"])
        assert r_synced.exit_code == 0
        assert r_synced.stdout == "baseline ok\n"
        assert "note: --at-base ran at session basis" not in r_synced.stdout
        assert calls[-1]["publication"] == 2
    finally:
        store.close()


def test_pf_run_at_base_preserves_nonzero_exit_code_and_stdout_formatting(tmp_path: Path) -> None:
    store = _make_store(tmp_path, {"app.py": "V = 1\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")

        _write_via_view(v1, "app.py", "V = 2\n")
        assert publish(store, "w1", reason="pub 2").publication == 2
        _write_via_view(v1, "app.py", "V = 3\n")
        assert publish(store, "w1", reason="pub 3").publication == 3

        ws_w2 = tmp_path / "ws-w2"
        ws_w2.mkdir()
        expected_note = "note: --at-base ran at session basis #1 (behind trunk head #3; use --at 3 or pf sync first)"

        # Non-zero exit code + stdout without trailing newline.
        runner_no_nl = ValidationRunner(
            store,
            "w2",
            ws_w2,
            boundary=v2,
            at_base_runner=_make_stub_at_base_runner(stdout="FAILED 1 test", stderr="AssertionError\n", returncode=7),
        )
        r_fail = PFCliDispatcher(runner_no_nl).dispatch(["run", "--at-base", "--", "pytest"])
        assert r_fail.exit_code == 7
        assert r_fail.stderr == "AssertionError\n"
        assert r_fail.stdout == f"FAILED 1 test\n{expected_note}\n"

        # Non-zero exit code + empty stdout.
        runner_empty = ValidationRunner(
            store,
            "w2",
            ws_w2,
            boundary=v2,
            at_base_runner=_make_stub_at_base_runner(stdout="", stderr="boom\n", returncode=1),
        )
        r_empty = PFCliDispatcher(runner_empty).dispatch(["run", "--at-base", "--", "false"])
        assert r_empty.exit_code == 1
        assert r_empty.stderr == "boom\n"
        assert r_empty.stdout == f"{expected_note}\n"

        # Non-zero exit code in --json mode stays valid JSON and preserves exit code.
        r_fail_json = PFCliDispatcher(runner_no_nl).dispatch(["run", "--at-base", "--json", "--", "pytest"])
        assert r_fail_json.exit_code == 7
        jdata = json.loads(r_fail_json.stdout)
        assert jdata["exit_code"] == 7
        assert jdata["stdout"] == "FAILED 1 test"
    finally:
        store.close()


def test_pf_run_at_base_handles_runner_without_store() -> None:
    @dataclass
    class _StorelessRunner:
        workspace_root: str = "/app"
        session: str = "w1"
        store: object | None = None
        boundary: object | None = None

        def run_at_base(self, *_args: Any, **_kwargs: Any) -> AtBaseResult:
            return AtBaseResult(
                session_id="w1",
                basis=1,
                publication=1,
                cmd="echo hi",
                cwd=".",
                returncode=0,
                stdout="hi\n",
                stderr="",
                duration_ms=1,
            )

    resp = PFCliDispatcher(_StorelessRunner()).dispatch(["run", "--at-base", "--", "echo", "hi"])
    assert resp.exit_code == 0
    assert resp.stdout == "hi\n"
