"""Tests for Issue 3: hiding silent cleanup discards from default `pf status`
and surfacing them only via `pf status --all` (text and `--json`).
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from pf_core.cli import PFCliDispatcher
from pf_core.cli_format import format_status_text
from pf_core.contracts import STORE_DB_FILENAME
from pf_core.dead_ends import discard
from pf_core.staleness import StalenessReport
from pf_core.store import Store
from pf_core.validation import StatusReport, ValidationRunner
from pf_core.view import View

_FROZEN_R2_PF_005_STORE = Path("/home/feiyang/codes/provenancefs/runs/TB4-R2-3.2-PF-005/pf-state") / STORE_DB_FILENAME


def _make_store(tmp_path: Path, files: dict[str, str | bytes]) -> Store:
    seed = tmp_path / "seed"
    seed.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        dst = seed / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            dst.write_bytes(content)
        else:
            dst.write_text(content, encoding="utf-8")
    return Store.initialize(tmp_path / "pf-state" / STORE_DB_FILENAME, seed, origin="test:silent-de")


def _write_via_view(view: View, relpath: str, payload: bytes | str) -> None:
    raw = payload.encode("utf-8") if isinstance(payload, str) else payload
    pid = os.getpid()
    try:
        view.node(relpath)
        exists = True
    except OSError:
        exists = False
    if not exists:
        parts = relpath.split("/")[:-1]
        cur = ""
        for part in parts:
            cur = f"{cur}/{part}" if cur else part
            try:
                view.node(cur)
            except OSError:
                view.create(cur, stat.S_IFDIR | 0o755, pid)
        fh = view.create(relpath, stat.S_IFREG | 0o644, pid)
    else:
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, pid)
    view.write(fh, raw, 0, pid)
    view.flush(fh, pid)
    view.release(fh, pid)


def test_silent_discard_hidden_in_default_status_and_visible_in_all(tmp_path: Path) -> None:
    store = _make_store(tmp_path, {"src/app.py": "x = 1\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        ws = tmp_path / "ws-w1"
        ws.mkdir()

        # Silent cleanup discard (no -m).
        _write_via_view(v1, "scratch/tmp.json", '{"tmp": true}\n')
        res = discard(store, "w1", ["scratch/tmp.json"], note="", boundary=v1)
        assert res.discarded is True
        assert res.record is not None
        assert res.record.dead_end_id == "d1"
        assert res.record.eligible_for_passive_notice is False

        runner = ValidationRunner(store, "w1", ws, boundary=v1)
        cli = PFCliDispatcher(runner)

        # Default `pf status` (text): no RECENT DEAD-ENDS section, no `(silent discard)`, no `pf show` hint.
        r_default = cli.dispatch(["status"])
        assert r_default.exit_code == 0
        assert "RECENT DEAD-ENDS" not in r_default.stdout
        assert "(silent discard)" not in r_default.stdout
        assert "pf show" not in r_default.stdout
        assert "help:" not in r_default.stdout

        # Default `pf status --json`: preserves `recent_dead_ends` key as empty list.
        r_default_json = cli.dispatch(["status", "--json"])
        assert r_default_json.exit_code == 0
        data_default = json.loads(r_default_json.stdout)
        assert data_default["recent_dead_ends"] == []

        # `pf status --all` (text): surfaces silent discard with `(silent discard)` label and `pf show` hint.
        r_all = cli.dispatch(["status", "--all"])
        assert r_all.exit_code == 0
        assert "RECENT DEAD-ENDS:" in r_all.stdout
        assert "d1 [w1] scratch/tmp.json" in r_all.stdout
        assert '"(silent discard)"' in r_all.stdout
        assert "Run `pf show <dN>` to inspect a dead-end diff and failed output" in r_all.stdout

        # `pf status --all --json`: includes the silent discard record.
        r_all_json = cli.dispatch(["status", "--all", "--json"])
        assert r_all_json.exit_code == 0
        data_all = json.loads(r_all_json.stdout)
        assert [d["dead_end_id"] for d in data_all["recent_dead_ends"]] == ["d1"]
        assert data_all["recent_dead_ends"][0]["note"] == ""
        assert data_all["recent_dead_ends"][0]["eligible_for_passive_notice"] is False
    finally:
        store.close()


def test_noted_dead_end_visible_in_both_default_and_all_status(tmp_path: Path) -> None:
    store = _make_store(tmp_path, {"src/app.py": "def run():\n    return 1\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        ws = tmp_path / "ws-w1"
        ws.mkdir()

        _write_via_view(v1, "src/app.py", "def run():\n    return 1 / 0\n")
        res = discard(store, "w1", ["src/app.py"], note="Zero division broke parser", boundary=v1)
        assert res.discarded is True
        assert res.record is not None
        assert res.record.eligible_for_passive_notice is True

        cli = PFCliDispatcher(ValidationRunner(store, "w1", ws, boundary=v1))

        for argv in (["status"], ["status", "--all"]):
            resp = cli.dispatch(argv)
            assert resp.exit_code == 0
            assert "RECENT DEAD-ENDS:" in resp.stdout
            assert 'd1 [w1] src/app.py: "Zero division broke parser"' in resp.stdout
            assert "Run `pf show <dN>` to inspect a dead-end diff and failed output" in resp.stdout

        for argv in (["status", "--json"], ["status", "--all", "--json"]):
            resp = cli.dispatch(argv)
            assert resp.exit_code == 0
            payload = json.loads(resp.stdout)
            assert [d["dead_end_id"] for d in payload["recent_dead_ends"]] == ["d1"]
            assert payload["recent_dead_ends"][0]["note"] == "Zero division broke parser"
    finally:
        store.close()


def test_mixed_noted_and_silent_discards_default_vs_all_and_no_crowding(tmp_path: Path) -> None:
    store = _make_store(tmp_path, {"src/app.py": "VAL = 1\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        ws = tmp_path / "ws-w1"
        ws.mkdir()

        # First create 1 noted dead-end (d1).
        _write_via_view(v1, "src/app.py", "VAL = 2\n")
        d1 = discard(store, "w1", ["src/app.py"], note="Caching approach deadlocked", boundary=v1)
        assert d1.record is not None and d1.record.dead_end_id == "d1"

        # Then create 6 silent cleanup discards (d2..d7) AFTER d1 to verify silent discards
        # neither appear in default `pf status` nor crowd out noted d1 from `dead_ends_limit=5`.
        for idx in range(2, 8):
            rel = f"scratch/run_{idx}.json"
            _write_via_view(v1, rel, f'{{"run": {idx}}}\n')
            dn = discard(store, "w1", [rel], note="", boundary=v1)
            assert dn.record is not None and dn.record.dead_end_id == f"d{idx}"

        cli = PFCliDispatcher(ValidationRunner(store, "w1", ws, boundary=v1))

        # Default `pf status` text & JSON: ONLY d1 is shown.
        r_default = cli.dispatch(["status"])
        assert r_default.exit_code == 0
        assert "RECENT DEAD-ENDS:" in r_default.stdout
        assert 'd1 [w1] src/app.py: "Caching approach deadlocked"' in r_default.stdout
        assert "(silent discard)" not in r_default.stdout
        for idx in range(2, 8):
            assert f"d{idx} [" not in r_default.stdout

        data_default = json.loads(cli.dispatch(["status", "--json"]).stdout)
        assert [d["dead_end_id"] for d in data_default["recent_dead_ends"]] == ["d1"]

        # `pf status --all` text & JSON: ALL 7 (d7..d1, newest first) are shown.
        r_all = cli.dispatch(["status", "--all"])
        assert r_all.exit_code == 0
        assert "RECENT DEAD-ENDS (7):" in r_all.stdout
        assert "Caching approach deadlocked" in r_all.stdout
        assert "(silent discard)" in r_all.stdout
        for idx in range(1, 8):
            assert f"d{idx} [w1]" in r_all.stdout

        data_all = json.loads(cli.dispatch(["status", "--all", "--json"]).stdout)
        assert [d["dead_end_id"] for d in data_all["recent_dead_ends"]] == [f"d{i}" for i in range(7, 0, -1)]
    finally:
        store.close()


def test_format_status_text_filters_silent_dead_ends_defensively_and_help_mentions_all(tmp_path: Path) -> None:
    report = StatusReport(
        session_id="w1",
        basis=1,
        trunk_head=1,
        drafts=(),
        staleness=StalenessReport(session_id="w1", stale_artifacts=(), stale_tests=()),
        recent_dead_ends=(
            {
                "dead_end_id": "d2",
                "author_label": "w1",
                "target_paths": ["scratch/out.json"],
                "last_exit_code": None,
                "note": "",
                "eligible_for_passive_notice": False,
                "auto_silenced": False,
            },
            {
                "dead_end_id": "d1",
                "author_label": "w2",
                "target_paths": ["output/tmp.json"],
                "last_exit_code": 2,
                "note": "   ",
                "auto_silenced": False,
            },
        ),
    )

    default_txt = format_status_text(report, show_all=False)
    assert "RECENT DEAD-ENDS" not in default_txt
    assert "(silent discard)" not in default_txt
    assert "pf show" not in default_txt
    assert "help:" not in default_txt

    all_txt = format_status_text(report, show_all=True)
    assert "RECENT DEAD-ENDS (2):" in all_txt
    assert 'd2 [w1] scratch/out.json: "(silent discard)"' in all_txt
    assert 'd1 [w2] output/tmp.json exit=2: "(silent discard)"' in all_txt
    assert "Run `pf show <dN>` to inspect a dead-end diff and failed output" in all_txt

    # `pf status --help` clearly documents what `--all` expands.
    store = _make_store(tmp_path, {"README.md": "hi\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        cli = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path))
        r_help = cli.dispatch(["status", "--help"])
        assert r_help.exit_code == 0
        assert "--all" in r_help.stdout
        assert "silent discard" in r_help.stdout.lower()
    finally:
        store.close()


@pytest.mark.skipif(
    not _FROZEN_R2_PF_005_STORE.is_file(),
    reason="Frozen TB4-R2-3.2-PF-005 store.sqlite3 not present on this host",
)
def test_readonly_frozen_pf005_default_hides_silent_discards_and_all_shows_four(tmp_path: Path) -> None:
    with Store(_FROZEN_R2_PF_005_STORE, read_only=True) as store:
        runner = ValidationRunner(store, "w1", tmp_path)
        cli = PFCliDispatcher(runner)

        # Default `status()` / `pf status` / `pf status --json`: 0 recent_dead_ends.
        rep_default = runner.status()
        assert rep_default.recent_dead_ends == ()

        r_default = cli.dispatch(["status"])
        assert r_default.exit_code == 0
        assert "RECENT DEAD-ENDS" not in r_default.stdout
        assert "(silent discard)" not in r_default.stdout
        assert "pf show" not in r_default.stdout

        data_default = json.loads(cli.dispatch(["status", "--json"]).stdout)
        assert data_default["recent_dead_ends"] == []

        # `status(include_silent_dead_ends=True)` / `pf status --all` / `--all --json`: all 4 silent discards.
        rep_all = runner.status(include_silent_dead_ends=True)
        assert [d["dead_end_id"] for d in rep_all.recent_dead_ends] == ["d4", "d3", "d2", "d1"]

        r_all = cli.dispatch(["status", "--all"])
        assert r_all.exit_code == 0
        assert "RECENT DEAD-ENDS (4):" in r_all.stdout
        assert "(silent discard)" in r_all.stdout
        for did in ("d1", "d2", "d3", "d4"):
            assert f"{did} [" in r_all.stdout

        data_all = json.loads(cli.dispatch(["status", "--all", "--json"]).stdout)
        assert [d["dead_end_id"] for d in data_all["recent_dead_ends"]] == ["d4", "d3", "d2", "d1"]
        assert all(d["note"] == "" for d in data_all["recent_dead_ends"])
