"""Comprehensive tests for WP-4:
1. Deterministic SQLite `pf_stale_notice_events` satellite table, CLI wiring, and metrics aggregation
   (including `STORE_REQUIRED_TABLES` / `swe-milestone-watch` compatibility and hardened legacy fallback).
2. Objective trunk-membership / failure-evidence passive `DEAD_END` delivery gate (zero path hardcoding),
   plus read-only verification against frozen `TB4-R2-3.2-PF-004` when present.
3. Symmetric PF workspace prompt updates, `pf run --help` clarification, and `cli_format.py` polish
   (`IN-FLIGHT ({len(tier_a)}):` header alignment and `(in-flight)` activity display).
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import sqlite3
import stat
from pathlib import Path
from typing import Any

import pytest

from pf_core.activity import ActivityRecord, ActivityRecorder
from pf_core.cli import _SUB_HELP, PFCliDispatcher
from pf_core.cli_format import format_check_text, format_status_text
from pf_core.contracts import (
    STORE_DB_FILENAME,
    STORE_REQUIRED_TABLES,
    PassiveNoticeKind,
    RpcRequestFrame,
)
from pf_core.dead_ends import discard
from pf_core.observer import CommandObservation
from pf_core.publication import publish
from pf_core.queries import FileQueries
from pf_core.staleness import StalenessReport
from pf_core.store import Store
from pf_core.validation import CheckReport, StatusReport, ValidationRunner
from pf_core.view import View
from pf_runner.contracts import (
    PF_STATE_DIRNAME,
    RUN_STATE_FILENAME,
    WORKERS_DIRNAME,
    Arm,
    RunMode,
    RunState,
    RunStatus,
)
from pf_runner.git_runtime import build_git_workspace_prompt
from pf_runner.host_archive import archive, encode
from pf_runner.metrics import _count_stale_mentions, collect_summary_metrics
from pf_runner.pf_runtime import build_pf_workspace_prompt

_FROZEN_R2_PF_004 = Path("/home/feiyang/codes/provenancefs/runs/TB4-R2-3.2-PF-004")
_WATCH_CONTRACTS = Path.home() / "codes" / "swe-milestone-watch" / "contracts.py"


def _make_store(tmp_path: Path, files: dict[str, str | bytes]) -> tuple[Store, Path]:
    seed = tmp_path / "seed"
    seed.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        dst = seed / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            dst.write_bytes(content)
        else:
            dst.write_text(content, encoding="utf-8")
    db_path = tmp_path / PF_STATE_DIRNAME / STORE_DB_FILENAME
    store = Store.initialize(db_path, seed, origin="test:wp4")
    return store, db_path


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


def _write_run_state(run_dir: Path, *, arm: Arm, run_id: str) -> RunState:
    rs = RunState(
        run_id=run_id,
        task_slug="wp4-synthetic",
        arm=arm,
        mode=RunMode.TRACK_A,
        status=RunStatus.COMPLETED,
        workers_count=2,
        model="mock-model",
        provider="mock",
        git_commit_short="74a285b",
    )
    run_dir.mkdir(parents=True, exist_ok=True)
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


# ---------------------------------------------------------------------------
# 1. `pf_stale_notice_events` schema, lazy creation, & contract compatibility
# ---------------------------------------------------------------------------


def test_stale_notice_events_satellite_schema_lazy_migration_and_watch_contract(tmp_path: Path) -> None:
    # Satellite table MUST NOT enter STORE_REQUIRED_TABLES.
    assert "pf_stale_notice_events" not in STORE_REQUIRED_TABLES
    assert set(STORE_REQUIRED_TABLES) == {"events", "versions", "activities", "pf_dead_ends"}

    if _WATCH_CONTRACTS.is_file():
        spec = importlib.util.spec_from_file_location("swe_watch_contracts", _WATCH_CONTRACTS)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        watch_tables = mod.REQUIRED_TABLES["tb4_pf_store"]
        assert set(watch_tables.keys()) == set(STORE_REQUIRED_TABLES.keys())
        for tbl, cols in watch_tables.items():
            assert set(cols) == set(STORE_REQUIRED_TABLES[tbl])

    store, db_path = _make_store(tmp_path, {"src/app.py": "x = 1\n"})
    try:
        cols = {
            r["name"]
            for r in store.db.execute("PRAGMA table_info(pf_stale_notice_events)").fetchall()
        }
        assert cols == {
            "id",
            "session_id",
            "cmd",
            "attempt_id",
            "stale_artifacts_count",
            "stale_tests_count",
            "created_at",
            "event_id",
            "delivery_state",
            "target_fingerprint",
            "delivered_at_ns",
            "channel",
            "suppressed_count",
            "ignored_count",
            "logical_id",
            "call_id",
        }
        idxs = {
            r["name"]
            for r in store.db.execute("PRAGMA index_list(pf_stale_notice_events)").fetchall()
        }
        assert "pf_stale_notice_events_session_attempt" in idxs

        # Simulate an older v2 store missing `pf_stale_notice_events`.
        with store.transaction():
            store.db.execute("DROP TABLE pf_stale_notice_events")
        assert (
            store.db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='pf_stale_notice_events'"
            ).fetchone()
            is None
        )
    finally:
        store.close()

    # Read-only open does NOT mutate schema and safely ignores record calls.
    with Store(db_path, read_only=True) as ro_store:
        assert (
            ro_store.db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='pf_stale_notice_events'"
            ).fetchone()
            is None
        )
        ro_store.record_stale_notice_event("w1", "status", "a1", 1, 0)

    # Writable open lazily creates `pf_stale_notice_events` + index.
    with Store(db_path) as rw_store:
        assert (
            rw_store.db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='pf_stale_notice_events'"
            ).fetchone()
            is not None
        )
        rw_store.record_stale_notice_event("w1", "status", "a1", 2, 1)
        row = rw_store.db.execute("SELECT * FROM pf_stale_notice_events").fetchone()
        assert row is not None
        assert row["session_id"] == "w1"
        assert row["cmd"] == "status"
        assert row["attempt_id"] == "a1"
        assert int(row["stale_artifacts_count"]) == 2
        assert int(row["stale_tests_count"]) == 1
        assert isinstance(row["created_at"], float)


# ---------------------------------------------------------------------------
# 2. CLI -> `pf_stale_notice_events` + deterministic metrics deduplication
# ---------------------------------------------------------------------------


def test_cli_records_stale_notice_events_and_metrics_dedupes_by_attempt_id(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-pf-det"
    store, _ = _make_store(
        run_dir,
        {
            "src/app.py": "VAL = 1\n",
            "tests/test_app.py": "def test_ok(): assert True\n",
            "results/.keep": "",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=v1)

        # Build 1 Tier A trunk artifact + 1 Tier B private artifact from src/app.py@v1.
        s_art = rec.begin_activity("python build.py", ".")
        _write_via_view(v1, "results/out.npz", b"PK\x03\x04\x00OUT" * 16)
        _write_via_view(v1, "private_dir/tmp.npz", b"PK\x03\x04\x00TMP" * 16)
        rec.finish_activity(
            s_art,
            observation=CommandObservation(
                read_paths=("src/app.py",),
                write_paths=("results/out.npz", "private_dir/tmp.npz"),
                exit_code=0,
            ),
        )
        assert publish(store, "w1", "publish trunk artifact", ["results/out.npz"], boundary=v1).state == "published"

        # Record a passing test case reading src/app.py@v1.
        s_test = rec.begin_activity("pytest -v tests/test_app.py", ".")
        rec.finish_activity(
            s_test,
            observation=CommandObservation(read_paths=("src/app.py", "tests/test_app.py"), exit_code=0),
            exit_code=0,
            stdout="tests/test_app.py::test_ok PASSED [100%]\n1 passed in 0.01s\n",
        )

        ws = tmp_path / "ws-w1"
        ws.mkdir()
        cli = PFCliDispatcher(ValidationRunner(store, "w1", ws, boundary=v1))

        # Fresh workspace: `pf status` and `pf check` record ZERO stale notice events.
        assert cli.dispatch_request(RpcRequestFrame(argv=("status",), cwd=".", attempt_id="a10")).exit_code == 0
        assert cli.dispatch_request(RpcRequestFrame(argv=("check",), cwd=".", attempt_id="a10")).exit_code == 0
        assert store.db.execute("SELECT COUNT(*) FROM pf_stale_notice_events").fetchone()[0] == 0

        # Mutate src/app.py -> both Tier A artifact, Tier B artifact, and test become stale.
        _write_via_view(v1, "src/app.py", "VAL = 2\n")

        # Compound bash call (`pf status && pf check`) sharing attempt_id="a104":
        # records 2 rows, but metrics MUST deduplicate to 1 artifact notice + 1 test notice!
        r_st = cli.dispatch_request(RpcRequestFrame(argv=("status",), cwd=".", attempt_id="a104"))
        r_chk = cli.dispatch_request(RpcRequestFrame(argv=("check",), cwd=".", attempt_id="a104"))
        assert r_st.exit_code == 0 and "STALE ARTIFACTS" in r_st.stdout and "STALE TESTS" in r_st.stdout
        assert r_chk.exit_code == 0 and "STALE ARTIFACTS" in r_chk.stdout and "STALE TESTS" in r_chk.stdout

        # Separate command (`attempt_id="a105"`): counts as a 2nd notice!
        assert cli.dispatch_request(RpcRequestFrame(argv=("status",), cwd=".", attempt_id="a105")).exit_code == 0

        # Two separate invocations with `attempt_id=None`: each counts individually (+2 -> total 4)!
        assert cli.dispatch_request(RpcRequestFrame(argv=("status",), cwd=".", attempt_id=None)).exit_code == 0
        assert cli.dispatch_request(RpcRequestFrame(argv=("check",), cwd=".", attempt_id=None)).exit_code == 0

        rows = store.db.execute(
            "SELECT session_id, cmd, attempt_id, stale_artifacts_count, stale_tests_count "
            "FROM pf_stale_notice_events ORDER BY id ASC"
        ).fetchall()
        assert len(rows) == 5
        # Default `pf status` records Tier A count (1), while `pf check` records full count (2).
        assert (rows[0]["cmd"], rows[0]["attempt_id"], rows[0]["stale_artifacts_count"], rows[0]["stale_tests_count"]) == (
            "status",
            "a104",
            1,
            1,
        )
        assert (rows[1]["cmd"], rows[1]["attempt_id"], rows[1]["stale_artifacts_count"], rows[1]["stale_tests_count"]) == (
            "check",
            "a104",
            2,
            1,
        )

        # Rebuild ONLY the Tier A artifact + re-run test so ONLY Tier B `private_dir/tmp.npz` remains stale.
        s_art2 = rec.begin_activity("python build.py", ".")
        _write_via_view(v1, "results/out.npz", b"PK\x03\x04\x00OUT2" * 16)
        rec.finish_activity(
            s_art2,
            observation=CommandObservation(read_paths=("src/app.py",), write_paths=("results/out.npz",), exit_code=0),
        )
        s_test2 = rec.begin_activity("pytest -v tests/test_app.py", ".")
        rec.finish_activity(
            s_test2,
            observation=CommandObservation(read_paths=("src/app.py", "tests/test_app.py"), exit_code=0),
            exit_code=0,
            stdout="tests/test_app.py::test_ok PASSED [100%]\n1 passed in 0.01s\n",
        )

        # Default `pf status` collapses Tier B (`STALE ARTIFACTS (0): +1 ...`) -> MUST NOT record an event!
        r_tierb = cli.dispatch_request(RpcRequestFrame(argv=("status",), cwd=".", attempt_id="a200"))
        assert "STALE ARTIFACTS (0):" in r_tierb.stdout
        assert store.db.execute("SELECT COUNT(*) FROM pf_stale_notice_events").fetchone()[0] == 5

        # `pf status --all` displays Tier B in text, but P4 telemetry unifies `stale_artifacts_count`
        # to Tier A (`len(tier_a_stale) == 0`) so Tier B never inflates `pf_stale_notice_events`!
        r_all = cli.dispatch_request(RpcRequestFrame(argv=("status", "--all"), cwd=".", attempt_id="a201"))
        assert "STALE ARTIFACTS:" in r_all.stdout
        assert store.db.execute("SELECT COUNT(*) FROM pf_stale_notice_events").fetchone()[0] == 5
    finally:
        store.close()

    # Even if worker receipts contain unrelated/noisy stale strings, `pf_stale_notice_events` is authoritative.
    w1_dir = run_dir / WORKERS_DIRNAME / "w1"
    with archive(w1_dir) as db, db:
        _insert_receipt(
            db,
            "L1",
            "c1",
            "bash",
            {"command": "pf status"},
            {"exit_code": 0, "output": "STALE ARTIFACTS (99):\nSTALE TESTS (99):\n"},
        )

    _write_run_state(run_dir, arm=Arm.PF, run_id="TB4-R2-WP4-PF-001")
    summary = collect_summary_metrics(run_dir)
    # Distinct groups with art > 0: a104, a105, null#1, null#2 => 4 (a201 had 0 Tier A -> not recorded)
    # Distinct groups with test > 0: a104, a105, null#1, null#2 => 4
    assert summary.artifact_freshness.stale_artifacts_notices == 4
    assert summary.artifact_freshness.stale_tests_notices == 4


def test_metrics_new_run_with_empty_stale_notice_table_ignores_receipt_regex(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-pf-zero-stale"
    store, _ = _make_store(run_dir, {"src/app.py": "x = 1\n"})
    store.close()

    w1_dir = run_dir / WORKERS_DIRNAME / "w1"
    with archive(w1_dir) as db, db:
        _insert_receipt(
            db,
            "L1",
            "c1",
            "bash",
            {"command": "pf status"},
            {"exit_code": 0, "output": "STALE ARTIFACTS (1):\nSTALE TESTS (2):\n"},
        )

    _write_run_state(run_dir, arm=Arm.PF, run_id="TB4-R2-WP4-PF-002")
    summary = collect_summary_metrics(run_dir)
    assert summary.artifact_freshness.stale_artifacts_notices == 0
    assert summary.artifact_freshness.stale_tests_notices == 0


# ---------------------------------------------------------------------------
# 3. Hardened legacy fallback (PF-only, pf-command-gated, anchored, capped at 1)
# ---------------------------------------------------------------------------


def test_legacy_stale_fallback_hardening_and_git_arm_exclusion(tmp_path: Path) -> None:
    # Unit check on `_count_stale_mentions`: anchored + max 1 hit per receipt.
    compound_out = (
        "drafts: 0 | stale_artifacts: 0 | stale_tests: 6\n"
        "STALE ARTIFACTS: none\n"
        "STALE TESTS (6):\n"
        "  t1\n"
        "check: stale (scope=all) | drafts: 0 | stale_artifacts: 0 | stale_tests: 6\n"
        "STALE ARTIFACTS: none\n"
        "STALE TESTS (6):\n"
        "  t1\n"
    )
    assert _count_stale_mentions(compound_out) == (0, 1)

    # Mid-line mentions MUST NOT match (line-anchored).
    midline = 'note: output contained "STALE ARTIFACTS (2):" and "STALE TESTS (3):" inline\n'
    assert _count_stale_mentions(midline) == (0, 0)

    # Legacy PF run (no store.sqlite3 -> fallback path).
    pf_run = tmp_path / "run-pf-legacy"
    with archive(pf_run / WORKERS_DIRNAME / "w1") as db, db:
        # Non-pf command printing fake headers -> MUST be ignored!
        _insert_receipt(
            db,
            "L1",
            "c1",
            "bash",
            {"command": 'python3 -c \'print("STALE ARTIFACTS (1):\\nSTALE TESTS (2):")\''},
            {"exit_code": 0, "output": "STALE ARTIFACTS (1):\nSTALE TESTS (2):\n"},
        )
        # pf-fsop is NOT `pf` -> MUST be ignored!
        _insert_receipt(
            db,
            "L1",
            "c2",
            "bash",
            {"command": "pf-fsop read notes.txt"},
            {"exit_code": 0, "output": "STALE ARTIFACTS (1):\n"},
        )
        # Compound `pf sync && pf status && pf check` with duplicate STALE TESTS sections -> capped at 1!
        _insert_receipt(
            db,
            "L2",
            "c3",
            "bash",
            {"command": "pf sync && pf status && pf check"},
            {"exit_code": 0, "output": compound_out},
        )
        # Normal `pf status` with 1 stale artifact -> counts 1!
        _insert_receipt(
            db,
            "L3",
            "c4",
            "bash",
            {"command": "board list; /e2e_workspace/bin/pf status"},
            {"exit_code": 0, "output": "STALE ARTIFACTS (1):\n  results/out.npz@v1\n"},
        )
    _write_run_state(pf_run, arm=Arm.PF, run_id="TB4-R2-WP4-PF-LEGACY")
    pf_summary = collect_summary_metrics(pf_run)
    assert pf_summary.artifact_freshness.stale_artifacts_notices == 1
    assert pf_summary.artifact_freshness.stale_tests_notices == 1

    # Git arm MUST ALWAYS report (0, 0) even if a bash command outputs STALE headers.
    git_run = tmp_path / "run-git-legacy"
    with archive(git_run / WORKERS_DIRNAME / "w1") as db, db:
        _insert_receipt(
            db,
            "L1",
            "c1",
            "bash",
            {"command": "pf status || true"},
            {"exit_code": 0, "output": "STALE ARTIFACTS (1):\nSTALE TESTS (2):\n"},
        )
    _write_run_state(git_run, arm=Arm.GIT, run_id="TB4-R2-WP4-GIT-LEGACY")
    git_summary = collect_summary_metrics(git_run)
    assert git_summary.artifact_freshness.stale_artifacts_notices == 0
    assert git_summary.artifact_freshness.stale_tests_notices == 0


@pytest.mark.skipif(not _FROZEN_R2_PF_004.is_dir(), reason="Frozen TB4-R2-3.2-PF-004 run not present")
def test_frozen_tb4_r2_3_2_pf_004_legacy_stale_metrics_fixes_double_count() -> None:
    summary = collect_summary_metrics(_FROZEN_R2_PF_004)
    assert summary.artifact_freshness.stale_artifacts_notices == 0
    # Fixes PF-004 `pf sync && pf status && pf check` double-count (was 5, factually 4 bash receipts).
    assert summary.artifact_freshness.stale_tests_notices == 4


# ---------------------------------------------------------------------------
# 4. Objective trunk-membership / failure-evidence passive `DEAD_END` gate
# ---------------------------------------------------------------------------


def test_dead_end_passive_gate_objective_criteria_and_zero_path_hardcoding(tmp_path: Path) -> None:
    store, _ = _make_store(
        tmp_path,
        {
            "src/core.py": "def run():\n    return 1\n",
            "README.md": "# demo\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        rec1 = ActivityRecorder(store, "w1", boundary=v1)
        q2 = FileQueries(store, "w2")

        # Case 1 (DELIVER — condition (a)): existing trunk file `src/core.py` discarded with `-m`, no failure.
        _write_via_view(v1, "src/core.py", "def run():\n    return 99\n")
        d1 = discard(store, "w1", ["src/core.py"], note="Tried 99 on trunk file", boundary=v1)
        assert d1.record is not None and d1.record.last_failed_act_id is None
        assert d1.record.eligible_for_passive_notice is True

        # Case 2 (DELIVER — condition (b)): new unpublished file in existing trunk dir `src/` with `-m`, no failure.
        _write_via_view(v1, "src/new_helper.py", "HELPER = 1\n")
        d2 = discard(store, "w1", ["src/new_helper.py"], note="Helper in trunk dir failed review", boundary=v1)
        assert d2.record is not None and d2.record.last_failed_act_id is None

        # Case 3 (FILTER — none of a/b/c): new file in non-trunk dir `output/smoke.json` with `-m`, NO failure.
        _write_via_view(v1, "output/smoke.json", '{"ok": true}\n')
        d3 = discard(store, "w1", ["output/smoke.json"], note="Clean runtime artifact for integration", boundary=v1)
        assert d3.record is not None and d3.record.last_failed_act_id is None
        assert d3.record.eligible_for_passive_notice is True  # Contract untouched!

        # Case 4 (filtered despite failure): new file in non-trunk dir `sandbox/broken.json` WITH real failed command!
        s_fail = rec1.begin_activity("python3 run_broken.py", ".")
        _write_via_view(v1, "sandbox/broken.json", '{"bad": true}\n')
        rec1.finish_activity(
            s_fail,
            observation=CommandObservation(write_paths=("sandbox/broken.json",), exit_code=1),
            exit_code=1,
            stderr="RuntimeError: schema mismatch\n",
        )
        d4 = discard(store, "w1", ["sandbox/broken.json"], note="Schema generation crashed", boundary=v1)
        assert d4.record is not None and d4.record.last_failed_act_id is None

        # Verify passive delivery on w2:
        # (a) trunk file -> delivered
        ctx1 = q2.on_file_touch("src/core.py", op="write")
        assert any(n.kind == PassiveNoticeKind.DEAD_END and d1.record.dead_end_id in n.line for n in ctx1.notices)

        # (b) new file inside trunk dir `src/` -> delivered
        _write_via_view(v2, "src/new_helper.py", "HELPER = 2\n")
        ctx2 = q2.on_file_touch("src/new_helper.py", op="write")
        assert any(n.kind == PassiveNoticeKind.DEAD_END and d2.record.dead_end_id in n.line for n in ctx2.notices)

        # (filtered) non-trunk dir `output/smoke.json` without failure -> NOT passively delivered!
        _write_via_view(v2, "output/smoke.json", '{"ok": true}\n')
        ctx3 = q2.on_file_touch("output/smoke.json", op="write")
        assert not [n for n in ctx3.notices if n.kind == PassiveNoticeKind.DEAD_END]
        assert (
            store.db.execute(
                "SELECT COUNT(*) FROM pf_notice_deliveries WHERE kind = ? AND target_key = ?",
                (str(PassiveNoticeKind.DEAD_END), d3.record.dead_end_id),
            ).fetchone()[0]
            == 0
        )

        # Active queries (`pf show d3` and `pf log --dead-ends`) MUST remain 100% intact for filtered dead-end!
        kind, detail = q2.show(d3.record.dead_end_id)
        assert kind == "dead_end"
        assert detail.record.note == "Clean runtime artifact for integration"
        tlog = q2.trunk_log(dead_ends=True)
        assert any(de.record.dead_end_id == d3.record.dead_end_id for de in tlog.dead_ends)

        # (c) non-trunk dir `sandbox/broken.json` WITH real failure stays filtered.
        _write_via_view(v2, "sandbox/broken.json", '{"bad": false}\n')
        ctx4 = q2.on_file_touch("sandbox/broken.json", op="write")
        assert not any(n.kind == PassiveNoticeKind.DEAD_END for n in ctx4.notices)

        # Zero path hardcoding proof: once `output/` IS published to trunk, a new discard under `output/`
        # satisfies condition (b) (`parent_path in trunk_dirs`) and DOES deliver!
        _write_via_view(v1, "output/.keep", "")
        assert publish(store, "w1", "track output dir on trunk", ["output/.keep"], boundary=v1).state == "published"
        _write_via_view(v1, "output/tracked_dir_exp.json", '{"v": 1}\n')
        d5 = discard(store, "w1", ["output/tracked_dir_exp.json"], note="Bad output format", boundary=v1)
        assert d5.record is not None and d5.record.last_failed_act_id is None
        _write_via_view(v2, "output/tracked_dir_exp.json", '{"v": 2}\n')
        ctx5 = q2.on_file_touch("output/tracked_dir_exp.json", op="write")
        assert any(n.kind == PassiveNoticeKind.DEAD_END and d5.record.dead_end_id in n.line for n in ctx5.notices)
    finally:
        store.close()


@pytest.mark.skipif(
    not (_FROZEN_R2_PF_004 / PF_STATE_DIRNAME / STORE_DB_FILENAME).is_file(),
    reason="Frozen TB4-R2-3.2-PF-004 store.sqlite3 not present",
)
def test_readonly_frozen_pf004_filters_d3_to_d6_from_passive_delivery(tmp_path: Path) -> None:
    copy_db = tmp_path / "store.sqlite3"
    shutil.copy2(_FROZEN_R2_PF_004 / PF_STATE_DIRNAME / STORE_DB_FILENAME, copy_db)

    with Store(copy_db) as store:
        # Clear historical deliveries in our temp copy so we test the gate cleanly.
        with store.transaction():
            store.db.execute("DELETE FROM pf_notice_deliveries")

        q1 = FileQueries(store, "w1")
        q2 = FileQueries(store, "w2")
        for rel in (
            "output/crm_leads.json",
            "output/lead_sources.json",
            "output/reconciliation.json",
            "output/submission.json",
        ):
            for q in (q1, q2):
                ctx = q.on_file_touch(rel, op="write", record_touch=False)
                assert not [n for n in ctx.notices if n.kind == PassiveNoticeKind.DEAD_END], (
                    f"Expected d3-d6 filtered for {rel}, got {ctx.notices}"
                )

        # Active queries still inspect d3..d6 losslessly.
        for did in ("d3", "d4", "d5", "d6"):
            kind, detail = q1.show(did)
            assert kind == "dead_end"
            assert detail.record.dead_end_id == did


# ---------------------------------------------------------------------------
# 5. Prompt guidance, `pf run --help`, and `cli_format.py` polish
# ---------------------------------------------------------------------------


def test_wp4_prompt_run_help_and_cli_format_polish() -> None:
    pf_prompt = build_pf_workspace_prompt()
    git_prompt = build_git_workspace_prompt()

    assert 'pf discard [paths...] [-m "<lesson>"]' in pf_prompt
    assert 'pf discard [paths...] -m "<lesson>"' not in pf_prompt
    assert "dead-end" in pf_prompt
    assert "`rm` scratch" in pf_prompt
    assert "pf run --at-base -- <cmd>" in pf_prompt
    assert "read-only" in pf_prompt
    assert "freshness" in pf_prompt
    assert abs(len(pf_prompt) - len(git_prompt)) < 60
    assert pf_prompt.count("\n- ") == git_prompt.count("\n- ") == 3

    run_help = _SUB_HELP["run"]
    assert "read-only" in run_help
    assert "staleness" in run_help

    # `format_status_text`: `IN-FLIGHT ({len(tier_a)}):` aligns with Tier A count, not total.
    st_report = StatusReport(
        session_id="w1",
        basis=1,
        trunk_head=1,
        drafts=(),
        staleness=StalenessReport(session_id="w1", stale_artifacts=(), stale_tests=()),
        in_flight_peers=(
            {"author_label": "w2", "action": "editing", "path": "src/a.py", "symbols": [], "tier": "A"},
            {"author_label": "w2", "action": "editing", "path": "src/b.py", "symbols": [], "tier": "A"},
            {"author_label": "w3", "action": "creating", "path": "tmp_priv/c.py", "symbols": [], "tier": "B"},
            {"author_label": "w3", "action": "creating", "path": "tmp_priv/d.py", "symbols": [], "tier": "B"},
            {"author_label": "w3", "action": "creating", "path": "tmp_priv/e.py", "symbols": [], "tier": "B"},
        ),
    )
    st_txt = format_status_text(st_report, show_all=False)
    assert "IN-FLIGHT (2):" in st_txt
    assert "IN-FLIGHT (5):" not in st_txt
    assert "+3 unpublished peer draft(s) outside trunk dirs (pf status --all)" in st_txt

    # `format_check_text`: in-flight activity (`ended_ns is None`) renders `(in-flight)`.
    in_flight_act = ActivityRecord(
        act_id="a9",
        session_id="w1",
        cmd="pf sync && pf check",
        cwd=".",
        exit_code=None,
        duration_ms=None,
        started_ns=1_000_000,
        ended_ns=None,
        reads=(),
        writes=(),
    )
    done_act = ActivityRecord(
        act_id="a8",
        session_id="w1",
        cmd="npm test",
        cwd=".",
        exit_code=0,
        duration_ms=42,
        started_ns=500_000,
        ended_ns=900_000,
        reads=(),
        writes=(),
    )
    chk_report = CheckReport(
        session_id="w1",
        basis=1,
        trunk_head=1,
        target_paths=(),
        drafts=(),
        staleness=StalenessReport(session_id="w1", stale_artifacts=(), stale_tests=()),
        recent_activities=(in_flight_act, done_act),
    )
    chk_txt = format_check_text(chk_report)
    assert "a9: pf sync && pf check (in-flight)" in chk_txt
    assert "exit=None" not in chk_txt
    assert "Nonems" not in chk_txt
    assert "a8: npm test (exit=0, 42ms, r=0, w=0)" in chk_txt
