"""Regression tests for WP-3:
1. Read/write lock separation and concurrent idempotency in `pf_core/queries.py`.
2. Duplicate `record_activity_output` removal in `pf_core/validation.py`.
3. Lightweight non-intrusive `pf run --check` hint in `pf_core/cli_format.py`.
"""

from __future__ import annotations

import os
import stat
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from pf_core.activity import ActivityRecorder
from pf_core.cli import PFCliDispatcher
from pf_core.cli_format import format_check_text, format_status_text
from pf_core.contracts import STORE_DB_FILENAME, Tier
from pf_core.observer import CommandObservation, ObservedCommandResult
from pf_core.plugin_api import TestCaseOutcome, TestCaseStatus, TestParseResult
from pf_core.publication import publish
from pf_core.queries import FileQueries, PassiveNoticeKind
from pf_core.staleness import StalenessReport
from pf_core.store import Store
from pf_core.validation import CheckReport, DraftEntry, StatusReport, ValidationRunner
from pf_core.view import View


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
    return Store.initialize(tmp_path / "pf-state" / STORE_DB_FILENAME, seed, origin="test:wp3")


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


@contextmanager
def _trace_sql(store: Store):
    statements: list[str] = []
    store.db.set_trace_callback(statements.append)
    try:
        yield statements
    finally:
        store.db.set_trace_callback(None)


def _has_begin_immediate(statements: list[str]) -> bool:
    return any(s.strip().upper().startswith("BEGIN IMMEDIATE") for s in statements)


def _writes_before_begin_immediate(statements: list[str]) -> list[str]:
    writes: list[str] = []
    for stmt in statements:
        upper = stmt.strip().upper()
        if upper.startswith("BEGIN IMMEDIATE"):
            break
        if upper.startswith(("INSERT", "UPDATE", "DELETE", "REPLACE")):
            writes.append(stmt)
    return writes


# ---------------------------------------------------------------------------
# 1. `pf_core/queries.py`: read/write lock separation & idempotency
# ---------------------------------------------------------------------------


def test_on_file_touch_skips_write_tx_when_nothing_to_persist(tmp_path: Path) -> None:
    with _make_store(tmp_path, {"src/app.py": "x = 1\n"}) as store:
        store.dispatch("w1", worker_id="w1")
        q = FileQueries(store, "w1")

        # record_touch=False with no pending notices -> pure read_transaction, ZERO BEGIN IMMEDIATE.
        with _trace_sql(store) as sql_log:
            res = q.on_file_touch("src/app.py", record_touch=False)
        assert res.notices == ()
        assert res.text == ""
        assert not _has_begin_immediate(sql_log)
        assert store.db.execute("SELECT COUNT(*) FROM named_touches").fetchone()[0] == 0

        # Nonexistent path with record_touch=True and no notices -> ZERO BEGIN IMMEDIATE.
        with _trace_sql(store) as sql_log:
            res_missing = q.on_file_touch("src/does_not_exist.py", record_touch=True)
        assert res_missing.notices == ()
        assert not _has_begin_immediate(sql_log)

        # First real touch with record_touch=True -> reads first, then short BEGIN IMMEDIATE for INSERT.
        with _trace_sql(store) as sql_log:
            res_first = q.on_file_touch("src/app.py", record_touch=True)
        assert res_first.notices == ()
        assert _has_begin_immediate(sql_log)
        assert _writes_before_begin_immediate(sql_log) == []
        assert [
            r["path"]
            for r in store.db.execute("SELECT path FROM named_touches WHERE session = 'w1'").fetchall()
        ] == ["src/app.py"]

        # Second touch of the same version with no new notices -> already recorded, ZERO BEGIN IMMEDIATE.
        with _trace_sql(store) as sql_log:
            res_second = q.on_file_touch("src/app.py", record_touch=True)
        assert res_second.notices == ()
        assert not _has_begin_immediate(sql_log)


def test_passive_context_for_paths_read_write_separation_and_batch_persist(tmp_path: Path) -> None:
    with _make_store(tmp_path, {"src/a.py": "A = 1\n", "src/b.py": "B = 1\n"}) as store:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")

        q2 = FileQueries(store, "w2")

        # Empty / no-op batch with record_touch=False -> ZERO BEGIN IMMEDIATE.
        with _trace_sql(store) as sql_log:
            res_ro = q2.passive_context_for_paths(["src/a.py", "src/b.py"], record_touch=False)
        assert res_ro.notices == ()
        assert not _has_begin_immediate(sql_log)

        # Peer w1 publishes an update to src/a.py.
        v1 = View(store, "w1")
        _write_via_view(v1, "src/a.py", "A = 2\n")
        pub_res = publish(store, "w1", reason="bump A", boundary=v1)
        assert pub_res.state == "published"

        # Batch evaluation for w2 collects reads in read_transaction(), then enters ONE short write tx.
        with _trace_sql(store) as sql_log:
            res_batch = q2.passive_context_for_paths(["src/a.py", "src/b.py"], record_touch=True)
        assert len(res_batch.notices) == 1
        assert res_batch.notices[0].kind == PassiveNoticeKind.PEER_UPDATE
        assert "src/a.py" in res_batch.text
        assert _writes_before_begin_immediate(sql_log) == []
        begin_immediates = [s for s in sql_log if s.strip().upper().startswith("BEGIN IMMEDIATE")]
        assert len(begin_immediates) == 1

        touched = {
            row[0]
            for row in store.db.execute("SELECT path FROM named_touches WHERE session = 'w2'").fetchall()
        }
        assert touched == {"src/a.py", "src/b.py"}

        # Repeat batch call: touches and deliveries already persisted -> ZERO BEGIN IMMEDIATE.
        with _trace_sql(store) as sql_log:
            res_repeat = q2.passive_context_for_paths(["src/a.py", "src/b.py"], record_touch=True)
        assert res_repeat.notices == ()
        assert res_repeat.text == ""
        assert not _has_begin_immediate(sql_log)


def test_concurrent_touch_and_delivery_between_read_and_write_tx_is_idempotent(tmp_path: Path) -> None:
    with _make_store(tmp_path, {"src/a.py": "A = 1\n", "src/b.py": "B = 1\n"}) as store:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")

        # Peer w1 publishes updates to both src/a.py and src/b.py.
        v1 = View(store, "w1")
        _write_via_view(v1, "src/a.py", "A = 2\n")
        _write_via_view(v1, "src/b.py", "B = 2\n")
        assert publish(store, "w1", reason="update both", boundary=v1).state == "published"

        q2 = FileQueries(store, "w2")
        orig_tx = store.transaction
        injected = {"done": False}

        # Simulate another worker call racing in between w2's read_transaction() and transaction(),
        # persisting src/a.py's named_touch and claiming src/a.py's peer_update delivery first.
        @contextmanager
        def racing_transaction(*, invalidate_meta: bool = True):
            if not injected["done"]:
                injected["done"] = True
                with Store(store.path) as concurrent_store:
                    concurrent_q = FileQueries(concurrent_store, "w2")
                    raced = concurrent_q.on_file_touch("src/a.py", record_touch=True)
                    assert len(raced.notices) == 1
            with orig_tx(invalidate_meta=invalidate_meta):
                yield

        store.transaction = racing_transaction  # type: ignore[method-assign]
        try:
            res = q2.passive_context_for_paths(["src/a.py", "src/b.py"], record_touch=True)
        finally:
            store.transaction = orig_tx  # type: ignore[method-assign]

        # src/a.py was already delivered by the racing call and MUST NOT be double-delivered;
        # src/b.py was still undelivered and MUST be delivered cleanly without IntegrityError.
        assert [n.path for n in res.notices] == ["src/b.py"]
        touched = {
            row[0]
            for row in store.db.execute("SELECT path FROM named_touches WHERE session = 'w2'").fetchall()
        }
        assert touched == {"src/a.py", "src/b.py"}


# ---------------------------------------------------------------------------
# 2. `pf_core/validation.py`: no duplicate `record_activity_output` write
# ---------------------------------------------------------------------------


def test_validation_run_silent_command_writes_zero_output_rows(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    with _make_store(tmp_path, {"src/app.py": "x = 1\n"}) as store:
        store.dispatch("w1", worker_id="w1")
        ws = tmp_path / "ws"
        ws.mkdir()
        runner = ValidationRunner(store, "w1", ws, trace_bin=None)

        calls: list[tuple[str, str, str]] = []
        orig_record = store.record_activity_output

        def spy_record(act_id: str, stdout: str, stderr: str) -> None:
            calls.append((act_id, stdout, stderr))
            orig_record(act_id, stdout, stderr)

        monkeypatch.setattr(store, "record_activity_output", spy_record)
        monkeypatch.setattr(
            "pf_core.validation.run_observed_command",
            lambda *args, **kwargs: ObservedCommandResult(
                returncode=0,
                stdout=b"",
                stderr=b"",
                observation=CommandObservation(exit_code=0, duration_ms=5),
                events=(),
            ),
        )

        res = runner.run(["true"])
        assert res.returncode == 0
        assert calls == []
        assert store.get_activity_output(res.act_id) is None
        assert store.db.execute("SELECT COUNT(*) FROM pf_activity_outputs").fetchone()[0] == 0


def test_validation_run_nonempty_output_persists_once_via_finish_activity(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    with _make_store(tmp_path, {"src/app.py": "x = 1\n"}) as store:
        store.dispatch("w1", worker_id="w1")
        ws = tmp_path / "ws"
        ws.mkdir()
        runner = ValidationRunner(store, "w1", ws, trace_bin=None)

        calls: list[tuple[str, str, str]] = []
        orig_record = store.record_activity_output

        def spy_record(act_id: str, stdout: str, stderr: str) -> None:
            calls.append((act_id, stdout, stderr))
            orig_record(act_id, stdout, stderr)

        monkeypatch.setattr(store, "record_activity_output", spy_record)
        monkeypatch.setattr(
            "pf_core.validation.run_observed_command",
            lambda *args, **kwargs: ObservedCommandResult(
                returncode=0,
                stdout=b"ok output\n",
                stderr=b"warn line\n",
                observation=CommandObservation(exit_code=0, duration_ms=7),
                events=(),
            ),
        )

        res = runner.run(["echo", "ok"])
        assert res.returncode == 0
        assert len(calls) == 1
        assert calls[0] == (res.act_id, "ok output\n", "warn line\n")
        saved = store.get_activity_output(res.act_id)
        assert saved is not None
        assert saved["stdout"] == "ok output\n"
        assert saved["stderr"] == "warn line\n"


# ---------------------------------------------------------------------------
# 3. `pf_core/cli_format.py`: lightweight non-intrusive `pf run --check` hint
# ---------------------------------------------------------------------------


def test_pf_run_check_hint_lifecycle_in_status_and_check(tmp_path: Path) -> None:
    with _make_store(tmp_path, {"src/app.py": "x = 1\n"}) as store:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        ws = tmp_path / "ws"
        ws.mkdir()
        cli = PFCliDispatcher(ValidationRunner(store, "w1", ws, boundary=v1))

        # 1) Clean idle workspace (0 drafts, 0 activities, 0 tracked tests):
        #    `pf status` stays quiet (no help: noise), while `pf check` shows the neutral single-line hint.
        r_status_idle = cli.dispatch(["status"])
        assert r_status_idle.exit_code == 0
        assert "help:" not in r_status_idle.stdout

        r_check_idle = cli.dispatch(["check"])
        assert r_check_idle.exit_code == 0
        assert "pf run --check -- <cmd>" in r_check_idle.stdout
        assert "pf.toml [tests]" in r_check_idle.stdout
        hint_lines = [ln for ln in r_check_idle.stdout.splitlines() if "pf run --check" in ln]
        assert len(hint_lines) == 1
        for coercive in ("must", "always", "required"):
            assert coercive not in hint_lines[0].lower()

        # 2) Once the worker edits a draft (still 0 tracked tests), `pf status` surfaces the hint concisely.
        _write_via_view(v1, "src/app.py", "x = 2\n")
        r_status_draft = cli.dispatch(["status"])
        assert r_status_draft.exit_code == 0
        assert "help:" in r_status_draft.stdout
        assert "pf run --check -- <cmd>" in r_status_draft.stdout
        assert "pf.toml [tests]" in r_status_draft.stdout

        # 3) Once any test activity is tracked (even when all tests are fresh!), both `pf status`
        #    and `pf check` stop emitting the hint so there is zero spam.
        recorder = ActivityRecorder(store, "w1", boundary=v1)
        scope = recorder.begin_activity("python3 verify.py", ".")
        act = recorder.finish_activity(
            scope,
            observation=CommandObservation(read_paths=("src/app.py",), exit_code=0),
            exit_code=0,
            stdout="PASS\n",
        )
        store.record_activity_test_cases(
            act.act_id,
            TestParseResult(
                act_id=act.act_id,
                framework="script",
                cases=(
                    TestCaseOutcome(
                        nodeid="verify.py",
                        status=TestCaseStatus.PASS,
                        file_path="verify.py",
                        framework="script",
                    ),
                ),
            ),
        )

        r_status_tracked = cli.dispatch(["status"])
        assert r_status_tracked.exit_code == 0
        assert "pf run --check" not in r_status_tracked.stdout

        r_check_tracked = cli.dispatch(["check"])
        assert r_check_tracked.exit_code == 0
        assert "pf run --check" not in r_check_tracked.stdout


def test_format_status_and_check_respect_explicit_has_tracked_tests_flag() -> None:
    draft = DraftEntry(path="src/a.py", version=2, tier=Tier.SOURCE, mode=stat.S_IFREG | 0o644, size=10)
    fresh_staleness = StalenessReport(session_id="w1", stale_artifacts=(), stale_tests=())

    st_untracked = StatusReport(
        session_id="w1",
        basis=1,
        trunk_head=1,
        drafts=(draft,),
        staleness=fresh_staleness,
        has_tracked_tests=False,
    )
    txt_untracked = format_status_text(st_untracked)
    assert "pf run --check -- <cmd>" in txt_untracked
    assert "pf.toml [tests]" in txt_untracked

    st_tracked = StatusReport(
        session_id="w1",
        basis=1,
        trunk_head=1,
        drafts=(draft,),
        staleness=fresh_staleness,
        has_tracked_tests=True,
    )
    txt_tracked = format_status_text(st_tracked)
    assert "pf run --check" not in txt_tracked

    chk_untracked = CheckReport(
        session_id="w1",
        basis=1,
        trunk_head=1,
        target_paths=(),
        drafts=(),
        staleness=fresh_staleness,
        has_tracked_tests=False,
    )
    assert "pf run --check -- <cmd>" in format_check_text(chk_untracked)

    chk_tracked = CheckReport(
        session_id="w1",
        basis=1,
        trunk_head=1,
        target_paths=(),
        drafts=(),
        staleness=fresh_staleness,
        has_tracked_tests=True,
    )
    assert "pf run --check" not in format_check_text(chk_tracked)
