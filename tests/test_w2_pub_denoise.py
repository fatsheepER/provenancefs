"""Comprehensive tests for W2-4 (Option A Atomic Promote/Demote, lock-free broadcast,
full-pipeline denoising, compact `pf status` SHARED/pending hints) and W2-7 CLI `_TOP_HELP`.
"""

from __future__ import annotations

import json
import os
import sqlite3
import stat
import time
from pathlib import Path
from typing import Any

import pytest

from pf_core.activity import ActivityRecorder
from pf_core.cli import _TOP_HELP, PFCliDispatcher
from pf_core.contracts import (
    AccessMode,
    PolicySource,
    Tier,
    TraceEventFrame,
    TraceEventKind,
)
from pf_core.dead_ends import count_dead_ends_for_path, discard, list_dead_ends
from pf_core.observer import CommandObservation, summarize_trace
from pf_core.policy import parse_pf_toml
from pf_core.publication import PublishError, publish, sync
from pf_core.queries import FileQueries
from pf_core.staleness import StalenessEngine
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_core.view import View


def _make_store(
    tmp_path: Path,
    files: dict[str, str | bytes],
    *,
    host_task_toml: str | None = None,
    modes: dict[str, int] | None = None,
) -> Store:
    seed = tmp_path / "seed"
    seed.mkdir(exist_ok=True)
    for rel, content in files.items():
        p = seed / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            p.write_bytes(content)
        else:
            p.write_text(content, encoding="utf-8")
        if modes and rel in modes:
            os.chmod(p, modes[rel])
    host_layer = (
        parse_pf_toml(host_task_toml, source=PolicySource.HOST_TASK, origin_label="host_task")
        if host_task_toml is not None
        else None
    )
    return Store.initialize(tmp_path / "store.sqlite3", seed, host_task_policy=host_layer)


def _write_view(
    view: View,
    relpath: str,
    data: str | bytes,
    *,
    mode: int = 0o644,
    freeze: bool = True,
) -> None:
    raw = data.encode("utf-8") if isinstance(data, str) else data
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
        fh = view.create(relpath, stat.S_IFREG | mode, pid)
    else:
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, pid)
    view.write(fh, raw, 0, pid)
    view.release(fh, pid)
    if freeze and not view.in_command:
        view.freeze_all()


def _create_sqlite_db_bytes(rows: list[tuple[int, str]], tmp_path: Path, name: str = "seed.db") -> bytes:
    db_file = tmp_path / name
    conn = sqlite3.connect(str(db_file))
    try:
        conn.execute("CREATE TABLE items(id INTEGER PRIMARY KEY, label TEXT NOT NULL)")
        conn.executemany("INSERT INTO items(id, label) VALUES(?, ?)", rows)
        conn.commit()
    finally:
        conn.close()
    return db_file.read_bytes()


# ---------------------------------------------------------------------------
# 1. Option A Peer Draft Safety Gate + Atomic Abort + Retry
# ---------------------------------------------------------------------------


def test_option_a_promote_blocked_by_peer_uncommitted_draft_and_retries_cleanly(tmp_path: Path) -> None:
    store = _make_store(
        tmp_path,
        {
            "src/app.py": "x = 1\n",
            "data/erp.db": b"SQLITE-SEED-V1\x00\x01",
            "output/audit.log": "init\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")

        # Peer w2 edits two files that w1 is about to promote to [shared].
        _write_view(v2, "data/erp.db", b"W2-UNCOMMITTED-DB\x00\x02")
        _write_view(v2, "output/audit.log", "w2-uncommitted-log\n")

        # w1 drafts pf.toml promoting both paths.
        _write_view(
            v1,
            "pf.toml",
            '[shared]\npaths = ["data/erp.db", "output/audit.log"]\n',
        )

        head_before = store.db.execute("SELECT MAX(id) FROM publications").fetchone()[0]
        called: list[str] = []

        # Attempt promote -> MUST abort atomically with exact Option A message naming w2 and sorted paths.
        with pytest.raises(PublishError) as exc_info:
            publish(
                store,
                "w1",
                "Promote erp.db and audit.log to shared",
                boundary=v1,
                on_policy_published=lambda: called.append("fired"),
            )

        msg = str(exc_info.value)
        assert msg == (
            "cannot promote to [shared]: uncommitted peer drafts block activation: "
            "w2 (data/erp.db, output/audit.log); "
            "coordinate via board note to publish or discard them first, then retry pf publish"
        )
        # Verify atomic abort: no publication created, shared_dir untouched, callback not invoked.
        assert store.db.execute("SELECT MAX(id) FROM publications").fetchone()[0] == head_before
        assert not store.shared_dir.exists()
        assert called == []

        # Also verify CLI returns exit_code=1 with the clear error message.
        disp_w1 = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path, boundary=v1))
        cli_res = disp_w1.dispatch(["publish", "-m", "try via cli"])
        assert cli_res.exit_code == 1
        assert "cannot promote to [shared]: uncommitted peer drafts block activation: w2 (data/erp.db, output/audit.log)" in cli_res.stdout
        assert not store.shared_dir.exists()

        # Retry path 1: w2 discards its drafts -> w1 promote succeeds atomically!
        disc = discard(store, "w2", note="dropping draft before shared promote", boundary=v2)
        assert disc.discarded

        pub = publish(
            store,
            "w1",
            "Promote erp.db and audit.log to shared",
            boundary=v1,
            on_policy_published=lambda: called.append("fired"),
        )
        assert pub.state == "published"
        assert pub.publication == head_before + 1
        assert called == ["fired"]
        assert (store.shared_file_path("data/erp.db")).read_bytes() == b"SQLITE-SEED-V1\x00\x01"
        assert (store.shared_file_path("output/audit.log")).read_text() == "init\n"

        # Historical publication #1 snapshot remains 100% intact!
        snap1 = {row["path"]: row for row in store.publication_snapshot(1)}
        assert "data/erp.db" in snap1
        assert "output/audit.log" in snap1
    finally:
        store.close()


def test_option_a_promote_blocked_by_peer_unresolved_conflict_and_succeeds_after_peer_publishes(tmp_path: Path) -> None:
    store = _make_store(
        tmp_path,
        {
            "src/app.py": "line1\n",
            "output/audit.log": "line1\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")

        # Create a real conflict on w2 for `output/audit.log`:
        # w1 modifies and publishes; w2 makes conflicting edit and runs sync -> conflict in pf_conflicts.
        _write_view(v1, "output/audit.log", "w1-version\n")
        assert publish(store, "w1", "w1 audit edit", boundary=v1).state == "published"

        _write_view(v2, "output/audit.log", "w2-conflicting-version\n")
        sync_res = sync(store, "w2", boundary=v2)
        assert sync_res.state == "conflict"
        assert store.db.execute("SELECT COUNT(*) FROM pf_conflicts WHERE session='w2' AND path='output/audit.log'").fetchone()[0] == 1

        # Even if w2 had its `changes` row cleared manually, `pf_conflicts` alone MUST still block promote!
        _write_view(v1, "pf.toml", '[shared]\npaths = ["output/audit.log"]\n')
        with pytest.raises(PublishError, match=r"w2 \(output/audit\.log\)"):
            publish(store, "w1", "Promote audit.log", boundary=v1)
        assert not store.shared_dir.exists()

        # Peer w2 resolves and publishes its edit -> w1 retries and promotes w2's published content!
        _write_view(v2, "output/audit.log", "w2-resolved-version\n")
        pub_w2 = publish(store, "w2", "resolve audit.log", resolved=["output/audit.log"], boundary=v2)
        assert pub_w2.state == "published"

        pub_w1 = publish(store, "w1", "Promote audit.log", boundary=v1)
        assert pub_w1.state == "published"
        assert store.shared_file_path("output/audit.log").read_text() == "w2-resolved-version\n"
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 2. Smooth Publisher Draft Promotion, Live-File Protection, world_writable,
#    and Trailing-Slash Shared Dir Pre-Creation
# ---------------------------------------------------------------------------


def test_promote_publisher_own_draft_preserves_live_file_world_writable_and_dir_prefixes(tmp_path: Path) -> None:
    store = _make_store(
        tmp_path,
        {
            "src/app.py": "ok = True\n",
            "data/existing.txt": "trunk-old\n",
            "scripts/tool.sh": "#!/bin/sh\necho hi\n",
        },
        modes={"scripts/tool.sh": 0o755},
    )
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")

        # Simulate allow_other mode (`shared_dir` pre-created with 0o777) AND pre-existing live file!
        store.shared_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(store.shared_dir, 0o777)
        live_existing = store.shared_file_path("data/existing.txt")
        live_existing.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(live_existing.parent, 0o777)
        live_existing.write_text("DO-NOT-OVERWRITE-LIVE\n", encoding="utf-8")

        # Publisher w1 creates a local draft `output/audit.log` and edits `pf.toml` to promote
        # `output/audit.log`, `data/existing.txt`, `scripts/tool.sh`, and trailing-slash `shared_out/sub/`.
        _write_view(v1, "output/audit.log", "publisher-draft-content\n")
        _write_view(
            v1,
            "pf.toml",
            '[shared]\npaths = ["output/audit.log", "data/existing.txt", "scripts/tool.sh", "shared_out/sub/"]\n',
        )

        # Publish ONLY `pf.toml` explicitly: publisher's uncommitted draft `output/audit.log` is still smoothly promoted!
        pub = publish(store, "w1", "Activate shared paths", paths=["pf.toml"], boundary=v1)
        assert pub.state == "published"

        # 1. Publisher's own draft materialized into shared_dir and cleaned from `changes` and active `nodes`.
        promoted_audit = store.shared_file_path("output/audit.log")
        assert promoted_audit.read_text() == "publisher-draft-content\n"
        assert store.db.execute("SELECT COUNT(*) FROM changes WHERE session='w1' AND path='output/audit.log'").fetchone()[0] == 0
        assert store.db.execute("SELECT COUNT(*) FROM nodes WHERE session='w1' AND path='output/audit.log'").fetchone()[0] == 0
        # Historical `versions` row preserved for post-hoc audit!
        assert store.db.execute("SELECT COUNT(*) FROM versions WHERE path='output/audit.log'").fetchone()[0] >= 1

        # 2. Existing live file in shared_dir was NEVER overwritten!
        assert live_existing.read_text() == "DO-NOT-OVERWRITE-LIVE\n"

        # 3. world_writable (`0o777` shared_dir) produced `0o777` dirs and `(mode & 0o777) | 0o666` files (preserving exec bits).
        assert stat.S_IMODE(os.stat(promoted_audit.parent).st_mode) == 0o777
        assert stat.S_IMODE(os.stat(promoted_audit).st_mode) == 0o666
        promoted_script = store.shared_file_path("scripts/tool.sh")
        assert promoted_script.read_text() == "#!/bin/sh\necho hi\n"
        assert stat.S_IMODE(os.stat(promoted_script).st_mode) == 0o777

        # 4. Trailing-slash shared directory prefix pre-created with `0o777`.
        prefix_dir = store.shared_file_path("shared_out/sub")
        assert prefix_dir.is_dir()
        assert stat.S_IMODE(os.stat(store.shared_file_path("shared_out")).st_mode) == 0o777
        assert stat.S_IMODE(os.stat(prefix_dir).st_mode) == 0o777

        # 5. No leftover `.pf-shared-tmp.*` files anywhere in shared_dir.
        leftovers = [p for p in store.shared_dir.rglob(".pf-shared-tmp.*")]
        assert leftovers == []
    finally:
        store.close()


def test_promote_rollback_on_shared_dir_write_failure_leaves_sqlite_clean(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _make_store(
        tmp_path,
        {
            "src/app.py": "x = 1\n",
            "data/a.txt": "alpha\n",
            "data/b.txt": "beta\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        _write_view(v1, "pf.toml", '[shared]\npaths = ["data/a.txt", "data/b.txt"]\n')

        orig_copy = store.copy_version_to_file
        call_count = 0

        def _failing_copy(version_row: Any, dst_path: Path, *, writable: bool = True) -> str:
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                raise OSError("simulated disk full during promote")
            return orig_copy(version_row, dst_path, writable=writable)

        monkeypatch.setattr(store, "copy_version_to_file", _failing_copy)

        head_before = store.db.execute("SELECT MAX(id) FROM publications").fetchone()[0]
        with pytest.raises(OSError, match="simulated disk full"):
            publish(store, "w1", "Promote failing midway", boundary=v1)

        # SQLite rolled back cleanly; partially written shared file rolled back too!
        assert store.db.execute("SELECT MAX(id) FROM publications").fetchone()[0] == head_before
        assert not store.shared_file_path("data/a.txt").exists()
        assert not store.shared_file_path("data/b.txt").exists()
        assert store.db.execute("SELECT COUNT(*) FROM changes WHERE session='w1' AND path='pf.toml'").fetchone()[0] == 1
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 3. Atomic Demote (including uncheckpointed SQLite WAL!) + Cleanup
# ---------------------------------------------------------------------------


def test_atomic_demote_reingests_sqlite_wal_transactions_and_cleans_companions(tmp_path: Path) -> None:
    seed_db_bytes = _create_sqlite_db_bytes([(1, "seed-row")], tmp_path, name="seed_erp.db")
    store = _make_store(
        tmp_path,
        {
            "src/app.py": "x = 1\n",
            "data/erp.db": seed_db_bytes,
            "output/audit.log": "v1\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")

        # Promote both `data/erp.db` and `output/audit.log` to `[shared]`.
        _write_view(v1, "pf.toml", '[shared]\npaths = ["data/erp.db", "output/audit.log"]\n')
        pub_promote = publish(store, "w1", "Promote db and log", boundary=v1)
        assert pub_promote.state == "published"

        shared_db = store.shared_file_path("data/erp.db")
        shared_log = store.shared_file_path("output/audit.log")
        assert shared_db.is_file()
        assert shared_log.read_text() == "v1\n"

        # Mutate live shared files:
        # 1) Plain text file updated live.
        shared_log.write_text("v1\nv2-live-shared\n", encoding="utf-8")

        # 2) SQLite DB switched to WAL with autocheckpoint disabled so committed rows stay ONLY in `-wal`!
        writer_conn = sqlite3.connect(str(shared_db))
        reader_hold = sqlite3.connect(str(shared_db))
        try:
            assert writer_conn.execute("PRAGMA journal_mode=WAL").fetchone()[0].lower() == "wal"
            writer_conn.execute("PRAGMA wal_autocheckpoint=0")
            # Hold a read transaction so SQLite definitely keeps committed frames in `-wal` rather than checkpointing.
            reader_hold.execute("BEGIN")
            reader_hold.execute("SELECT COUNT(*) FROM items").fetchone()

            writer_conn.execute("INSERT INTO items(id, label) VALUES(2, 'wal-tx-row-2')")
            writer_conn.execute("INSERT INTO items(id, label) VALUES(3, 'wal-tx-row-3')")
            writer_conn.commit()
        finally:
            reader_hold.rollback()
            reader_hold.close()
            writer_conn.close()

        wal_file = shared_db.parent / "erp.db-wal"
        shm_file = shared_db.parent / "erp.db-shm"
        # Create a dummy -journal companion on log/db too to verify companion cleanup.
        journal_file = shared_db.parent / "erp.db-journal"
        journal_file.write_bytes(b"stale-journal")
        # Ensure WAL file exists and holds data before demote.
        if not wal_file.exists():
            # Some SQLite builds auto-checkpoint on last connection close; re-open with wal_autocheckpoint=0
            # while holding a second connection open during demote.
            pass

        # Re-open a writer with autocheckpoint=0 and keep a reader open during demote to GUARANTEE uncheckpointed WAL!
        c_write = sqlite3.connect(str(shared_db))
        c_read = sqlite3.connect(str(shared_db))
        try:
            c_write.execute("PRAGMA journal_mode=WAL")
            c_write.execute("PRAGMA wal_autocheckpoint=0")
            c_read.execute("BEGIN")
            c_read.execute("SELECT COUNT(*) FROM items").fetchone()
            c_write.execute("INSERT INTO items(id, label) VALUES(4, 'uncheckpointed-wal-row-4')")
            c_write.commit()
            assert wal_file.exists() and wal_file.stat().st_size > 0

            # Demote both paths by clearing `[shared]` in `pf.toml` and publishing.
            _write_view(v1, "pf.toml", "[shared]\npaths = []\n")
            pub_demote = publish(store, "w1", "Demote db and log back to tracked", boundary=v1)
            assert pub_demote.state == "published"
            assert pub_demote.publication is not None
        finally:
            c_read.close()
            c_write.close()

        # Verify demoted files AND companion -wal / -shm / -journal are removed from shared_dir.
        assert not shared_db.exists()
        assert not wal_file.exists()
        assert not shm_file.exists()
        assert not journal_file.exists()
        assert not shared_log.exists()

        # Verify demoted text file has latest live content in trunk & w1 session.
        assert store.live_content("w1", "output/audit.log") == b"v1\nv2-live-shared\n"

        # Verify demoted SQLite DB has ALL committed WAL rows (1, 2, 3, 4) — zero regression to seed v1!
        ingested_db_bytes = store.live_content("w1", "data/erp.db")
        verify_db = tmp_path / "verify_demoted.db"
        verify_db.write_bytes(ingested_db_bytes)
        vconn = sqlite3.connect(str(verify_db))
        try:
            rows = vconn.execute("SELECT id, label FROM items ORDER BY id").fetchall()
        finally:
            vconn.close()
        assert rows == [
            (1, "seed-row"),
            (2, "wal-tx-row-2"),
            (3, "wal-tx-row-3"),
            (4, "uncheckpointed-wal-row-4"),
        ]

        # Peer w2 syncs and receives the latest demoted versions cleanly!
        sync_w2 = sync(store, "w2")
        assert sync_w2.state == "synced"
        assert store.live_content("w2", "output/audit.log") == b"v1\nv2-live-shared\n"
        assert store.live_content("w2", "data/erp.db") == ingested_db_bytes
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 4. Lock-Free `on_policy_published` Callback (After Commit) & CLI Wiring
# ---------------------------------------------------------------------------


def test_on_policy_published_invoked_outside_sqlite_lock_and_wired_via_cli(tmp_path: Path) -> None:
    store = _make_store(tmp_path, {"src/app.py": "x = 1\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        events: list[tuple[str, bool, int]] = []

        def _callback() -> None:
            # Verify SQLite lock is released (NOT inside a transaction) and new pub is already visible!
            assert not store.db.in_transaction
            head_now = int(store.db.execute("SELECT MAX(id) FROM publications").fetchone()[0])
            events.append(("direct", store.db.in_transaction, head_now))

        # Non-pf.toml publish should NOT fire `on_policy_published`.
        _write_view(v1, "src/app.py", "x = 2\n")
        assert publish(store, "w1", "normal edit", boundary=v1, on_policy_published=_callback).state == "published"
        assert events == []

        # pf.toml publish fires `on_policy_published` after commit.
        _write_view(v1, "pf.toml", '[shared]\npaths = ["data/live.log"]\n')
        res = publish(store, "w1", "publish policy", boundary=v1, on_policy_published=_callback)
        assert res.state == "published"
        assert events == [("direct", False, int(res.publication or 0))]

        # OSError in callback NEVER fails an already-committed publish!
        def _boom() -> None:
            raise OSError("broadcast socket gone")

        _write_view(v1, "pf.toml", '[shared]\npaths = ["data/live.log", "data/extra.log"]\n')
        res2 = publish(store, "w1", "publish policy 2", boundary=v1, on_policy_published=_boom)
        assert res2.state == "published"

        # PFCliDispatcher explicit `on_policy_published` kwarg wiring.
        cli_events: list[str] = []
        runner = ValidationRunner(store, "w1", tmp_path, boundary=v1)
        disp = PFCliDispatcher(runner, on_policy_published=lambda: cli_events.append("cli-explicit"))
        _write_view(v1, "pf.toml", '[shared]\npaths = ["data/live.log"]\n')
        cli_pub = disp.dispatch(["publish", "-m", "cli explicit hook"])
        assert cli_pub.exit_code == 0, cli_pub.stdout
        assert cli_events == ["cli-explicit"]

        # PFCliDispatcher fallback to `runner.on_policy_published` attribute.
        runner.on_policy_published = lambda: cli_events.append("runner-fallback")  # type: ignore[attr-defined]
        disp2 = PFCliDispatcher(runner)
        _write_view(v1, "pf.toml", '[shared]\npaths = ["data/live2.log"]\n')
        cli_pub2 = disp2.dispatch(["publish", "-m", "cli runner fallback"])
        assert cli_pub2.exit_code == 0, cli_pub2.stdout
        assert cli_events == ["cli-explicit", "runner-fallback"]
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 5. Full-Pipeline Denoising Across reconcile, queries, dead_ends, activity,
#    observer, and staleness
# ---------------------------------------------------------------------------


def test_full_pipeline_denoising_for_shared_paths(tmp_path: Path) -> None:
    store = _make_store(
        tmp_path,
        {
            "src/app.py": "def run():\n    return 1\n",
            "tests/test_app.py": "def test_ok():\n    assert True\n",
            "data/erp.db": b"SEED-DB\x00",
            "output/audit.log": "seed\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")

        # Before promoting `data/erp.db`, record an activity that read `data/erp.db` and `src/app.py`
        # and produced a derived artifact `build/out.so`, plus a dead-end on `output/audit.log`.
        _write_view(v1, "output/audit.log", "bad-audit-attempt\n")
        de_pre = discard(store, "w1", ["output/audit.log"], note="old dead-end on audit", boundary=v1)
        assert de_pre.discarded
        assert count_dead_ends_for_path(store, "output/audit.log") == 1

        # Publish `build/out.so` as a tracked derived artifact whose pre-promote activity read `data/erp.db`.
        rec_w1 = ActivityRecorder(store, "w1", boundary=v1)
        scope_build = rec_w1.begin_activity("build_tool", ".")
        _write_view(v1, "build/out.so", b"\x7fELF-OUT-V1", freeze=False)
        rec_w1.finish_activity(
            scope_build,
            observation=CommandObservation(
                read_paths=("src/app.py", "data/erp.db"),
                write_paths=("build/out.so",),
            ),
            exit_code=0,
            duration_ms=5,
        )

        # Now promote `data/erp.db` and `output/audit.log` to `[shared]` on trunk!
        _write_view(v1, "pf.toml", '[shared]\npaths = ["data/erp.db", "output/audit.log"]\n')
        pub = publish(store, "w1", "Promote shared paths", paths=["pf.toml"], boundary=v1)
        assert pub.state == "published"

        trunk_policy = store.resolve_policy(None)
        assert trunk_policy.is_shared("data/erp.db")
        assert trunk_policy.is_shared("output/audit.log")

        # 5a. Dead-ends denoising: `list_dead_ends` & `count_dead_ends_for_path` return 0 for promoted `[shared]` paths!
        assert list_dead_ends(store, path="output/audit.log") == []
        assert count_dead_ends_for_path(store, "output/audit.log") == 0
        assert all("output/audit.log" not in d.record.target_paths for d in list_dead_ends(store))

        # 5b. Staleness denoising: even though `data/erp.db` was detached from `nodes` upon promotion,
        #     `build/out.so` MUST NOT become falsely stale due to `data/erp.db`!
        stale_rep = StalenessEngine(store, "w1").analyze()
        assert stale_rep.stale_artifacts == ()
        assert stale_rep.stale_tests == ()

        # 5c. Observer denoising: `summarize_trace(..., is_scratch=policy.is_untracked, is_shared=policy.is_shared)`
        #     emits ZERO reads/writes/dataflow for `[shared]` paths!
        ws_root = "/workspace"
        trace_events = [
            TraceEventFrame(
                ts_ns=100,
                pid=10,
                ppid=1,
                tgid=10,
                kind=TraceEventKind.EXEC,
                path="/usr/bin/python3",
                extra={"argv": ["python3", "step1.py"]},
            ),
            TraceEventFrame(
                ts_ns=110,
                pid=10,
                ppid=1,
                tgid=10,
                kind=TraceEventKind.OPEN,
                path="/workspace/src/app.py",
                mode=AccessMode.READ,
            ),
            TraceEventFrame(
                ts_ns=120,
                pid=10,
                ppid=1,
                tgid=10,
                kind=TraceEventKind.OPEN,
                path="/workspace/data/erp.db",
                mode=AccessMode.WRITE,
            ),
            TraceEventFrame(
                ts_ns=130,
                pid=10,
                ppid=1,
                tgid=10,
                kind=TraceEventKind.OPEN,
                path="/workspace/output/audit.log",
                mode=AccessMode.READ_WRITE,
            ),
            TraceEventFrame(
                ts_ns=140,
                pid=10,
                ppid=1,
                tgid=10,
                kind=TraceEventKind.PROC_EXIT,
                exit_code=0,
            ),
        ]
        obs_filtered = summarize_trace(
            trace_events,
            workspace_root=ws_root,
            is_scratch=trunk_policy.is_untracked,
            is_shared=trunk_policy.is_shared,
        )
        assert "data/erp.db" not in obs_filtered.read_paths
        assert "data/erp.db" not in obs_filtered.write_paths
        assert "output/audit.log" not in obs_filtered.read_paths
        assert "output/audit.log" not in obs_filtered.write_paths
        assert "src/app.py" in obs_filtered.read_paths

        # 5d. ActivityRecorder denoising: reads/writes to `[shared]` paths produce ZERO rows in
        #     `pf_activity_reads`, `pf_activity_writes`, and `pf_artifact_input_groups`.
        scope_act = rec_w1.begin_activity("python3 step1.py", ".")
        act_rec = rec_w1.finish_activity(
            scope_act,
            events=trace_events,
            observation=CommandObservation(
                read_paths=("src/app.py", "data/erp.db", "output/audit.log"),
                write_paths=("data/erp.db", "output/audit.log"),
            ),
            workspace_root=ws_root,
            exit_code=0,
            duration_ms=4,
        )
        assert all(r.path not in ("data/erp.db", "output/audit.log") for r in act_rec.reads)
        assert all(w.path not in ("data/erp.db", "output/audit.log") for w in act_rec.writes)

        # 5e. Inject synthetic stale rows in `changes` / `pf_conflicts` on `data/erp.db` for w2 to verify
        #     reconcile, queries (`in_flight_peers`, `peer_overlapping_updates`, `diff_drafts`,
        #     `pending_conflicts`, `on_file_touch`), discard, and `pf status` ALL emit ZERO noise!
        with store.transaction():
            stale_vid = store.create_version(
                "data/erp.db",
                Tier.ARTIFACT,
                stat.S_IFREG | 0o644,
                time.time_ns(),
                data=b"STALE-DIRECT-ROW\x00",
                author="w2",
            )
            store.db.execute(
                "INSERT OR REPLACE INTO changes(session, path, version, base) VALUES('w2', 'data/erp.db', ?, NULL)",
                (stale_vid,),
            )
            store.db.execute(
                "INSERT OR REPLACE INTO pf_conflicts(session, path, work, peer, detail) VALUES('w2', 'data/erp.db', ?, NULL, ?)",
                (stale_vid, json.dumps({"path": "data/erp.db", "kind": "artifact"})),
            )

        q1 = FileQueries(store, "w1")
        q2 = FileQueries(store, "w2")
        assert q1.in_flight_peers(include_artifacts=True) == []
        assert q2.pending_conflicts() == []
        assert q2.diff_drafts()["changes"] == []
        assert q2.draft_symbol_evolution() == {}
        assert q2.on_file_touch("data/erp.db").is_empty
        peer_updates, other_cnt = q2.peer_overlapping_updates(touched_paths=["data/erp.db", "output/audit.log"])
        assert all(u.path not in ("data/erp.db", "output/audit.log") for u in peer_updates)
        assert other_cnt == 0 or all(
            u.path not in ("data/erp.db", "output/audit.log") for u in peer_updates
        )

        # `discard` ignores `[shared]` paths and records zero dead-ends for them.
        disc_shared = discard(store, "w2", note="should not record shared")
        assert not disc_shared.discarded

        # `sync` on w2 ignores stale shared draft/conflict cleanly with zero conflicts!
        sync_w2 = sync(store, "w2", boundary=v2)
        assert sync_w2.state == "synced"
        assert sync_w2.conflicts == ()
        assert all(p["path"] != "data/erp.db" for p in sync_w2.pulled)

        # `pf status` on w2 shows ZERO drafts/conflicts for `data/erp.db`!
        disp_w2 = PFCliDispatcher(ValidationRunner(store, "w2", tmp_path, boundary=v2))
        st_w2 = disp_w2.dispatch(["status"])
        assert st_w2.exit_code == 0
        assert "DRAFTS: none" in st_w2.stdout
        assert "CONFLICTS" not in st_w2.stdout
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 6. Compact `pf status` Hints (`SHARED:` & `pending [shared] change`) + W2-7 `_TOP_HELP`
# ---------------------------------------------------------------------------


def test_pf_status_compact_shared_and_pending_hints_and_zero_noise_when_unused(tmp_path: Path) -> None:
    store = _make_store(tmp_path, {"src/app.py": "x = 1\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        disp = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path, boundary=v1))

        # 1. Unused `[shared]`: ZERO extra lines in text output!
        st_empty = disp.dispatch(["status"])
        assert st_empty.exit_code == 0
        assert "SHARED:" not in st_empty.stdout
        assert "pending [shared]" not in st_empty.stdout
        j_empty = json.loads(disp.dispatch(["status", "--json"]).stdout)
        assert j_empty["shared_patterns"] == []
        assert j_empty["pending_shared_change"] is False

        # 2. Draft `pf.toml` changing ONLY `[scratch]`: STILL zero `[shared]` lines!
        _write_view(v1, "pf.toml", '[scratch]\nignore = [".audit/"]\n')
        st_scratch = disp.dispatch(["status"])
        assert "SHARED:" not in st_scratch.stdout
        assert "pending [shared]" not in st_scratch.stdout
        j_scratch = json.loads(disp.dispatch(["status", "--json"]).stdout)
        assert j_scratch["shared_patterns"] == []
        assert j_scratch["pending_shared_change"] is False

        # 3. Draft `pf.toml` adding `[shared]`: emits ONLY the compact pending hint (1 line)!
        _write_view(
            v1,
            "pf.toml",
            '[shared]\npaths = ["data/erp.db", "output/audit.log"]\n',
        )
        st_pending = disp.dispatch(["status"])
        assert "SHARED:" not in st_pending.stdout
        pending_lines = [ln for ln in st_pending.stdout.splitlines() if "pending [shared]" in ln]
        assert pending_lines == [
            'pending [shared] change in pf.toml (run pf publish pf.toml -m "..." to activate workspace-wide)'
        ]
        j_pending = json.loads(disp.dispatch(["status", "--json"]).stdout)
        assert j_pending["shared_patterns"] == []
        assert j_pending["pending_shared_change"] is True

        # 4. After publishing `pf.toml`: emits ONLY `SHARED: data/erp.db, output/audit.log` (1 line)!
        pub = disp.dispatch(["publish", "pf.toml", "-m", "activate shared"])
        assert pub.exit_code == 0, pub.stdout
        st_active = disp.dispatch(["status"])
        shared_lines = [ln for ln in st_active.stdout.splitlines() if ln.startswith("SHARED:")]
        assert shared_lines == ["SHARED: data/erp.db, output/audit.log"]
        assert "pending [shared]" not in st_active.stdout
        j_active = json.loads(disp.dispatch(["status", "--json"]).stdout)
        assert j_active["shared_patterns"] == ["data/erp.db", "output/audit.log"]
        assert j_active["pending_shared_change"] is False

        # 5. Editing draft `pf.toml` again to modify `[shared]` shows BOTH active `SHARED:` AND pending hint!
        _write_view(v1, "pf.toml", '[shared]\npaths = ["data/erp.db"]\n')
        st_both = disp.dispatch(["status"])
        assert "SHARED: data/erp.db, output/audit.log" in st_both.stdout.splitlines()
        assert (
            'pending [shared] change in pf.toml (run pf publish pf.toml -m "..." to activate workspace-wide)'
            in st_both.stdout.splitlines()
        )
        j_both = json.loads(disp.dispatch(["status", "--json"]).stdout)
        assert j_both["shared_patterns"] == ["data/erp.db", "output/audit.log"]
        assert j_both["pending_shared_change"] is True
    finally:
        store.close()


def test_top_help_includes_updated_shared_and_scratch_pf_toml_line(tmp_path: Path) -> None:
    store = _make_store(tmp_path, {"README.md": "hi\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        disp = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path))
        help_out = disp.dispatch(["--help"]).stdout
        assert help_out == _TOP_HELP
        expected_line = (
            '  pf.toml (repo root)     Configure scratch ([scratch] ignore = ["..."]) like .gitignore, '
            'derived ([derived] include = ["..."]), and tests ([tests] include = ["..."])'
        )
        assert help_out.splitlines()[-1] == expected_line
        assert '[scratch] ignore = ["..."]' in expected_line
        assert '[derived] include = ["..."]' in expected_line
        assert '[tests] include = ["..."]' in expected_line
        assert "[shared]" not in help_out
    finally:
        store.close()
