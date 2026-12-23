"""Unit & integration acceptance tests for TB4-R4-4.2 (in-flight lifecycle, collision kinds, bulk reads, privacy, legacy DBs)."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sqlite3
import stat
import time
from pathlib import Path

from pf_core.activity import ActivityRecorder, CommandObservation
from pf_core.cli_format import format_status_text
from pf_core.contracts import PassiveNoticeKind
from pf_core.dead_ends import discard
from pf_core.publication import publish, sync
from pf_core.queries import FileQueries
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_core.view import View


def _make_store(tmp_path: Path, files: dict[str, str | bytes]) -> tuple[Store, Path]:
    seed = tmp_path / "seed"
    seed.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        target = seed / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_text(content, encoding="utf-8")
    db_path = tmp_path / "pf-state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="tb4-r4-4.2-unit")
    return store, db_path


def _write_via_view(view: View, path: str, content: str | bytes, mode: int = 0o644) -> None:
    raw = content.encode("utf-8") if isinstance(content, str) else content
    parts = path.split("/")
    cur = ""
    for part in parts[:-1]:
        cur = f"{cur}/{part}" if cur else part
        with contextlib.suppress(OSError):
            view.create(cur, stat.S_IFDIR | 0o755, pid=100)
    try:
        fh = view.open(path, os.O_WRONLY | os.O_TRUNC, pid=100)
    except OSError:
        fh = view.create(path, stat.S_IFREG | mode, pid=100)
    try:
        if raw:
            view.write(fh, raw, 0, pid=100)
        view.flush(fh, pid=100)
    finally:
        view.release(fh, pid=100)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# 1. Cycle-keyed lifecycle: publish / discard / unlink re-arm & within-cycle dedupe
# ---------------------------------------------------------------------------


def test_in_flight_rearms_after_discard_and_unlink_and_dedupes_within_cycle(tmp_path: Path) -> None:
    """Verify cycle termination & re-arm across discard, silent discard, unlink, and multi-edit cycles."""
    store, _ = _make_store(
        tmp_path,
        {
            "pkg/calc.go": "package pkg\nfunc Sum(a, b int) int { return a + b }\n",
            "pkg/helper.go": "package pkg\nfunc Helper() int { return 1 }\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        q1 = FileQueries(store, "w1")

        # Cycle 1: w2 edits pkg/calc.go multiple times in the SAME unpublished draft cycle.
        _write_via_view(v2, "pkg/calc.go", "package pkg\nfunc Sum(a, b int) int { return a + b + 1 }\n")
        c1_id = store.db.execute(
            "SELECT draft_cycle_id FROM changes WHERE session='w2' AND path='pkg/calc.go'"
        ).fetchone()[0]
        assert c1_id is not None

        res_c1 = q1.on_file_touch("pkg/calc.go", op="read")
        inf_c1 = [n for n in res_c1.notices if n.kind == PassiveNoticeKind.IN_FLIGHT]
        assert len(inf_c1) == 1
        assert inf_c1[0].metadata["draft_cycle_id"] == c1_id
        assert inf_c1[0].metadata["collision_kind"] == "read_then_peer_write"

        # Peer edits same file again AND syncs an unrelated trunk change -> SAME cycle, ZERO repeat!
        _write_via_view(v2, "pkg/calc.go", "package pkg\nfunc Sum(a, b int) int { return a + b + 2 }\n")
        _write_via_view(v1, "pkg/helper.go", "package pkg\nfunc Helper() int { return 2 }\n")
        assert publish(store, "w1", "update helper", ["pkg/helper.go"], boundary=v1).state == "published"
        assert sync(store, "w2", boundary=v2).state == "synced"

        c1_id_after = store.db.execute(
            "SELECT draft_cycle_id FROM changes WHERE session='w2' AND path='pkg/calc.go'"
        ).fetchone()[0]
        assert c1_id_after == c1_id
        assert not [n for n in q1.on_file_touch("pkg/calc.go", op="read").notices if n.kind == PassiveNoticeKind.IN_FLIGHT]

        # w2 discards Cycle 1 (silent discard) -> cycle terminates; w2 edits again -> Cycle 2 re-arms!
        d_res = discard(store, "w2", ["pkg/calc.go"])
        assert d_res.discarded is True

        _write_via_view(v2, "pkg/calc.go", "package pkg\nfunc Sum(a, b int) int { return a + b + 3 }\n")
        c2_id = store.db.execute(
            "SELECT draft_cycle_id FROM changes WHERE session='w2' AND path='pkg/calc.go'"
        ).fetchone()[0]
        assert c2_id is not None and c2_id != c1_id

        res_c2 = q1.on_file_touch("pkg/calc.go", op="read")
        inf_c2 = [n for n in res_c2.notices if n.kind == PassiveNoticeKind.IN_FLIGHT]
        assert len(inf_c2) == 1
        assert inf_c2[0].metadata["draft_cycle_id"] == c2_id
        assert not [n for n in q1.on_file_touch("pkg/calc.go", op="read").notices if n.kind == PassiveNoticeKind.IN_FLIGHT]

        # w2 discards Cycle 2 with explicit `-m` note -> edits again -> Cycle 3 re-arms cleanly alongside dead-end!
        d_noted = discard(store, "w2", ["pkg/calc.go"], note="Overflow on int32")
        assert d_noted.discarded is True
        _write_via_view(v2, "pkg/calc.go", "package pkg\nfunc Sum(a, b int) int { return a + b + 4 }\n")
        c3_id = store.db.execute(
            "SELECT draft_cycle_id FROM changes WHERE session='w2' AND path='pkg/calc.go'"
        ).fetchone()[0]
        assert c3_id is not None and c3_id not in {c1_id, c2_id}
        res_c3 = q1.on_file_touch("pkg/calc.go", op="read")
        assert any(n.kind == PassiveNoticeKind.IN_FLIGHT and n.metadata["draft_cycle_id"] == c3_id for n in res_c3.notices)
        assert any(n.kind == PassiveNoticeKind.DEAD_END for n in res_c3.notices)

        # Unlink of newly created trunk-dir file terminates cycle; recreate re-arms!
        _write_via_view(v2, "pkg/fresh.go", "package pkg\nfunc Fresh() int { return 1 }\n")
        f_c1 = q1.on_file_touch("pkg/fresh.go", op="read")
        assert any(n.kind == PassiveNoticeKind.IN_FLIGHT for n in f_c1.notices)
        assert not [n for n in q1.on_file_touch("pkg/fresh.go", op="read").notices if n.kind == PassiveNoticeKind.IN_FLIGHT]

        v2.unlink("pkg/fresh.go", os.getpid())
        _write_via_view(v2, "pkg/fresh.go", "package pkg\nfunc Fresh() int { return 2 }\n")
        f_c2 = q1.on_file_touch("pkg/fresh.go", op="read")
        assert any(n.kind == PassiveNoticeKind.IN_FLIGHT for n in f_c2.notices)
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 2. Collision kinds: read_then_peer_write vs both_writing (unit, activity, status)
# ---------------------------------------------------------------------------


def test_in_flight_distinguishes_read_then_peer_write_and_both_writing(tmp_path: Path) -> None:
    """Verify collision_kind distinction across direct touches, bash activities, and pf status."""
    store, _ = _make_store(
        tmp_path,
        {
            "src/read_only.c": "int f(void) { return 1; }\n",
            "src/both_edit.c": "int g(void) { return 2; }\n",
            "src/untouched.c": "int h(void) { return 3; }\n",
            "src/pre_draft.c": "int k(void) { return 4; }\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        q1 = FileQueries(store, "w1")

        # w2 edits all four C files (unpublished drafts).
        _write_via_view(v2, "src/read_only.c", "int f(void) { /* SECRET_F */ return 10; }\n")
        _write_via_view(v2, "src/both_edit.c", "int g(void) { /* SECRET_G */ return 20; }\n")
        _write_via_view(v2, "src/untouched.c", "int h(void) { /* SECRET_H */ return 30; }\n")
        _write_via_view(v2, "src/pre_draft.c", "int k(void) { /* SECRET_K */ return 40; }\n")

        # w1 already holds an unpublished draft on src/pre_draft.c -> even op="read" reports both_writing!
        _write_via_view(v1, "src/pre_draft.c", "int k(void) { return 44; }\n")
        res_pre = q1.on_file_touch("src/pre_draft.c", op="read")
        inf_pre = [n for n in res_pre.notices if n.kind == PassiveNoticeKind.IN_FLIGHT]
        assert len(inf_pre) == 1
        assert inf_pre[0].metadata["collision_kind"] == "both_writing"
        assert "[both_writing; unpublished draft]" in inf_pre[0].line
        assert "SECRET_K" not in res_pre.text

        # Single bash activity by w1 that READS src/read_only.c and WRITES src/both_edit.c!
        rec1 = ActivityRecorder(store, "w1", boundary=v1)
        scope = rec1.begin_activity("cat src/read_only.c && echo '// w1' >> src/both_edit.c", ".")
        _write_via_view(v1, "src/both_edit.c", "int g(void) { return 22; }\n")
        rec1.finish_activity(
            scope,
            observation=CommandObservation(
                read_paths=("src/read_only.c",),
                write_paths=("src/both_edit.c",),
                exit_code=0,
            ),
        )
        ctx_act = q1.passive_context_for_activity(scope.act_id)
        inf_act = [n for n in ctx_act.notices if n.kind == PassiveNoticeKind.IN_FLIGHT]
        assert len(inf_act) == 2
        # both_writing must sort ahead of read_then_peer_write!
        assert inf_act[0].path == "src/both_edit.c"
        assert inf_act[0].metadata["collision_kind"] == "both_writing"
        assert "[both_writing; unpublished draft]" in inf_act[0].line
        assert inf_act[1].path == "src/read_only.c"
        assert inf_act[1].metadata["collision_kind"] == "read_then_peer_write"
        assert "[read_then_peer_write; unpublished draft]" in inf_act[1].line
        for secret in ("SECRET_F", "SECRET_G", "SECRET_H", "SECRET_K"):
            assert secret not in ctx_act.text

        # `in_flight_peers()` & `pf status` reflect live collision_kind accurately (and sort both_writing first).
        peers = q1.in_flight_peers()
        by_path = {p.path: p for p in peers}
        assert by_path["src/both_edit.c"].collision_kind == "both_writing"
        assert by_path["src/pre_draft.c"].collision_kind == "both_writing"
        assert by_path["src/read_only.c"].collision_kind == "read_then_peer_write"
        assert by_path["src/untouched.c"].collision_kind is None
        # Both `both_writing` entries precede `read_then_peer_write`, which precedes `None`.
        kinds_ordered = [p.collision_kind for p in peers]
        assert kinds_ordered[:2] == ["both_writing", "both_writing"]
        assert kinds_ordered[2] == "read_then_peer_write"
        assert kinds_ordered[3] is None

        ws_w1 = tmp_path / "ws-w1"
        ws_w1.mkdir()
        st_report = ValidationRunner(store, "w1", ws_w1, boundary=v1).status()
        st_txt = format_status_text(st_report, show_all=True)
        assert "[both_writing; unpublished]" in st_txt
        assert "[read_then_peer_write; unpublished]" in st_txt
        assert "src/untouched.c" in st_txt
        for secret in ("SECRET_F", "SECRET_G", "SECRET_H", "SECRET_K"):
            assert secret not in st_txt
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 3. Bulk read (120+ paths): display aggregation WITHOUT dropping read evidence
# ---------------------------------------------------------------------------


def test_bulk_read_120_paths_aggregates_display_without_dropping_read_evidence(tmp_path: Path) -> None:
    """120-file bulk read keeps all 120 read edges & named_touches while aggregating in-flight display."""
    files = {f"src/mod_{i:03d}.py": f"VAL_{i} = {i}\n" for i in range(120)}
    store, _ = _make_store(tmp_path, files)
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        q1 = FileQueries(store, "w1")
        q2 = FileQueries(store, "w2")

        # w2 edits 12 of the 120 files with unpublished drafts + unpublished notes (must never leak!).
        peer_edited = [f"src/mod_{i:03d}.py" for i in range(12)]
        for idx, p in enumerate(peer_edited):
            _write_via_view(v2, p, f"VAL_{idx} = 999  # SECRET_BULK_TOKEN_{idx}\n")
            q2.note(p, f"PRIVATE_DRAFT_NOTE_{idx}")

        # w1 writes 1 of those 12 files (mod_000) and bulk-reads all 120 files in one bash activity!
        all_paths = tuple(sorted(files.keys()))
        rec1 = ActivityRecorder(store, "w1", boundary=v1)
        scope = rec1.begin_activity("rg VAL_ src/ && echo '# w1' >> src/mod_000.py", ".")
        _write_via_view(v1, "src/mod_000.py", "VAL_0 = 123\n")
        rec1.finish_activity(
            scope,
            observation=CommandObservation(
                read_paths=all_paths,
                write_paths=("src/mod_000.py",),
                exit_code=0,
            ),
        )

        # Evaluate passive context under the frozen 600-char auto-reminder budget!
        ctx = q1.passive_context_for_activity(scope.act_id, max_chars=600)
        assert len(ctx.text) <= 600

        # Underlying read evidence MUST NOT be dropped by bulk-read count!
        read_count = int(
            store.db.execute(
                "SELECT COUNT(DISTINCT path) FROM pf_activity_reads WHERE act_id = ?",
                (scope.act_id,),
            ).fetchone()[0]
        )
        touch_count = int(
            store.db.execute(
                "SELECT COUNT(DISTINCT path) FROM named_touches WHERE session = 'w1'",
            ).fetchone()[0]
        )
        assert read_count == 120
        assert touch_count == 120

        # Display separates both_writing (1 file: mod_000) and aggregated read_then_peer_write (11 files)!
        inf = [n for n in ctx.notices if n.kind == PassiveNoticeKind.IN_FLIGHT]
        assert len(inf) == 2
        assert inf[0].path == "src/mod_000.py"
        assert inf[0].metadata["collision_kind"] == "both_writing"
        assert inf[1].metadata["collision_kind"] == "read_then_peer_write"
        assert inf[1].metadata["aggregated"] is True
        assert inf[1].metadata["count"] == 11
        assert len(inf[1].metadata["paths"]) == 11
        assert "w2 editing 11 files" in inf[1].line
        assert "+9 more; pf status" in inf[1].line
        assert "[read_then_peer_write; unpublished drafts]" in inf[1].line

        # Zero draft bytes or unpublished draft notes leaked anywhere!
        dumped = json.dumps(ctx.to_dict(), ensure_ascii=False)
        assert "SECRET_BULK_TOKEN" not in dumped
        assert "PRIVATE_DRAFT_NOTE" not in dumped

        # Repeating the exact 120-file bulk read emits ZERO repeats (all 12 cycle keys claimed)!
        ctx_repeat = q1.passive_context_for_paths(all_paths, max_chars=600)
        assert not [n for n in ctx_repeat.notices if n.kind == PassiveNoticeKind.IN_FLIGHT]

        # Now w2 publishes mod_005 and starts a NEW edit cycle on mod_005 -> ONLY mod_005 re-arms!
        assert publish(store, "w2", "pub mod_005", ["src/mod_005.py"], boundary=v2).state == "published"
        assert sync(store, "w1", boundary=v1).state == "synced"
        _write_via_view(v2, "src/mod_005.py", "VAL_5 = 777  # SECRET_CYCLE2\n")

        ctx_c2 = q1.passive_context_for_paths(all_paths, max_chars=600)
        inf_c2 = [n for n in ctx_c2.notices if n.kind == PassiveNoticeKind.IN_FLIGHT]
        assert len(inf_c2) == 1
        assert inf_c2[0].path == "src/mod_005.py"
        assert inf_c2[0].metadata.get("aggregated") is not True
        assert "SECRET_CYCLE2" not in ctx_c2.text
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 4. Delivery confirmation (`pending_notices`), crash retry & restart persistence
# ---------------------------------------------------------------------------


def test_in_flight_pending_notices_crash_retry_and_reopen_persistence(tmp_path: Path) -> None:
    """Unconfirmed crash does not drop in-flight notice; confirmed delivery persists across reopen."""
    store, db_path = _make_store(
        tmp_path,
        {"src/a.py": "A = 1\n", "src/b.py": "B = 1\n"},
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v2 = View(store, "w2")
        _write_via_view(v2, "src/a.py", "A = 2\n")
        _write_via_view(v2, "src/b.py", "B = 2\n")

        # Turn 1 crashes before confirm_notices -> NOT written to pf_notice_deliveries!
        q1 = FileQueries(store, "w1")
        pending: list[dict] = []
        q1.pending_notices = pending
        ctx1 = q1.passive_context_for_paths(["src/a.py", "src/b.py"], logical_id="t1", call_id="c1")
        assert len(ctx1.notices) == 1
        assert ctx1.notices[0].metadata["aggregated"] is True
        assert len(pending) == 1
        assert len(pending[0]["keys"]) == 2
        # Same turn second call is deduped via pending_notices without DB commit.
        assert q1.passive_context_for_paths(["src/a.py", "src/b.py"], logical_id="t1", call_id="c2").is_empty

        # Simulate crash: discard unconfirmed pending list and reopen Store.
        store.close()
    finally:
        store.close()

    with Store(db_path) as store2:
        q1_r = FileQueries(store2, "w1")
        pending_r: list[dict] = []
        q1_r.pending_notices = pending_r
        # After unconfirmed crash, notice MUST re-emit instead of being permanently silenced!
        ctx_retry = q1_r.passive_context_for_paths(["src/a.py", "src/b.py"], logical_id="t1", call_id="c1_retry")
        assert len(ctx_retry.notices) == 1
        assert ctx_retry.notices[0].metadata["count"] == 2
        # Now confirm after ok LLM turn -> persisted to SQLite!
        q1_r.confirm_notices(pending_r)

    # Reopen again after confirmation -> cycle keys are persisted and deduped!
    with Store(db_path) as store3:
        q1_p = FileQueries(store3, "w1")
        assert q1_p.passive_context_for_paths(["src/a.py", "src/b.py"]).is_empty


# ---------------------------------------------------------------------------
# 5. Legacy pre-R4 SQLite DB: read-only zero-write & additive upgrade safety
# ---------------------------------------------------------------------------


def test_legacy_db_without_draft_cycle_id_readonly_and_upgrade(tmp_path: Path) -> None:
    """Pre-R4 DB without `changes.draft_cycle_id` opens read-only with 0 writes and migrates cleanly."""
    store, db_path = _make_store(tmp_path, {"src/app.py": "X = 1\n"})
    store.dispatch("w1", worker_id="w1")
    store.dispatch("w2", worker_id="w2")
    v2 = View(store, "w2")
    _write_via_view(v2, "src/app.py", "X = 2\n")
    # Simulate pre-R4 delivery record using legacy key `w2:src/app.py`.
    with store.transaction(invalidate_meta=False):
        store.db.execute(
            """
            INSERT INTO pf_notice_deliveries(session, kind, target_key, delivered_at)
            VALUES('w1', 'in_flight', 'w2:src/app.py', '2026-12-20T00:00:00Z')
            """
        )
    store.close()

    # Rebuild `changes` table WITHOUT `draft_cycle_id` to simulate an exact pre-R4 SQLite database.
    raw = sqlite3.connect(db_path)
    try:
        raw.execute("PRAGMA foreign_keys=OFF")
        raw.executescript(
            """
            CREATE TABLE changes_legacy(
                session TEXT NOT NULL REFERENCES sessions(id),
                path TEXT NOT NULL,
                version INTEGER NOT NULL REFERENCES versions(id),
                base INTEGER REFERENCES versions(id),
                PRIMARY KEY(session, path)
            );
            INSERT INTO changes_legacy(session, path, version, base)
                SELECT session, path, version, base FROM changes;
            DROP TABLE changes;
            ALTER TABLE changes_legacy RENAME TO changes;
            PRAGMA wal_checkpoint(TRUNCATE);
            """
        )
        raw.commit()
    finally:
        raw.close()

    before_sha = _sha256_file(db_path)

    # 1) Read-only open: ZERO writes, ZERO DDL, graceful NULL draft_cycle_id!
    with Store(db_path, read_only=True) as ro_store:
        assert ro_store.has_changes_draft_cycle_id() is False
        peers = FileQueries(ro_store, "w1").in_flight_peers()
        assert len(peers) == 1
        assert peers[0].path == "src/app.py"
        assert peers[0].draft_cycle_id is None
        assert peers[0].delivery_key() == "w2:src/app.py"
    assert _sha256_file(db_path) == before_sha

    # 2) Writable upgrade: adds nullable column without backfilling existing pre-R4 row,
    #    respects legacy delivery key during pre-R4 cycle, then re-arms with `:cycle:` on new cycle!
    with Store(db_path) as rw_store:
        assert rw_store.has_changes_draft_cycle_id() is True
        legacy_cycle = rw_store.db.execute(
            "SELECT draft_cycle_id FROM changes WHERE session='w2' AND path='src/app.py'"
        ).fetchone()[0]
        assert legacy_cycle is None

        q1 = FileQueries(rw_store, "w1")
        # Legacy delivery key `w2:src/app.py` prevents spurious re-spam during the pre-R4 cycle.
        assert not [n for n in q1.on_file_touch("src/app.py", op="read").notices if n.kind == PassiveNoticeKind.IN_FLIGHT]

        # Even if w2 edits again within the pre-R4 draft cycle, draft_cycle_id stays NULL (no spam).
        v2_rw = View(rw_store, "w2")
        _write_via_view(v2_rw, "src/app.py", "X = 3\n")
        assert (
            rw_store.db.execute(
                "SELECT draft_cycle_id FROM changes WHERE session='w2' AND path='src/app.py'"
            ).fetchone()[0]
            is None
        )
        assert not [n for n in q1.on_file_touch("src/app.py", op="read").notices if n.kind == PassiveNoticeKind.IN_FLIGHT]

        # Once w2 publishes the pre-R4 cycle and starts a brand-new R4 cycle -> re-arms with `:cycle:`!
        assert publish(rw_store, "w2", "finish pre-r4 cycle", ["src/app.py"], boundary=v2_rw).state == "published"
        v1_rw = View(rw_store, "w1")
        assert sync(rw_store, "w1", boundary=v1_rw).state == "synced"
        _write_via_view(v2_rw, "src/app.py", "X = 4\n")

        new_cycle = rw_store.db.execute(
            "SELECT draft_cycle_id FROM changes WHERE session='w2' AND path='src/app.py'"
        ).fetchone()[0]
        assert new_cycle is not None
        ctx_new = q1.on_file_touch("src/app.py", op="read")
        inf_new = [n for n in ctx_new.notices if n.kind == PassiveNoticeKind.IN_FLIGHT]
        assert len(inf_new) == 1
        assert inf_new[0].metadata["draft_cycle_id"] == new_cycle


# ---------------------------------------------------------------------------
# 6. Non-triggering controls: Tier B, Tier 2, idle-parked, expired window, self
# ---------------------------------------------------------------------------


def test_in_flight_permission_and_scope_controls_never_trigger_or_leak(tmp_path: Path) -> None:
    """Tier B private dirs, Tier 2 artifacts, idle-parked peers, stale >30m drafts, and self drafts stay silent."""
    store, _ = _make_store(
        tmp_path,
        {
            "src/shared_trunk.py": "S = 1\n",
            "pf.toml": '[shared]\npatterns = ["shared_dir/**"]\n',
            "shared_dir/buf.txt": "init\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        q1 = FileQueries(store, "w1")

        # 1) Tier B private subdir (even when w1 ALSO writes the exact same path -> both_writing blocked!).
        _write_via_view(v2, "priv_w2/secret_tool.py", "SECRET_B = 'NO_LEAK'\n")
        _write_via_view(v1, "priv_w2/secret_tool.py", "LOCAL_B = 1\n")
        assert not [
            n
            for n in q1.on_file_touch("priv_w2/secret_tool.py", op="write").notices
            if n.kind == PassiveNoticeKind.IN_FLIGHT
        ]

        # 2) Tier 2 binary artifact never triggers passive in_flight.
        _write_via_view(v2, "src/model.bin", b"\x00\x01\x02\x03" * 256)
        assert not [
            n
            for n in q1.on_file_touch("src/model.bin", op="read").notices
            if n.kind == PassiveNoticeKind.IN_FLIGHT
        ]

        # 3) Self draft never triggers in_flight for self.
        _write_via_view(v1, "src/shared_trunk.py", "S = 2\n")
        assert not [
            n
            for n in q1.on_file_touch("src/shared_trunk.py", op="write").notices
            if n.kind == PassiveNoticeKind.IN_FLIGHT
        ]

        # 4) Idle-parked peer & expired (>30m) draft produce 0 in_flight.
        _write_via_view(v2, "src/shared_trunk.py", "S = 3\n")
        store.set_session_idle("w2", True)
        assert q1.in_flight_peers(paths=["src/shared_trunk.py"]) == []
        store.set_session_idle("w2", False)
        assert len(q1.in_flight_peers(paths=["src/shared_trunk.py"])) == 1
        future_ns = time.time_ns() + int(3600 * 1_000_000_000)
        assert q1.in_flight_peers(paths=["src/shared_trunk.py"], now_ns=future_ns) == []
    finally:
        store.close()

