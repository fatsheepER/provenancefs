"""Comprehensive unit & integration tests for R5 PF core UX redesign.

Covers:
1. `pf_conflict_events` schema, idempotent backfill from `pf_sync_events`, and recording in `sync()`/`publish()`.
2. `dead_end`: deletion of blind session-wide fallback in `_find_last_failed_activity()`, same-path-only
   passive triggering, real `target_paths` formatting (`path (+N files)`), and per-path symbol scoping.
3. `pf_context` capture-after-cap + strict 6-level priority + Channel 1 SQL fix + Branch A conflict rescue
   after `basis == head` + Branch B unsynced-only (`peer_pub_id > basis`) + Tier 2/binary formatting +
   Priority 6 Tier 2 artifact causal upstream updates.
4. Channel 3 `in_flight`: same-path passive touch, 30-minute active window (`max_idle_sec = 1800`),
   and zero-hardcoding Tier A vs Tier B classification & collapsing.
5. `STALE COMMANDS`: `_strip_leading_timeout()` + `mkdir -p <dir> &&` normalization, and Pass 3 skipping
   non-zero `exit_code` and deleted directly-invoked script files (unless surviving outputs exist).
6. `pf status` reordered layout & caps/priorities, plus non-blocking trailing `STALE ARTIFACTS` on
   successful `pf sync` and `pf publish` (text & `--json`).
"""

from __future__ import annotations

import json
import os
import stat
import time
from pathlib import Path

from pf_core.activity import ActivityRecorder
from pf_core.cli import PFCliDispatcher
from pf_core.cli_format import (
    DEFAULT_STATUS_DEAD_ENDS_LIMIT,
    DEFAULT_STATUS_DRAFTS_LIMIT,
    DEFAULT_STATUS_HELP_LIMIT,
    DEFAULT_STATUS_IN_FLIGHT_LIMIT,
    DEFAULT_STATUS_PEER_UPDATES_LIMIT,
    DEFAULT_STATUS_STALE_ARTIFACTS_LIMIT,
    DEFAULT_STATUS_STALE_COMMANDS_LIMIT,
    format_status_text,
)
from pf_core.contracts import STORE_REQUIRED_TABLES, PassiveNoticeKind, Tier
from pf_core.dead_ends import discard
from pf_core.observer import CommandObservation
from pf_core.publication import publish, sync
from pf_core.queries import DEFAULT_IN_FLIGHT_MAX_IDLE_SEC, FileQueries
from pf_core.staleness import (
    InputDrift,
    StaleArtifactDetail,
    StaleCommandRecord,
    StalenessEngine,
    StalenessReport,
    normalize_command_key,
)
from pf_core.store import Store
from pf_core.validation import DraftEntry, StatusReport, ValidationRunner
from pf_core.view import View


def _make_store(tmp_path: Path, files: dict[str, bytes | str]) -> tuple[Store, Path]:
    seed = tmp_path / "seed"
    seed.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        dst = seed / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            dst.write_bytes(content)
        else:
            dst.write_text(content, encoding="utf-8")
    db_path = tmp_path / "pf-state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="test:r5-pf-core-ux")
    return store, db_path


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


# ---------------------------------------------------------------------------
# 1. `pf_conflict_events` schema, backfill, and recording
# ---------------------------------------------------------------------------


def test_pf_conflict_events_schema_recording_and_idempotent_backfill(tmp_path: Path) -> None:
    assert "pf_conflict_events" not in STORE_REQUIRED_TABLES

    store, db_path = _make_store(
        tmp_path,
        {
            "solve.py": "def step(x):\n    return x + 1\n",
            "results/walk.npz": b"PK\x03\x04\x00" + b"BASE" * 64,
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        store.dispatch("w3", worker_id="w3")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        v3 = View(store, "w3")

        # w1 updates both solve.py (Tier 1) and results/walk.npz (Tier 2) and publishes pub #2.
        _write_via_view(v1, "solve.py", "def step(x):\n    return x + 100\n")
        _write_via_view(v1, "results/walk.npz", b"PK\x03\x04\x00" + b"W1_NEW" * 64)
        assert publish(store, "w1", "w1 updates solve and walk").state == "published"

        # w2 conflicts on both via `sync()` -> inserts 1 row into `pf_conflict_events` with op='sync'.
        _write_via_view(v2, "solve.py", "def step(x):\n    return x + 200\n")
        _write_via_view(v2, "results/walk.npz", b"PK\x03\x04\x00" + b"W2_NEW" * 64)
        sync_res = sync(store, "w2")
        assert sync_res.state == "conflict"
        assert len(sync_res.conflicts) == 2

        # w3 conflicts on solve.py via `publish()` -> inserts 1 row into `pf_conflict_events` with op='publish'.
        _write_via_view(v3, "solve.py", "def step(x):\n    return x + 300\n")
        pub_res = publish(store, "w3", "w3 competing edit", ["solve.py"])
        assert pub_res.state == "conflict"

        rows = store.db.execute(
            "SELECT session_id, op, from_basis, head_pub, conflict_count, paths_json, kinds_json "
            "FROM pf_conflict_events ORDER BY id ASC"
        ).fetchall()
        assert len(rows) == 2
        assert rows[0]["session_id"] == "w2"
        assert rows[0]["op"] == "sync"
        assert rows[0]["from_basis"] == 1
        assert rows[0]["head_pub"] == 2
        assert rows[0]["conflict_count"] == 2
        assert json.loads(rows[0]["paths_json"]) == ["results/walk.npz", "solve.py"]
        assert json.loads(rows[0]["kinds_json"]) == ["artifact", "text"]

        assert rows[1]["session_id"] == "w3"
        assert rows[1]["op"] == "publish"
        assert rows[1]["from_basis"] == 1
        assert rows[1]["head_pub"] == 2
        assert rows[1]["conflict_count"] == 1
        assert json.loads(rows[1]["paths_json"]) == ["solve.py"]
        assert json.loads(rows[1]["kinds_json"]) == ["text"]

        # Simulate legacy DB: drop pf_conflict_events while keeping pf_sync_events (including a 'conflict' row).
        with store.transaction():
            store.db.execute("DROP TABLE pf_conflict_events")
    finally:
        store.close()

    # Reopening via Store(db_path) runs `ensure_collab_tables()` and backfills historical `sync` conflict rows.
    with Store(db_path) as reopened:
        backfilled = reopened.db.execute(
            "SELECT session_id, op, from_basis, head_pub, conflict_count, paths_json, kinds_json "
            "FROM pf_conflict_events ORDER BY id ASC"
        ).fetchall()
        assert len(backfilled) == 1
        assert backfilled[0]["session_id"] == "w2"
        assert backfilled[0]["op"] == "sync"
        assert backfilled[0]["from_basis"] == 1
        assert backfilled[0]["head_pub"] == 2
        assert backfilled[0]["conflict_count"] == 2
        assert json.loads(backfilled[0]["paths_json"]) == []
        assert json.loads(backfilled[0]["kinds_json"]) == []

        # Re-calling `ensure_collab_tables()` is strictly idempotent (no duplicates).
        reopened.ensure_collab_tables()
        count_after = int(reopened.db.execute("SELECT COUNT(*) FROM pf_conflict_events").fetchone()[0])
        assert count_after == 1


# ---------------------------------------------------------------------------
# 2. `dead-end` fixes: no blind fallback + same-path-only + per-path symbols
# ---------------------------------------------------------------------------


def test_dead_end_no_blind_fallback_and_per_path_symbol_scoping(tmp_path: Path) -> None:
    store, _ = _make_store(
        tmp_path,
        {
            "a.py": "def alpha_fn(x):\n    return x + 1\n",
            "b.py": "def beta_fn(y):\n    return y + 2\n",
            "other.py": "def other_fn():\n    return 0\n",
            "unrelated_same_sym.py": "def alpha_fn(x):\n    return x * 10\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        rec1 = ActivityRecorder(store, "w1", boundary=v1)

        # Record a failed activity touching ONLY `other.py` (exit=2).
        s_fail = rec1.begin_activity("python other.py", ".")
        rec1.finish_activity(
            s_fail,
            observation=CommandObservation(read_paths=("other.py",), exit_code=2),
        )

        # Discard multi-file edits on `a.py` + `b.py` with NO failed activity overlapping them.
        _write_via_view(v1, "a.py", "def alpha_fn(x):\n    return x + 99\n")
        _write_via_view(v1, "b.py", "def beta_fn(y):\n    return y + 88\n")
        res = discard(store, "w1", ["a.py", "b.py"], note="Combined approach diverged")
        assert res.discarded is True and res.record is not None
        assert res.record.last_failed_act_id is None
        assert res.record.last_exit_code is None

        q2 = FileQueries(store, "w2")

        # Cross-file bare symbol overlap on `unrelated_same_sym.py` MUST NOT trigger dead-end!
        assert q2.on_file_touch("unrelated_same_sym.py", op="read").is_empty

        # Same-path touch on `a.py` formats `a.py (+1 files)`, includes ONLY `alpha_fn` (never `beta_fn`),
        # and omits `exit=` cleanly.
        ctx_a = q2.on_file_touch("a.py", op="read")
        de_a = [n for n in ctx_a.notices if n.kind == PassiveNoticeKind.DEAD_END]
        assert len(de_a) == 1
        assert "! dead-end d1 [w1] a.py (+1 files) (alpha_fn):" in de_a[0].line
        assert "beta_fn" not in de_a[0].line
        assert "exit=" not in de_a[0].line
        assert de_a[0].metadata["touched_symbols"] == ["alpha_fn"]
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 3. `pf_context`: capture-after-cap, 6-level priority, Channel 1 SQL fix & rescue
# ---------------------------------------------------------------------------


def test_pf_context_capture_after_cap_and_six_level_priority(tmp_path: Path) -> None:
    store, _ = _make_store(
        tmp_path,
        {
            "p1_conflict.py": "X = 1\n",
            "p2_inflight.py": "Y = 1\n",
            "p3_peer.py": "def fn():\n    return 1\n",
            "p4_note.py": "Z = 1\n",
            "p5_dead.py": "def dead_fn():\n    return 1\n",
            "src_up.py": "UP = 1\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        q1 = FileQueries(store, "w1")
        q2 = FileQueries(store, "w2")

        # Build Tier 2 artifact `results/art.npz` in w2 reading `src_up.py@v1`.
        rec2 = ActivityRecorder(store, "w2", boundary=v2)
        s_art = rec2.begin_activity("python build.py", ".")
        _write_via_view(v2, "results/art.npz", b"PK\x03\x04\x00" + b"ART_V1" * 32)
        rec2.finish_activity(
            s_art,
            observation=CommandObservation(
                read_paths=("src_up.py",),
                write_paths=("results/art.npz",),
                exit_code=0,
            ),
        )

        # Priority 1 setup: conflict on p1_conflict.py (`sync` advances w2 basis to #2).
        _write_via_view(v1, "p1_conflict.py", "X = 111\n")
        assert publish(store, "w1", "w1 sets X=111", ["p1_conflict.py"]).state == "published"
        _write_via_view(v2, "p1_conflict.py", "X = 222\n")
        assert sync(store, "w2").state == "conflict"

        # Priority 2 setup: same-path in-flight on p2_inflight.py.
        _write_via_view(v1, "p2_inflight.py", "Y = 999\n")

        # Priority 3 + Priority 6 setup: w1 publishes p3_peer.py (with explicit file_note) and src_up.py (pub #3 > w2 basis #2).
        _write_via_view(v1, "p3_peer.py", "def fn():\n    return 42\n")
        q1.note("p3_peer.py", "Inline note on p3")
        _write_via_view(v1, "src_up.py", "UP = 2\n")
        assert publish(store, "w1", "w1 updates p3 and src_up", ["p3_peer.py", "src_up.py"]).state == "published"

        # Priority 4 setup: explicit file_note on baseline p4_note.py.
        q1.note("p4_note.py", "Baseline note on p4")

        # Priority 5 setup: noted dead-end on p5_dead.py.
        _write_via_view(v1, "p5_dead.py", "def dead_fn():\n    return -1\n")
        assert discard(store, "w1", ["p5_dead.py"], note="Dead end lesson on p5").discarded is True

        # Pass paths in REVERSE priority order with `max_lines=3` -> ONLY P1 and P2 fit + footer!
        # P3 (and its inline FILE_NOTE!), P4, P5, P6 MUST NOT be claimed in `pf_notice_deliveries`!
        batch_paths = [
            "results/art.npz",
            "p5_dead.py",
            "p4_note.py",
            "p3_peer.py",
            "p2_inflight.py",
            "p1_conflict.py",
        ]
        res1 = q2.passive_context_for_paths(batch_paths, max_lines=3, max_chars=2000)
        assert len(res1.notices) == 2
        assert "! conflict: p1_conflict.py" in res1.notices[0].line
        assert "! in-flight:" in res1.notices[1].line
        assert "(+4 more PF notice(s); run `pf status`)" in res1.text

        claimed_1 = {
            (r["kind"], r["target_key"])
            for r in store.db.execute("SELECT kind, target_key FROM pf_notice_deliveries WHERE session='w2'").fetchall()
        }
        assert len(claimed_1) == 2
        assert not any(k == str(PassiveNoticeKind.FILE_NOTE) for k, _ in claimed_1)
        assert not any("p3_peer.py" in tk for _, tk in claimed_1)

        # Second call with `max_lines=3`: now P3 (with inline file_note) and P4 survive; P5 and P6 wait!
        res2 = q2.passive_context_for_paths(batch_paths, max_lines=3, max_chars=2000)
        assert len(res2.notices) == 2
        assert "! peer update: p3_peer.py@v2" in res2.notices[0].line
        assert "Inline note on p3" in res2.notices[0].line
        assert 'note: p4_note.py@v1 [w1] "Baseline note on p4"' in res2.notices[1].line

        # Third call: now P5 (dead-end) and P6 (Tier 2 artifact upstream) survive in strict priority order!
        res3 = q2.passive_context_for_paths(batch_paths, max_lines=8, max_chars=2000)
        assert len(res3.notices) == 2
        assert "! dead-end d1" in res3.notices[0].line
        assert "! peer update: src_up.py@v2 [w1, pub #3] upstream of results/art.npz" in res3.notices[1].line
        assert res3.notices[1].metadata["matched_by"] == "artifact_upstream"

        # Fourth call: everything delivered -> empty!
        assert q2.passive_context_for_paths(batch_paths).is_empty
    finally:
        store.close()


def test_channel1_sql_fix_synced_file_note_and_tier2_format(tmp_path: Path) -> None:
    store, _ = _make_store(
        tmp_path,
        {
            "self_latest.py": "A = 1\n",
            "synced_note.py": "B = 1\n",
            "results/model.bin": b"\x00\x01\x02\x03" * 512,
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        q1 = FileQueries(store, "w1")
        q2 = FileQueries(store, "w2")

        # 1. w1 publishes self_latest.py@v2 & synced_note.py@v2 (with file_note).
        _write_via_view(v1, "self_latest.py", "A = 2\n")
        _write_via_view(v1, "synced_note.py", "B = 2\n")
        q1.note("synced_note.py", "Keep B positive")
        assert publish(store, "w1", "w1 edits", ["self_latest.py", "synced_note.py"]).state == "published"

        # w2 syncs (basis == 2 == head) BEFORE touching either file.
        assert sync(store, "w2").state == "synced"

        # w2 now publishes self_latest.py@v3 (pub #3): touching self_latest.py MUST NOT fire w1's old pub #2!
        _write_via_view(v2, "self_latest.py", "A = 3\n")
        assert publish(store, "w2", "w2 sets A=3", ["self_latest.py"]).state == "published"
        assert q2.on_file_touch("self_latest.py", op="read").is_empty

        # w2 touches synced_note.py (basis=3 >= peer_pub_id=2): NO `! peer update:`, YES explicit `file_note`!
        ctx_sn = q2.on_file_touch("synced_note.py", op="read")
        assert [n.kind for n in ctx_sn.notices] == [PassiveNoticeKind.FILE_NOTE]
        assert 'note: synced_note.py@v2 [w1] "Keep B positive"' in ctx_sn.notices[0].line
        assert q2.on_file_touch("synced_note.py", op="read").is_empty

        # 2. w1 publishes Tier 2 artifact update `results/model.bin@v2` -> w2 gets artifact format, NO `pf diff`!
        _write_via_view(v1, "results/model.bin", b"\x00\x09\x08\x07" * 512)
        assert publish(store, "w1", "rebuilt binary model", ["results/model.bin"]).state == "published"
        ctx_bin = q2.on_file_touch("results/model.bin", op="read")
        assert len(ctx_bin.notices) == 1
        line = ctx_bin.notices[0].line
        assert "! peer update: results/model.bin@v2 [w1, pub #4]" in line
        assert "[artifact 2.0KiB, by w1]" in line
        assert "(pf show results/model.bin@v2)" in line
        assert "pf diff" not in line
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 4. Channel 3 (`in_flight`): 30m window + zero-hardcoding tiering + artifact upstream peer_overlapping_updates
# ---------------------------------------------------------------------------


def test_in_flight_30m_window_and_zero_hardcoding_tiering(tmp_path: Path) -> None:
    assert DEFAULT_IN_FLIGHT_MAX_IDLE_SEC == 1800

    store, _ = _make_store(
        tmp_path,
        {
            "existing.py": "E = 1\n",
            "trunk_dir/base.py": "T = 1\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        q2 = FileQueries(store, "w2")

        # Tier A (b): editing existing trunk file.
        _write_via_view(v1, "existing.py", "E = 2\n")
        # Tier A (c): creating in existing trunk directory `trunk_dir/`.
        _write_via_view(v1, "trunk_dir/new_mod.py", "N = 1\n")
        # Tier A (a): creating in new private dir that w2 ALSO drafted (`custom_priv/shared.py`).
        _write_via_view(v1, "custom_priv/shared.py", "S = 1\n")
        _write_via_view(v2, "custom_priv/shared.py", "S = 2\n")
        # Tier B: creating in arbitrary unpublished dir (`custom_priv/only_w1.py`, `exp_dir/a.py`).
        _write_via_view(v1, "custom_priv/only_w1.py", "O = 1\n")
        _write_via_view(v1, "exp_dir/a.py", "A = 1\n")
        # Stale (> 30m idle) peer draft that must be filtered out!
        _write_via_view(v1, "trunk_dir/old_abandoned.py", "OLD = 1\n")
        old_ts = time.time_ns() - int(2400 * 1_000_000_000)
        with store.transaction():
            store.db.execute(
                "UPDATE versions SET mtime_ns = ? WHERE path = 'trunk_dir/old_abandoned.py'",
                (old_ts,),
            )

        peers = q2.in_flight_peers()
        by_path = {p.path: p for p in peers}
        assert "trunk_dir/old_abandoned.py" not in by_path
        assert by_path["existing.py"].tier == "A"
        assert by_path["trunk_dir/new_mod.py"].tier == "A"
        assert by_path["custom_priv/shared.py"].tier == "A"
        assert by_path["custom_priv/only_w1.py"].tier == "B"
        assert by_path["exp_dir/a.py"].tier == "B"

        # Tier A always precedes Tier B.
        tiers = [p.tier for p in peers]
        assert tiers == ["A", "A", "A", "B", "B"]

        # Passive touch on expired >30m draft produces NO in_flight notice!
        assert q2.on_file_touch("trunk_dir/old_abandoned.py", op="read").is_empty
    finally:
        store.close()


def test_peer_overlapping_updates_includes_live_artifact_upstream_reads(tmp_path: Path) -> None:
    store, _ = _make_store(
        tmp_path,
        {
            "submission/physics.py": "G = 9.81\n",
            "unrelated.py": "U = 1\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")

        # w1 produces Tier 2 artifact reading submission/physics.py and publishes it (pub #2).
        rec1 = ActivityRecorder(store, "w1", boundary=v1)
        s1 = rec1.begin_activity("python gen.py", ".")
        _write_via_view(v1, "results/walk.npz", b"PK\x03\x04\x00" + b"WALK" * 32)
        rec1.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("submission/physics.py",),
                write_paths=("results/walk.npz",),
                exit_code=0,
            ),
        )
        assert publish(store, "w1", "publish walk artifact", ["results/walk.npz"]).state == "published"

        # w2 syncs to get results/walk.npz@v1 (never directly touches submission/physics.py).
        assert sync(store, "w2").state == "synced"

        # Now w1 publishes updates to submission/physics.py AND unrelated.py (pub #3).
        _write_via_view(v1, "submission/physics.py", "G = 9.80665\n")
        _write_via_view(v1, "unrelated.py", "U = 2\n")
        assert publish(store, "w1", "refine gravity", ["submission/physics.py", "unrelated.py"]).state == "published"

        q2 = FileQueries(store, "w2")
        overlaps, other_cnt = q2.peer_overlapping_updates()
        assert [p.path for p in overlaps] == ["submission/physics.py"]
        assert overlaps[0].matched_by == "artifact_upstream"
        assert other_cnt == 1

        ws_w2 = tmp_path / "ws-w2"
        ws_w2.mkdir()
        disp_w2 = PFCliDispatcher(ValidationRunner(store, "w2", ws_w2, boundary=v2))
        st_txt = disp_w2.dispatch(["status"]).stdout
        assert "submission/physics.py@v2" in st_txt
        assert "+1 other unsynced peer file(s); run pf log" in st_txt
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 5. `STALE COMMANDS`: timeout/mkdir normalization & Pass 3 filtering
# ---------------------------------------------------------------------------


def test_normalize_command_key_strips_timeout_and_mkdir_p_prefixes() -> None:
    expected = ("cd /app && python submission/jump_gen.py configs/visible.json results", ".")
    variants = [
        "cd /app && timeout 600 python submission/jump_gen.py configs/visible.json results",
        "cd /app && timeout -s KILL 1200 python submission/jump_gen.py configs/visible.json results 2>&1 | tail -10",
        "cd /app && timeout --signal=TERM 300 python submission/jump_gen.py configs/visible.json results",
        "cd /app && time timeout -k 10s --foreground 600 python submission/jump_gen.py configs/visible.json results",
        "cd /app && mkdir -p results && timeout 600 python submission/jump_gen.py configs/visible.json results",
        "mkdir -p results/tmp && cd /app && timeout -- 90s python submission/jump_gen.py configs/visible.json results",
    ]
    for raw in variants:
        assert normalize_command_key(raw, ".") == expected, f"failed on {raw!r}"

    # Standalone `timeout`, non-`-p` `mkdir`, and quoted strings are preserved safely.
    assert normalize_command_key("timeout 600", ".") == ("timeout 600", ".")
    assert normalize_command_key("mkdir results && python gen.py", ".") == ("mkdir results && python gen.py", ".")
    assert normalize_command_key("python gen.py --msg 'timeout 600 foo'", ".") == (
        "python gen.py --msg 'timeout 600 foo'",
        ".",
    )


def test_staleness_pass3_skips_nonzero_exit_and_deleted_invoked_scripts(tmp_path: Path) -> None:
    store, _ = _make_store(
        tmp_path,
        {
            "submission/core.py": "K = 1\n",
            "submission/verify.py": "V = 1\n",
            "work/tmp_probe.py": "P = 1\n",
            "work/tmp_builder.py": "B = 1\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=v1)
        eng = StalenessEngine(store, "w1")

        # a1: failed command (`exit_code=1`) reading core.py -> MUST be skipped in STALE COMMANDS!
        s1 = rec.begin_activity("python submission/verify.py --fail", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("submission/verify.py", "submission/core.py"), exit_code=1),
        )

        # a2: succeeded command invoking `work/tmp_probe.py` with NO surviving outputs -> deleted later -> SKIPPED!
        s2 = rec.begin_activity("timeout 300 python work/tmp_probe.py", ".")
        rec.finish_activity(
            s2,
            observation=CommandObservation(read_paths=("work/tmp_probe.py", "submission/core.py"), exit_code=0),
        )

        # a3: succeeded command invoking `work/tmp_builder.py` that produced surviving `results/out.npz` -> KEPT!
        s3 = rec.begin_activity("python work/tmp_builder.py", ".")
        _write_via_view(v1, "results/out.npz", b"PK\x03\x04\x00" + b"OUT" * 32)
        rec.finish_activity(
            s3,
            observation=CommandObservation(
                read_paths=("work/tmp_builder.py", "submission/core.py"),
                write_paths=("results/out.npz",),
                exit_code=0,
            ),
        )

        # a4: clean succeeded command with live script `submission/verify.py` -> KEPT!
        s4 = rec.begin_activity("python submission/verify.py", ".")
        rec.finish_activity(
            s4,
            observation=CommandObservation(read_paths=("submission/verify.py", "submission/core.py"), exit_code=0),
        )

        # Delete both temporary scripts and mutate core.py.
        v1.unlink("work/tmp_probe.py", pid=os.getpid())
        v1.unlink("work/tmp_builder.py", pid=os.getpid())
        _write_via_view(v1, "submission/core.py", "K = 2\n")

        rep = eng.analyze()
        assert [c.act_id for c in rep.stale_commands] == ["a3", "a4"]
        assert all(c.reads_trunk_path is True for c in rep.stale_commands)

        imp = eng.impact(["submission/core.py"])
        assert [c.act_id for c in imp.stale_commands] == ["a3", "a4"]
        assert imp.fresh_commands == ()
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 6. `pf status` layout & `pf sync`/`publish` trailing `STALE ARTIFACTS`
# ---------------------------------------------------------------------------


def test_pf_status_reordered_layout_caps_and_prioritization() -> None:
    assert DEFAULT_STATUS_STALE_ARTIFACTS_LIMIT == 5
    assert DEFAULT_STATUS_PEER_UPDATES_LIMIT == 5
    assert DEFAULT_STATUS_IN_FLIGHT_LIMIT == 5
    assert DEFAULT_STATUS_DRAFTS_LIMIT == 8
    assert DEFAULT_STATUS_STALE_COMMANDS_LIMIT == 3
    assert DEFAULT_STATUS_DEAD_ENDS_LIMIT == 3
    assert DEFAULT_STATUS_HELP_LIMIT == 2

    drift = InputDrift("submission/core.py", 1, 1, 2, 2)
    stale_artifacts = tuple(
        StaleArtifactDetail(
            artifact_path=f"results/a{i:02d}.npz",
            artifact_version_id=i,
            artifact_version=1,
            artifact_tier=Tier.ARTIFACT,
            producer_act_id=f"a{i}",
            producer_cmd=f"python build_{i}.py",
            producer_exit_code=0,
            direct_drifts=(drift,),
            root_drifts=(drift,),
        )
        for i in range(1, 8)
    )
    stale_commands = (
        StaleCommandRecord(
            act_id="a1",
            session_id="w1",
            cmd="python trunk_check_1.py",
            cwd=".",
            exit_code=0,
            duration_ms=10,
            direct_drifts=(drift,),
            root_drifts=(drift,),
            reads_trunk_path=True,
        ),
        StaleCommandRecord(
            act_id="a2",
            session_id="w1",
            cmd="python trunk_check_2.py",
            cwd=".",
            exit_code=0,
            duration_ms=10,
            direct_drifts=(drift,),
            root_drifts=(drift,),
            reads_trunk_path=True,
        ),
        StaleCommandRecord(
            act_id="a3",
            session_id="w1",
            cmd="python priv_probe_3.py",
            cwd=".",
            exit_code=0,
            duration_ms=10,
            direct_drifts=(drift,),
            root_drifts=(drift,),
            reads_trunk_path=False,
        ),
        StaleCommandRecord(
            act_id="a4",
            session_id="w1",
            cmd="python priv_probe_4.py",
            cwd=".",
            exit_code=0,
            duration_ms=10,
            direct_drifts=(drift,),
            root_drifts=(drift,),
            reads_trunk_path=False,
        ),
        StaleCommandRecord(
            act_id="a5",
            session_id="w1",
            cmd="python priv_probe_5.py",
            cwd=".",
            exit_code=0,
            duration_ms=10,
            direct_drifts=(drift,),
            root_drifts=(drift,),
            reads_trunk_path=False,
        ),
    )
    # 10 drafts: 7 in private dirs + 1 existing trunk file + 1 Tier 2 artifact + 1 new file in trunk dir.
    drafts = (
        *(DraftEntry(f"work/priv_{i:02d}.py", 1, Tier.SOURCE, stat.S_IFREG | 0o644, 10, None) for i in range(1, 8)),
        DraftEntry("submission/core.py", 2, Tier.SOURCE, stat.S_IFREG | 0o644, 50, 1),
        DraftEntry("results/walk.npz", 1, Tier.ARTIFACT, stat.S_IFREG | 0o644, 1024, None),
        DraftEntry("submission/new_helper.py", 1, Tier.SOURCE, stat.S_IFREG | 0o644, 30, None),
    )
    draft_evo = {
        "submission/core.py": {"changed_lines": "+2/-1", "symbols": ["~step"], "in_trunk_dir": True},
        "results/walk.npz": {"changed_lines": "tier2 (1024B)", "symbols": [], "in_trunk_dir": True},
        "submission/new_helper.py": {"changed_lines": "+5/-0", "symbols": ["+help"], "in_trunk_dir": True},
        **{f"work/priv_{i:02d}.py": {"changed_lines": "+1/-0", "symbols": [], "in_trunk_dir": False} for i in range(1, 8)},
    }
    report = StatusReport(
        session_id="w2",
        basis=1,
        trunk_head=2,
        drafts=drafts,
        staleness=StalenessReport(
            session_id="w2",
            stale_artifacts=stale_artifacts,
            stale_commands=stale_commands,
        ),
        conflicts=(
            {
                "path": "submission/core.py",
                "kind": "text",
                "draft": "submission/core.py@v2",
                "public": "submission/core.py@v3",
                "peer": {"author_label": "w1"},
            },
        ),
        peer_updates=(
            {
                "path": "submission/util.py",
                "peer_handle": "submission/util.py@v2",
                "author_label": "w1",
                "publication": 2,
                "changed_lines": "+3/-1",
                "symbols": ["~util"],
                "reason": "fix util",
            },
        ),
        other_peer_updates_count=2,
        in_flight_peers=(
            {"author_label": "w1", "action": "editing", "path": "submission/a.py", "symbols": [], "tier": "A"},
            {"author_label": "w3", "action": "creating", "path": "work/scratch.py", "symbols": [], "tier": "B"},
        ),
        recent_dead_ends=tuple(
            {
                "dead_end_id": f"d{i}",
                "author_label": "w1",
                "target_paths": ["submission/core.py"],
                "last_exit_code": None,
                "note": f"Attempt {i}",
                "auto_silenced": False,
            }
            for i in range(1, 6)
        ),
        draft_evolution=draft_evo,
    )

    txt = format_status_text(report, show_all=False)
    # Strict section order:
    order = [
        "CONFLICTS:",
        "STALE ARTIFACTS (7):",
        "PEER UPDATES (2):",
        "IN-FLIGHT (2):",
        "DRAFTS (10):",
        "STALE COMMANDS (5):",
        "RECENT DEAD-ENDS (5):",
        "help:",
    ]
    positions = [txt.index(marker) for marker in order]
    assert positions == sorted(positions), f"section order wrong:\n{txt}"

    # Caps and prioritization checks:
    assert "... (+2 more; run `pf status --all`)" in txt  # STALE ARTIFACTS (7 - 5) and DRAFTS (10 - 8)
    assert "+2 other unsynced peer file(s); run pf log" in txt
    assert "+1 unpublished peer draft(s) outside trunk dirs (pf status --all)" in txt
    # Top drafts MUST include existing trunk file, Tier 2 artifact, and new file in trunk dir!
    drafts_block = txt.split("DRAFTS (10):", 1)[1].split("STALE COMMANDS", 1)[0]
    assert "submission/core.py@v2" in drafts_block
    assert "results/walk.npz@v1" in drafts_block
    assert "submission/new_helper.py@v1" in drafts_block
    # STALE COMMANDS (max 3) MUST prioritize trunk-reading a2 & a1 ahead of newer private-only a3/a4!
    cmds_block = txt.split("STALE COMMANDS (5):", 1)[1].split("RECENT DEAD-ENDS", 1)[0]
    assert "a2: python trunk_check_2.py" in cmds_block
    assert "a1: python trunk_check_1.py" in cmds_block
    assert "a5: python priv_probe_5.py" in cmds_block
    assert "a3: python priv_probe_3.py" not in cmds_block
    # RECENT DEAD-ENDS capped at 3:
    de_block = txt.split("RECENT DEAD-ENDS (5):", 1)[1].split("help:", 1)[0]
    assert "d3 " in de_block
    assert "d4 " not in de_block
    # `help:` capped at max 2 lines:
    help_lines = [ln for ln in txt.split("help:\n", 1)[1].splitlines() if ln.strip()]
    assert len(help_lines) <= 2


def test_pf_sync_and_publish_append_nonblocking_stale_artifacts(tmp_path: Path) -> None:
    store, _ = _make_store(
        tmp_path,
        {
            "submission/core.py": "K = 1\n",
            "submission/extra.py": "E = 1\n",
            "results/.keep": "",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")

        # w2 builds 4 Tier 2 artifacts reading submission/core.py@v1.
        rec2 = ActivityRecorder(store, "w2", boundary=v2)
        for idx in range(1, 5):
            s = rec2.begin_activity(f"python gen_{idx}.py", ".")
            _write_via_view(v2, f"results/art_{idx}.npz", b"PK\x03\x04\x00" + bytes([idx]) * 64)
            rec2.finish_activity(
                s,
                observation=CommandObservation(
                    read_paths=("submission/core.py",),
                    write_paths=(f"results/art_{idx}.npz",),
                    exit_code=0,
                ),
            )

        ws_w2 = tmp_path / "ws-w2"
        ws_w2.mkdir()
        disp_w2 = PFCliDispatcher(ValidationRunner(store, "w2", ws_w2, boundary=v2))

        # No-op `pf sync` when already at head does NOT append STALE ARTIFACTS.
        r_noop = disp_w2.dispatch(["sync"])
        assert r_noop.exit_code == 0
        assert "STALE ARTIFACTS" not in r_noop.stdout

        # w1 updates submission/core.py and publishes pub #2.
        _write_via_view(v1, "submission/core.py", "K = 2\n")
        assert publish(store, "w1", "bump K to 2", ["submission/core.py"]).state == "published"

        # w2 runs `pf sync`: succeeds (exit 0), pulls core.py, and appends compact STALE ARTIFACTS (4) capped at 3!
        r_sync = disp_w2.dispatch(["sync"])
        assert r_sync.exit_code == 0
        assert "synced: basis #1 -> head #2" in r_sync.stdout
        assert "STALE ARTIFACTS (4):" in r_sync.stdout
        assert "results/art_1.npz@v1" in r_sync.stdout
        assert "results/art_3.npz@v1" in r_sync.stdout
        assert "results/art_4.npz@v1" not in r_sync.stdout
        assert "... (+1 more; run `pf status`)" in r_sync.stdout
        assert r_sync.stdout.index("PULLED:") < r_sync.stdout.index("STALE ARTIFACTS (4):")

        # w2 edits submission/extra.py and runs `pf publish --json`: non-blocking (exit 0) + includes stale_artifacts!
        _write_via_view(v2, "submission/extra.py", "E = 2\n")
        r_pub_json = disp_w2.dispatch(["publish", "submission/extra.py", "-m", "update extra", "--json"])
        assert r_pub_json.exit_code == 0
        pub_data = json.loads(r_pub_json.stdout)
        assert pub_data["state"] == "published"
        assert len(pub_data["stale_artifacts"]) == 4

        # Also check text output of `pf publish` appends STALE ARTIFACTS at the end.
        _write_via_view(v2, "submission/extra.py", "E = 3\n")
        r_pub_txt = disp_w2.dispatch(["publish", "submission/extra.py", "-m", "update extra again"])
        assert r_pub_txt.exit_code == 0
        assert "published: #" in r_pub_txt.stdout
        assert "STALE ARTIFACTS (4):" in r_pub_txt.stdout
        assert r_pub_txt.stdout.index("CHANGES:") < r_pub_txt.stdout.index("STALE ARTIFACTS (4):")

        # Check `pf sync --json` includes `"stale_artifacts"` when pulling.
        _write_via_view(v1, "submission/core.py", "K = 3\n")
        assert publish(store, "w1", "bump K to 3", ["submission/core.py"]).state == "published"
        r_sync_json = disp_w2.dispatch(["sync", "--json"])
        assert r_sync_json.exit_code == 0
        sync_data = json.loads(r_sync_json.stdout)
        assert sync_data["state"] == "synced"
        assert len(sync_data["stale_artifacts"]) == 4
    finally:
        store.close()
