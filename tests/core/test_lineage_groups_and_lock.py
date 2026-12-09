"""Tests for normalized `pf_artifact_input_groups`, O(1) write-anchor summaries,
minimized SQLite `BEGIN IMMEDIATE` write-lock hold times, scoped staleness loading,
legacy `pf_artifact_inputs` compatibility, and 3-worker SQLite concurrency.
"""

from __future__ import annotations

import os
import sqlite3
import stat
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from pf_core.activity import (
    ActivityRecorder,
    _CmdWriteAnchor,
    _Top2ByPath,
    _WriteAnchorSummary,
)
from pf_core.contracts import STORE_REQUIRED_TABLES, AccessMode, TraceEventFrame, TraceEventKind
from pf_core.observer import CommandObservation
from pf_core.publication import publish, sync
from pf_core.reconcile import Reconciliation
from pf_core.staleness import StalenessEngine
from pf_core.store import Store
from pf_core.view import View


def _make_store(tmp_path: Path, files: dict[str, str | bytes]) -> tuple[Store, Path]:
    seed = tmp_path / "seed"
    seed.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        full = seed / rel
        full.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            full.write_bytes(content)
        else:
            full.write_text(content, encoding="utf-8")
    db_path = tmp_path / "pf-state" / "store.sqlite3"
    return Store.initialize(db_path, seed, origin="lineage-groups-test"), db_path


def _write_via_view(view: View, rel: str, data: bytes | str) -> None:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    pid = os.getpid()
    try:
        view.node(rel)
        exists = True
    except OSError:
        exists = False
    if not exists:
        parts = rel.split("/")[:-1]
        cur = ""
        for part in parts:
            cur = f"{cur}/{part}" if cur else part
            try:
                view.node(cur)
            except OSError:
                view.create(cur, stat.S_IFDIR | 0o755, pid)
        fh = view.create(rel, stat.S_IFREG | 0o644, pid)
    else:
        fh = view.open(rel, os.O_WRONLY | os.O_TRUNC, pid)
    view.write(fh, raw, 0, pid)
    view.flush(fh, pid)
    view.release(fh, pid)


def _bulk_seed_write_nodes(store: Store, session: str, act_id: str, paths: list[str], *, now_ns: int) -> None:
    """Fast-seed `paths` as live Tier-2 artifacts + FUSE write events for scale benchmarks."""
    sha = "a" * 64
    with store.transaction():
        store.db.execute("INSERT OR IGNORE INTO blobs(sha256, size) VALUES(?, 8)", (sha,))
        # Ensure parent directory `out` exists in `versions` and `nodes`.
        dir_vid = store.create_version("out", 1, 0o040755, now_ns, author=session)
        store.db.execute(
            "INSERT OR IGNORE INTO nodes(session, path, parent, version) VALUES(?, 'out', '/', ?)",
            (session, dir_vid),
        )
        ver_rows: list[tuple[str, int, int, int, str, int, int, str]] = [
            (p, 1, 2, 0o100644, sha, 8, now_ns, session) for p in paths
        ]
        store.db.executemany(
            """
            INSERT INTO versions(path, version, tier, mode, sha256, size, mtime_ns, author)
            VALUES(?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ver_rows,
        )
        vid_by_path = {
            str(r["path"]): int(r["id"])
            for r in store.db.execute(
                "SELECT id, path FROM versions WHERE author = ? AND tier = 2",
                (session,),
            ).fetchall()
        }
        store.db.executemany(
            "INSERT OR REPLACE INTO nodes(session, path, parent, version) VALUES(?, ?, 'out', ?)",
            [(session, p, vid_by_path[p]) for p in paths],
        )
        store.db.executemany(
            """
            INSERT INTO events(session, op, path, version, basis, pid, command_id, ts_ns)
            VALUES(?, 'write', ?, ?, 1, 100, ?, ?)
            """,
            [(session, p, vid_by_path[p], act_id, now_ns + i) for i, p in enumerate(paths)],
        )


def test_top2_write_anchor_summary_matches_bruteforce() -> None:
    """`_WriteAnchorSummary` O(1) queries match brute-force scans across all edge cases."""
    anchors = [
        _CmdWriteAnchor(path="a.bin", ts_ns=100, basis=2, event_id=10),
        _CmdWriteAnchor(path="a.bin", ts_ns=500, basis=5, event_id=50),
        _CmdWriteAnchor(path="b.bin", ts_ns=300, basis=None, event_id=30),
        _CmdWriteAnchor(path="c.bin", ts_ns=450, basis=4, event_id=45),
        _CmdWriteAnchor(path="d.bin", ts_ns=450, basis=5, event_id=48),
    ]
    summary = _WriteAnchorSummary.from_anchors(anchors)
    for rel in ("a.bin", "b.bin", "c.bin", "d.bin", "other.bin"):
        others = [a for a in anchors if a.path != rel]
        exp_basis = max((a.basis for a in others if a.basis is not None), default=None)
        exp_ts = max((a.ts_ns for a in others), default=None)
        exp_eid = max((a.event_id for a in others), default=None)
        assert summary.basis_top2.max_excluding(rel) == exp_basis
        assert summary.ts_top2.max_excluding(rel) == exp_ts
        assert summary.event_id_top2.max_excluding(rel) == exp_eid

    # Single-path edge case: excluding the only path yields None.
    single = _WriteAnchorSummary.from_anchors([_CmdWriteAnchor(path="only.bin", ts_ns=10, basis=1, event_id=1)])
    assert single.basis_top2.max_excluding("only.bin") is None
    assert single.ts_top2.max_excluding("only.bin") is None
    assert single.event_id_top2.max_excluding("only.bin") is None
    assert single.basis_top2.max_excluding("other.bin") == 1

    # Empty edge case.
    empty = _Top2ByPath.from_pairs(())
    assert empty.max_excluding("any") is None


def test_2100_artifacts_400_shared_inputs_normalized_groups_and_lock_budget(tmp_path: Path) -> None:
    """2,100 artifacts sharing 400 overlapping inputs produce ~400 group rows (NOT 840k),
    0 new `pf_artifact_inputs` rows, `finish_activity < 1.0s`, and write-lock hold time `< 0.1s`.
    """
    n_inputs = 400
    n_artifacts = 2100
    input_paths = [f"src/in_{i:04d}.txt" for i in range(n_inputs)]
    artifact_paths = [f"out/art_{i:04d}.bin" for i in range(n_artifacts)]

    files: dict[str, str | bytes] = {
        "pf.toml": '[derived]\ninclude = ["out/*.bin"]\n',
        **{p: f"v1-{i}\n" for i, p in enumerate(input_paths)},
    }
    store, _ = _make_store(tmp_path, files)
    try:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        recorder = ActivityRecorder(store, "w1", boundary=view)
        scope = recorder.begin_activity("python3 gen_many.py", ".")

        now_ns = time.time_ns()
        _bulk_seed_write_nodes(store, "w1", scope.act_id, artifact_paths, now_ns=now_ns)
        # Also simulate an overlapping mid-command transition on src/in_0000.txt so
        # `_resolve_read_node_and_ts` exercises the dynamic resolution path!
        _write_via_view(view, "src/in_0000.txt", "v2-mid-command\n")

        shared_inputs = tuple(input_paths)
        read_first_ns = tuple((p, now_ns - 5_000_000) for p in input_paths)
        write_done_ns = tuple((p, now_ns + i) for i, p in enumerate(artifact_paths))

        # Test with grouped observer attributes (post-observer-perf contract) AND shared tuple fallback.
        obs = CommandObservation(
            read_paths=shared_inputs,
            write_paths=tuple(artifact_paths),
            read_first_ns=read_first_ns,
            write_done_ns=write_done_ns,
            artifact_causal_inputs=tuple((ap, shared_inputs) for ap in artifact_paths),
            exit_code=0,
        )

        # Instrument `store.transaction` to measure exact BEGIN IMMEDIATE write-lock hold duration.
        write_lock_holds: list[float] = []
        orig_tx = store.transaction

        @contextmanager
        def _timed_tx(*, invalidate_meta: bool = True):
            t0 = time.perf_counter()
            with orig_tx(invalidate_meta=invalidate_meta):
                yield
            write_lock_holds.append(time.perf_counter() - t0)

        store.transaction = _timed_tx  # type: ignore[method-assign]
        t_start = time.perf_counter()
        rec = recorder.finish_activity(scope, observation=obs, exit_code=0)
        total_elapsed = time.perf_counter() - t_start
        store.transaction = orig_tx  # type: ignore[method-assign]

        assert len(rec.writes) == n_artifacts + 1
        assert len(rec.reads) == n_inputs
        assert total_elapsed < 1.0, f"finish_activity took {total_elapsed:.3f}s (expected < 1.0s)"
        assert write_lock_holds, "expected a write transaction in finish_activity"
        max_lock_hold = max(write_lock_holds)
        assert max_lock_hold < 0.1, f"BEGIN IMMEDIATE held for {max_lock_hold:.3f}s (expected < 0.1s)"

        # Verify normalized storage: ~400 rows in pf_artifact_input_groups, 0 rows in legacy pf_artifact_inputs.
        group_row_count = store.db.execute(
            "SELECT COUNT(*) FROM pf_artifact_input_groups WHERE act_id = ?",
            (rec.act_id,),
        ).fetchone()[0]
        legacy_row_count = store.db.execute(
            "SELECT COUNT(*) FROM pf_artifact_inputs WHERE act_id = ?",
            (rec.act_id,),
        ).fetchone()[0]
        distinct_groups = store.db.execute(
            "SELECT DISTINCT input_group FROM pf_activity_writes WHERE act_id = ? AND path LIKE 'out/%'",
            (rec.act_id,),
        ).fetchall()

        assert group_row_count == n_inputs
        assert legacy_row_count == 0
        assert [str(r["input_group"]) for r in distinct_groups] == ["g1"]

        # Verify StalenessEngine reads grouped inputs cleanly:
        # 1) src/in_0000.txt was edited AFTER the artifacts were built -> accurately flagged stale on in_0000.txt!
        engine = StalenessEngine(store, "w1")
        rep_mid = engine.analyze()
        assert len(rep_mid.stale_artifacts) == n_artifacts
        assert {d.input_path for d in rep_mid.stale_artifacts[0].direct_drifts} == {"src/in_0000.txt"}

        # 2) Edit src/in_0042.txt -> both drifts are reported cleanly!
        _write_via_view(view, "src/in_0042.txt", "v2-changed\n")
        rep = engine.analyze()
        assert len(rep.stale_artifacts) == n_artifacts
        assert {d.input_path for d in rep.stale_artifacts[0].direct_drifts} == {
            "src/in_0000.txt",
            "src/in_0042.txt",
        }
    finally:
        store.close()


def test_grouped_observer_fast_path_without_iterating_artifact_causal_inputs(tmp_path: Path) -> None:
    """When `observation` exposes `artifact_input_groups` + `artifact_to_input_group`,
    `ActivityRecorder.finish_activity` uses them directly without needing `artifact_causal_inputs`.
    """
    store, _ = _make_store(
        tmp_path,
        {
            "pf.toml": '[derived]\ninclude = ["out/*.bin"]\n',
            "src/a.c": "int a = 1;\n",
            "src/b.c": "int b = 1;\n",
            "src/unrelated.c": "int u = 1;\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        recorder = ActivityRecorder(store, "w1", boundary=view)
        scope = recorder.begin_activity("build grouped", ".")
        _write_via_view(view, "out/a1.bin", b"\x00A1")
        _write_via_view(view, "out/a2.bin", b"\x00A2")
        _write_via_view(view, "out/b1.bin", b"\x00B1")
        _write_via_view(view, "out/zero.bin", b"\x00Z0")

        # Simulated post-observer-perf CommandObservation exposing compact grouped fields.
        grouped_obs = SimpleNamespace(
            read_paths=("src/a.c", "src/b.c", "src/unrelated.c"),
            write_paths=("out/a1.bin", "out/a2.bin", "out/b1.bin", "out/zero.bin"),
            exec_paths=(),
            unlinked_paths=(),
            renamed_paths=(),
            read_first_ns=(),
            write_done_ns=(),
            effective_exit_code=0,
            duration_ms=5,
            truncated=False,
            warnings=(),
            exec_units=(),
            has_stdio_capture=False,
            artifact_causal_inputs=(),  # intentionally empty to prove grouped fields are consumed!
            artifact_input_groups=(("obs_g1", ("src/a.c",)), ("obs_g2", ("src/b.c",))),
            artifact_to_input_group=(
                ("out/a1.bin", "obs_g1"),
                ("out/a2.bin", "obs_g1"),
                ("out/b1.bin", "obs_g2"),
                ("out/zero.bin", ""),
            ),
        )
        rec = recorder.finish_activity(scope, observation=grouped_obs, exit_code=0)  # type: ignore[arg-type]

        write_rows = {
            str(r["path"]): (int(r["exact_causal"]), r["input_group"])
            for r in store.db.execute(
                "SELECT path, exact_causal, input_group FROM pf_activity_writes WHERE act_id = ?",
                (rec.act_id,),
            ).fetchall()
        }
        assert write_rows["out/a1.bin"] == (1, "g1")
        assert write_rows["out/a2.bin"] == (1, "g1")
        assert write_rows["out/b1.bin"] == (1, "g2")
        assert write_rows["out/zero.bin"] == (1, None)

        # Edit unrelated.c -> nothing stale (zero.bin does NOT fall back to pf_activity_reads!).
        _write_via_view(view, "src/unrelated.c", "int u = 2;\n")
        assert StalenessEngine(store, "w1").analyze().stale_artifacts == ()

        # Edit a.c -> ONLY a1.bin & a2.bin stale.
        _write_via_view(view, "src/a.c", "int a = 2;\n")
        assert {a.artifact_path for a in StalenessEngine(store, "w1").analyze().stale_artifacts} == {
            "out/a1.bin",
            "out/a2.bin",
        }
    finally:
        store.close()


def test_multi_group_precision_staleness_impact_and_reconcile(tmp_path: Path) -> None:
    """`a.o -> {a.c}` and `b.o -> {b.c}` in one activity get distinct groups (`g1`, `g2`) and
    staleness, impact, and reconcile freshness stay 100% exact.
    """
    store, _ = _make_store(
        tmp_path,
        {
            "pf.toml": '[derived]\ninclude = ["*.o"]\n',
            "src/a.c": "int a(void) { return 1; }\n",
            "src/b.c": "int b(void) { return 1; }\n",
            "a.o": b"\x7fELFBASEA",
            "b.o": b"\x7fELFBASEB",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")

        # w1 compiles both a.o (from a.c) and b.o (from b.c) in a single compound activity.
        rec1 = ActivityRecorder(store, "w1", boundary=v1)
        s1 = rec1.begin_activity("gcc -c src/a.c -o a.o && gcc -c src/b.c -o b.o", ".")
        _write_via_view(v1, "a.o", b"\x7fELFW1A")
        _write_via_view(v1, "b.o", b"\x7fELFW1B")
        a1 = rec1.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("src/a.c", "src/b.c"),
                write_paths=("a.o", "b.o"),
                artifact_causal_inputs=(
                    ("a.o", ("src/a.c",)),
                    ("b.o", ("src/b.c",)),
                ),
                exit_code=0,
            ),
        )

        groups = {
            str(r["path"]): str(r["input_group"])
            for r in store.db.execute(
                "SELECT path, input_group FROM pf_activity_writes WHERE act_id = ?",
                (a1.act_id,),
            ).fetchall()
        }
        assert groups == {"a.o": "g1", "b.o": "g2"}
        assert store.db.execute("SELECT COUNT(*) FROM pf_artifact_inputs").fetchone()[0] == 0

        # Mutate src/a.c in w1 -> ONLY a.o stale; impact(src/a.c) returns ONLY a.o.
        _write_via_view(v1, "src/a.c", "int a(void) { return 2; }\n")
        eng1 = StalenessEngine(store, "w1")
        assert [a.artifact_path for a in eng1.analyze().stale_artifacts] == ["a.o"]
        imp_a = eng1.impact(["src/a.c"])
        assert [a.artifact_path for a in imp_a.stale_artifacts] == ["a.o"]
        assert imp_a.fresh_artifacts == ()
        imp_b = eng1.impact(["src/b.c"])
        assert imp_b.stale_artifacts == ()
        assert [a.artifact_path for a in imp_b.fresh_artifacts] == ["b.o"]

        # Rebuild a.o from v2 of src/a.c and publish pub #2 from w1.
        s1b = rec1.begin_activity("gcc -c src/a.c -o a.o", ".")
        _write_via_view(v1, "a.o", b"\x7fELFW1A_V2")
        rec1.finish_activity(
            s1b,
            observation=CommandObservation(
                read_paths=("src/a.c",),
                write_paths=("a.o",),
                artifact_causal_inputs=(("a.o", ("src/a.c",)),),
                exit_code=0,
            ),
        )
        assert publish(store, "w1", "update a.c and rebuild a.o", boundary=v1).state == "published"

        # w2 (still on basis #1, src/a.c@v1) builds a.o and b.o -> sync conflicts on a.o & b.o.
        rec2 = ActivityRecorder(store, "w2", boundary=v2)
        s2 = rec2.begin_activity("gcc -c src/a.c -o a.o && gcc -c src/b.c -o b.o", ".")
        _write_via_view(v2, "a.o", b"\x7fELFW2A")
        _write_via_view(v2, "b.o", b"\x7fELFW2B")
        rec2.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("src/a.c", "src/b.c"),
                write_paths=("a.o", "b.o"),
                artifact_causal_inputs=(
                    ("a.o", ("src/a.c",)),
                    ("b.o", ("src/b.c",)),
                ),
                exit_code=0,
            ),
        )

        sync_res = sync(store, "w2", boundary=v2)
        assert sync_res.state == "conflict"
        by_path = {c["path"]: c for c in sync_res.conflicts}
        # a.o in w2 was built from src/a.c@v1 (stale vs trunk v2), while peer w1's a.o is fresh!
        assert by_path["a.o"]["freshness_comparison"]["ours"]["status"] == "stale"
        assert by_path["a.o"]["freshness_comparison"]["ours"]["source"] == "pf_artifact_inputs"
        assert by_path["a.o"]["freshness_comparison"]["peer"]["status"] == "fresh"
        assert by_path["a.o"]["freshness_comparison"]["peer"]["source"] == "pf_artifact_inputs"
        # b.o in w2 depends ONLY on src/b.c (still v1 on trunk) -> BOTH sides are fresh!
        assert by_path["b.o"]["freshness_comparison"]["ours"]["status"] == "fresh"
        assert by_path["b.o"]["freshness_comparison"]["peer"]["status"] == "fresh"
    finally:
        store.close()


def test_empty_exact_causal_set_no_fallback_in_staleness_and_reconcile(tmp_path: Path) -> None:
    """`exact_causal=1, input_group=NULL` MUST NOT fall back to `pf_activity_reads` in either
    `StalenessEngine` or `Reconciler.artifact_input_freshness`.
    """
    store, _ = _make_store(
        tmp_path,
        {
            "pf.toml": '[derived]\ninclude = ["out/*.bin"]\n',
            "src/unrelated.py": "X = 1\n",
            "out/zero.bin": b"\x00BASE",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=v1)
        scope = rec.begin_activity("python3 src/unrelated.py && dd if=/dev/zero of=out/zero.bin", ".")
        _write_via_view(v1, "out/zero.bin", b"\x00ZERO")
        act = rec.finish_activity(
            scope,
            observation=CommandObservation(
                read_paths=("src/unrelated.py",),
                write_paths=("out/zero.bin",),
                artifact_causal_inputs=(("out/zero.bin", ()),),
                exit_code=0,
            ),
        )

        row = store.db.execute(
            "SELECT exact_causal, input_group FROM pf_activity_writes WHERE act_id = ? AND path = 'out/zero.bin'",
            (act.act_id,),
        ).fetchone()
        assert int(row["exact_causal"]) == 1
        assert row["input_group"] is None
        assert store.db.execute("SELECT COUNT(*) FROM pf_artifact_input_groups WHERE act_id = ?", (act.act_id,)).fetchone()[0] == 0

        # Edit unrelated.py -> out/zero.bin MUST stay fresh (zero fallback to pf_activity_reads).
        _write_via_view(v1, "src/unrelated.py", "X = 2\n")
        assert StalenessEngine(store, "w1").analyze().stale_artifacts == ()

        # Reconciliation freshness MUST report status='no_inputs', source='pf_artifact_inputs', total_inputs=0.
        with store.read_transaction():
            head_pub = int(store.db.execute("SELECT MAX(id) FROM publications").fetchone()[0])
            reconciler = Reconciliation(store, "w1", head_pub)
            ver = reconciler.local("out/zero.bin")
            prov = reconciler.producer_provenance(ver, session_hint="w1")
        assert prov["freshness"]["status"] == "no_inputs"
        assert prov["freshness"]["source"] == "pf_artifact_inputs"
        assert prov["freshness"]["total_inputs"] == 0
    finally:
        store.close()


def test_legacy_pf_artifact_inputs_only_db_compat_in_staleness_and_reconcile(tmp_path: Path) -> None:
    """Legacy DBs containing ONLY `pf_artifact_inputs` (no `pf_artifact_input_groups` table and no
    `input_group` column) work identically in read-only `StalenessEngine` and `Reconciler`.
    """
    assert "pf_artifact_input_groups" not in STORE_REQUIRED_TABLES
    assert "pf_artifact_inputs" not in STORE_REQUIRED_TABLES

    store, db_path = _make_store(
        tmp_path,
        {
            "pf.toml": '[derived]\ninclude = ["build/*.so"]\n',
            "src/real.c": "int r = 1;\n",
            "src/noise.py": "N = 1\n",
            "build/lib.so": b"\x7fELFBASE",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        _write_via_view(v1, "build/lib.so", b"\x7fELFV2")
        now = time.time_ns()
        with store.transaction():
            store.db.execute(
                "INSERT INTO activities(act_id, session_id, cmd, cwd, exit_code, duration_ms, started_ns, ended_ns) "
                "VALUES('a1', 'w1', 'gcc src/real.c -o build/lib.so', '.', 0, 10, ?, ?)",
                (now - 10_000, now),
            )
            real_vid = int(store.db.execute("SELECT version FROM nodes WHERE session='w1' AND path='src/real.c'").fetchone()[0])
            noise_vid = int(store.db.execute("SELECT version FROM nodes WHERE session='w1' AND path='src/noise.py'").fetchone()[0])
            lib_vid = int(store.db.execute("SELECT version FROM nodes WHERE session='w1' AND path='build/lib.so'").fetchone()[0])
            store.db.executemany(
                "INSERT INTO pf_activity_reads(act_id, path, version, first_read_ns) VALUES('a1', ?, ?, ?)",
                [("src/real.c", real_vid, now - 8_000), ("src/noise.py", noise_vid, now - 8_000)],
            )
            store.db.execute(
                "INSERT INTO pf_activity_writes(act_id, path, version, write_done_ns, exact_causal) "
                "VALUES('a1', 'build/lib.so', ?, ?, 1)",
                (lib_vid, now - 2_000),
            )
            store.db.execute(
                "INSERT INTO pf_artifact_inputs(act_id, artifact_path, artifact_version, input_path, input_version) "
                "VALUES('a1', 'build/lib.so', ?, 'src/real.c', ?)",
                (lib_vid, real_vid),
            )
        # Edit src/noise.py (unrelated) and src/real.c (real input) before stripping new schema.
        _write_via_view(v1, "src/noise.py", "N = 2\n")
        _write_via_view(v1, "src/real.c", "int r = 2;\n")
    finally:
        store.close()

    # Strip `pf_artifact_input_groups` and `pf_activity_writes.input_group` to simulate a legacy DB.
    raw = sqlite3.connect(str(db_path))
    try:
        raw.execute("PRAGMA foreign_keys=OFF")
        raw.execute("DROP TABLE pf_artifact_input_groups")
        raw.execute(
            """
            CREATE TABLE pf_activity_writes_old(
                act_id TEXT NOT NULL REFERENCES activities(act_id),
                path TEXT NOT NULL,
                version INTEGER NOT NULL REFERENCES versions(id),
                write_done_ns INTEGER,
                exact_causal INTEGER,
                PRIMARY KEY(act_id, path, version)
            )
            """
        )
        raw.execute(
            "INSERT INTO pf_activity_writes_old SELECT act_id, path, version, write_done_ns, exact_causal FROM pf_activity_writes"
        )
        raw.execute("DROP TABLE pf_activity_writes")
        raw.execute("ALTER TABLE pf_activity_writes_old RENAME TO pf_activity_writes")
        raw.commit()
    finally:
        raw.close()

    # Read-only open on legacy DB: StalenessEngine + Reconciler both use pf_artifact_inputs accurately!
    with Store(db_path, read_only=True) as ro:
        tables = {r[0] for r in ro.db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert "pf_artifact_input_groups" not in tables

        rep = StalenessEngine(ro, "w1").analyze()
        assert [a.artifact_path for a in rep.stale_artifacts] == ["build/lib.so"]
        assert {d.input_path for d in rep.stale_artifacts[0].direct_drifts} == {"src/real.c"}

        with ro.read_transaction():
            head_pub = int(ro.db.execute("SELECT MAX(id) FROM publications").fetchone()[0])
            rec_eng = Reconciliation(ro, "w1", head_pub)
            ver = rec_eng.local("build/lib.so")
            prov = rec_eng.producer_provenance(ver, session_hint="w1")
        assert prov["freshness"]["source"] == "pf_artifact_inputs"
        assert prov["freshness"]["status"] == "fresh"
        assert prov["freshness"]["fresh_inputs"] == ["src/real.c@v1"]

    # Writable reopen migrates `pf_artifact_input_groups` + `input_group` idempotently while keeping legacy data readable.
    with Store(db_path) as rw:
        tables = {r[0] for r in rw.db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert "pf_artifact_input_groups" in tables
        cols = {str(r["name"]) for r in rw.db.execute("PRAGMA table_info(pf_activity_writes)").fetchall()}
        assert "input_group" in cols
        rep2 = StalenessEngine(rw, "w1").analyze()
        assert [a.artifact_path for a in rep2.stale_artifacts] == ["build/lib.so"]
        assert {d.input_path for d in rep2.stale_artifacts[0].direct_drifts} == {"src/real.c"}


def test_staleness_scoped_loading_handles_chunking_and_ignores_incomplete_activities(tmp_path: Path) -> None:
    """`StalenessEngine` scopes lineage table loads to completed `activities` across >500 chunk boundaries."""
    store, _ = _make_store(
        tmp_path,
        {
            "pf.toml": '[derived]\ninclude = ["out/*.bin"]\n',
            "src/a.py": "A = 1\n",
            "out/x.bin": b"\x00X1",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        now = time.time_ns()
        a_vid = int(store.db.execute("SELECT version FROM nodes WHERE session='w1' AND path='src/a.py'").fetchone()[0])
        x_vid = int(store.db.execute("SELECT version FROM nodes WHERE session='w1' AND path='out/x.bin'").fetchone()[0])
        with store.transaction():
            # Insert 520 completed activities (exceeds _SQLITE_IN_CHUNK=500) + 1 incomplete activity (ended_ns IS NULL).
            store.db.executemany(
                "INSERT INTO activities(act_id, session_id, cmd, cwd, exit_code, duration_ms, started_ns, ended_ns) "
                "VALUES(?, 'w1', 'echo ok', '.', 0, 1, ?, ?)",
                [(f"a{i}", now + i, now + i + 1) for i in range(1, 521)],
            )
            store.db.execute(
                "INSERT INTO activities(act_id, session_id, cmd, cwd, exit_code, duration_ms, started_ns, ended_ns) "
                "VALUES('a_inflight', 'w1', 'sleep 99', '.', NULL, NULL, ?, NULL)",
                (now + 999,),
            )
            # Attach grouped exact inputs to the last completed activity (in chunk #2!) AND bogus rows to a_inflight.
            store.db.execute(
                "INSERT INTO pf_activity_writes(act_id, path, version, write_done_ns, exact_causal, input_group) "
                "VALUES('a520', 'out/x.bin', ?, ?, 1, 'g1')",
                (x_vid, now + 520),
            )
            store.db.execute(
                "INSERT INTO pf_artifact_input_groups(act_id, input_group, input_path, input_version) "
                "VALUES('a520', 'g1', 'src/a.py', ?)",
                (a_vid,),
            )
            store.db.execute(
                "INSERT INTO pf_artifact_input_groups(act_id, input_group, input_path, input_version) "
                "VALUES('a_inflight', 'g1', 'src/a.py', ?)",
                (a_vid,),
            )

        v1 = View(store, "w1")
        _write_via_view(v1, "src/a.py", "A = 2\n")
        rep = StalenessEngine(store, "w1").analyze()
        assert [a.artifact_path for a in rep.stale_artifacts] == ["out/x.bin"]
        assert rep.stale_artifacts[0].producer_act_id == "a520"
    finally:
        store.close()


def test_concurrent_3_worker_sqlite_stress_zero_database_is_locked(tmp_path: Path) -> None:
    """3 concurrent workers on independent `Store` connections experience ZERO `database is locked`
    errors while w1 finishes a 2,000-write + 400-read activity and w2/w3 execute concurrent writes/reads.
    """
    n_inputs = 400
    n_artifacts = 2000
    input_paths = [f"src/in_{i:04d}.txt" for i in range(n_inputs)]
    artifact_paths = [f"out/art_{i:04d}.bin" for i in range(n_artifacts)]
    files: dict[str, str | bytes] = {
        "pf.toml": '[derived]\ninclude = ["out/*.bin"]\n',
        "src/w2.txt": "w2-init\n",
        "src/w3.txt": "w3-init\n",
        **{p: f"v1-{i}\n" for i, p in enumerate(input_paths)},
    }
    init_store, db_path = _make_store(tmp_path, files)
    try:
        for wid in ("w1", "w2", "w3"):
            init_store.dispatch(wid, worker_id=wid)
    finally:
        init_store.close()

    # Open dedicated SQLite connections per worker with a tight busy_timeout (5s) so any real lock stall fails loudly.
    errors: list[tuple[str, BaseException]] = []
    start_barrier = threading.Barrier(3)
    w1_done = threading.Event()
    peer_ops = {"w2": 0, "w3": 0}
    peer_max_latency = {"w2": 0.0, "w3": 0.0}

    def _run_w1() -> None:
        with Store(db_path) as s1:
            s1.db.execute("PRAGMA busy_timeout=5000")
            try:
                v1 = View(s1, "w1")
                rec1 = ActivityRecorder(s1, "w1", boundary=v1)
                scope = rec1.begin_activity("python3 heavy_build.py", ".")
                now_ns = time.time_ns()
                _bulk_seed_write_nodes(s1, "w1", scope.act_id, artifact_paths, now_ns=now_ns)
                shared = tuple(input_paths)
                obs = CommandObservation(
                    read_paths=shared,
                    write_paths=tuple(artifact_paths),
                    read_first_ns=tuple((p, now_ns - 5_000_000) for p in input_paths),
                    write_done_ns=tuple((p, now_ns + i) for i, p in enumerate(artifact_paths)),
                    artifact_causal_inputs=tuple((ap, shared) for ap in artifact_paths),
                    exit_code=0,
                )
                start_barrier.wait(timeout=10.0)
                rec1.finish_activity(scope, observation=obs, exit_code=0)
            except BaseException as exc:  # pragma: no cover - surfaced by assertion below
                errors.append(("w1", exc))
            finally:
                w1_done.set()

    def _run_peer(wid: str) -> None:
        with Store(db_path) as sp:
            sp.db.execute("PRAGMA busy_timeout=5000")
            try:
                vp = View(sp, wid)
                recp = ActivityRecorder(sp, wid, boundary=vp)
                eng = StalenessEngine(sp, wid)
                start_barrier.wait(timeout=10.0)
                idx = 0
                while not w1_done.is_set() or idx < 5:
                    t0 = time.perf_counter()
                    sc = recp.begin_activity(f"echo {wid}-{idx}", ".")
                    _write_via_view(vp, f"src/{wid}.txt", f"{wid}-iter-{idx}\n")
                    recp.finish_activity(
                        sc,
                        observation=CommandObservation(
                            read_paths=(f"src/{wid}.txt",),
                            write_paths=(f"src/{wid}.txt",),
                            exit_code=0,
                        ),
                    )
                    eng.analyze()
                    elapsed = time.perf_counter() - t0
                    peer_max_latency[wid] = max(peer_max_latency[wid], elapsed)
                    idx += 1
                    peer_ops[wid] = idx
                    if idx >= 40:
                        break
            except BaseException as exc:  # pragma: no cover - surfaced by assertion below
                errors.append((wid, exc))

    threads = [
        threading.Thread(target=_run_w1, name="w1"),
        threading.Thread(target=_run_peer, args=("w2",), name="w2"),
        threading.Thread(target=_run_peer, args=("w3",), name="w3"),
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=30.0)
        assert not th.is_alive(), f"worker thread {th.name} hung"

    assert errors == [], f"concurrent SQLite errors: {errors!r}"
    assert peer_ops["w2"] >= 5 and peer_ops["w3"] >= 5
    assert peer_max_latency["w2"] < 2.0 and peer_max_latency["w3"] < 2.0

    with Store(db_path, read_only=True) as ro:
        assert ro.db.execute("SELECT COUNT(*) FROM pf_artifact_input_groups").fetchone()[0] == n_inputs
        assert ro.db.execute("SELECT COUNT(*) FROM pf_artifact_inputs").fetchone()[0] == 0


def test_trace_events_with_wall_clock_and_transitions_produce_exact_groups(tmp_path: Path) -> None:
    """End-to-end `TraceEventFrame` replay verifies wall-clock dynamic transition caching
    and exact group assignment when two artifacts read different versions of the same input.
    """
    store, _ = _make_store(
        tmp_path,
        {
            "pf.toml": '[derived]\ninclude = ["out/*.bin"]\n',
            "src/data.txt": "v1\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=v1)
        scope = rec.begin_activity("build1 && edit && build2", ".")

        t0 = time.time_ns()
        time.sleep(0.002)
        _write_via_view(v1, "out/first.bin", b"\x00FIRST")
        v1.freeze_all()
        t1 = time.time_ns()
        time.sleep(0.002)
        # Mid-command self-edit of src/data.txt between building first.bin and second.bin!
        t_edit = time.time_ns()
        _write_via_view(v1, "src/data.txt", "v2\n")
        v1.freeze_all()
        time.sleep(0.002)
        t2 = time.time_ns()
        time.sleep(0.002)
        _write_via_view(v1, "out/second.bin", b"\x00SECOND")
        v1.freeze_all()
        t3 = time.time_ns()

        # Separate child processes (build1=pid 11, edit=pid 12, build2=pid 13) with PROC_EXIT
        # so out/first.bin completes at t1 (before src/data.txt edit) and out/second.bin at t3 (after edit).
        events = [
            TraceEventFrame(kind=TraceEventKind.CMD_START, ts_ns=t0 - 1000, pid=10, tgid=10, cmd="sh"),
            TraceEventFrame(kind=TraceEventKind.EXEC, ts_ns=t0 - 500, pid=11, ppid=10, tgid=11, path="/usr/bin/build1"),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t0, pid=11, tgid=11, path="/work/src/data.txt", mode=AccessMode.READ),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t1 - 100, pid=11, tgid=11, path="/work/out/first.bin", mode=AccessMode.TRUNCATE),
            TraceEventFrame(kind=TraceEventKind.PROC_EXIT, ts_ns=t1, pid=11, tgid=11, exit_code=0),
            TraceEventFrame(kind=TraceEventKind.EXEC, ts_ns=t_edit - 100, pid=12, ppid=10, tgid=12, path="/usr/bin/edit"),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t_edit, pid=12, tgid=12, path="/work/src/data.txt", mode=AccessMode.TRUNCATE),
            TraceEventFrame(kind=TraceEventKind.PROC_EXIT, ts_ns=t_edit + 100, pid=12, tgid=12, exit_code=0),
            TraceEventFrame(kind=TraceEventKind.EXEC, ts_ns=t2 - 100, pid=13, ppid=10, tgid=13, path="/usr/bin/build2"),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t2, pid=13, tgid=13, path="/work/src/data.txt", mode=AccessMode.READ),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=t3 - 100, pid=13, tgid=13, path="/work/out/second.bin", mode=AccessMode.TRUNCATE),
            TraceEventFrame(kind=TraceEventKind.PROC_EXIT, ts_ns=t3, pid=13, tgid=13, exit_code=0),
            TraceEventFrame(kind=TraceEventKind.CMD_END, ts_ns=t3 + 1000, pid=10, tgid=10, exit_code=0),
        ]
        act = rec.finish_activity(scope, events=events, workspace_root="/work", exit_code=0)

        rows = {
            str(r["path"]): str(r["input_group"])
            for r in store.db.execute(
                "SELECT path, input_group FROM pf_activity_writes WHERE act_id = ? AND path LIKE 'out/%'",
                (act.act_id,),
            ).fetchall()
        }
        # first.bin read src/data.txt@v1, second.bin read src/data.txt@v2 -> distinct input groups!
        assert rows["out/first.bin"] != rows["out/second.bin"]
        # After command finishes, src/data.txt is live at v2: first.bin is stale, second.bin is fresh!
        rep = StalenessEngine(store, "w1").analyze()
        assert [a.artifact_path for a in rep.stale_artifacts] == ["out/first.bin"]
    finally:
        store.close()


def test_self_inclusive_shared_group_avoids_quadratic_shattering_and_handles_self_only(tmp_path: Path) -> None:
    """When a single unit reads and rewrites W pre-existing files (observer raw group includes the
    written paths themselves), `pf_artifact_input_groups` stores ONE shared group (W rows, not W^2)
    while readers exclude self-edges, and self-only closures map to `input_group=NULL`.
    """
    n_files = 50
    art_paths = [f"out/f_{i:02d}.bin" for i in range(n_files)]
    files: dict[str, str | bytes] = {
        "pf.toml": '[derived]\ninclude = ["out/*.bin"]\n',
        "src/base.py": "B = 1\n",
        "out/self_only.bin": b"\x00SELF0",
        **{p: f"\x00BASE-{i}".encode() for i, p in enumerate(art_paths)},
    }
    store, _ = _make_store(tmp_path, files)
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=v1)
        scope = rec.begin_activity("rewrite_all", ".")
        for p in art_paths:
            _write_via_view(v1, p, b"\x00NEW")
        _write_via_view(v1, "out/self_only.bin", b"\x00SELF1")

        # Observer raw group contains all 50 pre-existing artifacts + src/base.py; self_only has only itself.
        raw_group = tuple(sorted([*art_paths, "src/base.py"]))
        grouped_obs = SimpleNamespace(
            read_paths=(*raw_group, "out/self_only.bin"),
            write_paths=(*art_paths, "out/self_only.bin"),
            exec_paths=(),
            unlinked_paths=(),
            renamed_paths=(),
            read_first_ns=(),
            write_done_ns=(),
            effective_exit_code=0,
            duration_ms=5,
            truncated=False,
            warnings=(),
            exec_units=(),
            has_stdio_capture=False,
            artifact_causal_inputs=(),
            artifact_input_groups=(("obs_g1", raw_group), ("obs_self", ("out/self_only.bin",))),
            artifact_to_input_group=(
                *((p, "obs_g1") for p in art_paths),
                ("out/self_only.bin", "obs_self"),
            ),
        )
        act = rec.finish_activity(scope, observation=grouped_obs, exit_code=0)  # type: ignore[arg-type]

        # All 50 files share 1 group (`g1`) with 51 rows (NOT 50*50=2,500!), while self_only gets NULL.
        group_count = store.db.execute(
            "SELECT COUNT(*) FROM pf_artifact_input_groups WHERE act_id = ?",
            (act.act_id,),
        ).fetchone()[0]
        assert group_count == n_files + 1
        distinct = {
            r["input_group"]
            for r in store.db.execute(
                "SELECT DISTINCT input_group FROM pf_activity_writes WHERE act_id = ? AND path != 'out/self_only.bin'",
                (act.act_id,),
            ).fetchall()
        }
        assert distinct == {"g1"}
        self_row = store.db.execute(
            "SELECT exact_causal, input_group FROM pf_activity_writes WHERE act_id = ? AND path = 'out/self_only.bin'",
            (act.act_id,),
        ).fetchone()
        assert int(self_row["exact_causal"]) == 1
        assert self_row["input_group"] is None

        # Editing src/base.py stales ONLY the 50 files in g1, NEVER out/self_only.bin!
        _write_via_view(v1, "src/base.py", "B = 2\n")
        stale = {a.artifact_path for a in StalenessEngine(store, "w1").analyze().stale_artifacts}
        assert stale == set(art_paths)
        assert "out/self_only.bin" not in stale
    finally:
        store.close()
