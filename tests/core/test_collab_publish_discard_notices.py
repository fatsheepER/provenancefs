"""Comprehensive unit & multi-session tests for TB4-R1-2.4:
- Atomic `pf publish` (all modified files + file group) & `pf sync` & `pf note`
- Dual-parent DAG 3-way Tier 1 merge (silent non-overlapping + overlapping conflict slice + peer verification)
- Tier 2 binary/artifact conflict provenance (both sides' producer cmd/exit_code/timestamp) + recompute & `--ours`
- `pf discard` + `pf_dead_ends` schema + silent vs noted discards + `pf log [--dead-ends]` + `pf show dN`
- High-SNR `pf_context` passive reminder gating (peer updates + file_note, dead-end auto-silence > 2,
  and zero-leak read-only in-flight "施工牌" at most once per `(peer, file)` per session)
- Upgraded `pf status` recovery panel & `PFRpcServer` multi-session + cancellation wire protocol.
"""

from __future__ import annotations

import json
import os
import stat
import threading
import time
from pathlib import Path

from pf_core.activity import ActivityRecorder
from pf_core.cli import PFCliDispatcher
from pf_core.contracts import (
    DEAD_END_AUTOSILENCE_TRUNK_ADVANCES,
    STORE_REQUIRED_TABLES,
    PassiveNoticeKind,
    RpcCancelFrame,
    RpcRequestFrame,
    RpcResponseFrame,
)
from pf_core.dead_ends import discard, get_dead_end, list_dead_ends, trunk_advances_since
from pf_core.publication import publish, sync
from pf_core.queries import FileQueries
from pf_core.reconcile import lineage
from pf_core.rpc import PFRpcServer, send_rpc_request
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_core.view import View


def _make_store(tmp_path: Path, files: dict[str, bytes | str]) -> tuple[Store, Path]:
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
    store = Store.initialize(db_path, seed, origin="unit-test")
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


def _record_synthetic_activity(
    store: Store,
    session: str,
    cmd: str,
    *,
    exit_code: int,
    read_paths: tuple[str, ...] = (),
    write_paths: tuple[str, ...] = (),
    stdout: str = "",
    stderr: str = "",
) -> str:
    rec = ActivityRecorder(store, session)
    scope = rec.begin_activity(cmd, ".")
    now_ns = time.time_ns()
    with store.transaction():
        store.db.execute(
            "UPDATE activities SET exit_code=?, duration_ms=?, ended_ns=? WHERE act_id=?",
            (exit_code, 42, now_ns, scope.act_id),
        )
        for p in read_paths:
            row = store.db.execute(
                "SELECT version FROM nodes WHERE session=? AND path=?",
                (session, p),
            ).fetchone()
            if row is not None:
                store.db.execute(
                    "INSERT OR IGNORE INTO pf_activity_reads(act_id, path, version) VALUES(?, ?, ?)",
                    (scope.act_id, p, int(row["version"])),
                )
        for p in write_paths:
            row = store.db.execute(
                "SELECT version FROM nodes WHERE session=? AND path=?",
                (session, p),
            ).fetchone()
            if row is not None:
                store.db.execute(
                    "INSERT OR IGNORE INTO pf_activity_writes(act_id, path, version) VALUES(?, ?, ?)",
                    (scope.act_id, p, int(row["version"])),
                )
    scope.finished = True
    store.record_activity_output(scope.act_id, stdout, stderr)
    return scope.act_id


def test_atomic_publish_all_and_file_group_and_file_notes(tmp_path: Path) -> None:
    store, _ = _make_store(
        tmp_path,
        {
            "a.py": "def alpha():\n    return 1\n",
            "b.py": "def beta():\n    return 2\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        _write_via_view(v1, "a.py", "def alpha():\n    return 10\n")
        _write_via_view(v1, "b.py", "def beta():\n    return 20\n")
        _write_via_view(v1, "sub/new_mod.py", "def gamma():\n    return 30\n")

        # Attach explicit file note before publish.
        q1 = FileQueries(store, "w1")
        note_res = q1.note("a.py", "Keep alpha deterministic for tests")
        assert note_res["handle"] == "a.py@~1"

        # File-group atomic publish: only a.py + sub/new_mod.py (auto-includes new dir `sub`).
        res1 = publish(store, "w1", "Publish alpha and new_mod", ["a.py", "sub/new_mod.py"])
        assert res1.state == "published"
        assert res1.publication == 2
        pub_paths = {c.path for c in res1.changes}
        assert "a.py" in pub_paths
        assert "sub/new_mod.py" in pub_paths
        assert "b.py" not in pub_paths

        # b.py remains an unpublished draft in w1.
        remaining_drafts = {d["path"] for d in store.drafts("w1")}
        assert remaining_drafts == {"b.py"}

        # Whole-session publish with no paths publishes remaining b.py.
        res2 = publish(store, "w1", "Publish remaining beta")
        assert res2.state == "published"
        assert res2.publication == 3
        assert {c.path for c in res2.changes} == {"b.py"}
        assert store.drafts("w1") == []

        # Idempotent no-op publish when no drafts remain.
        res3 = publish(store, "w1", "Nothing left")
        assert res3.state == "no_changes"

        # Log carries file_note & symbol delta.
        log_a = q1.log("a.py")
        assert log_a.entries[0]["note"] == "Keep alpha deterministic for tests"
        assert "~alpha" in log_a.entries[0]["symbols"]
    finally:
        store.close()


def test_tier1_non_overlapping_auto_merge_and_overlapping_conflict_with_peer_verification(tmp_path: Path) -> None:
    initial_py = (
        "def top_func():\n"
        "    return 1\n"
        "\n"
        "def mid_func():\n"
        "    return 2\n"
        "\n"
        "def bot_func():\n"
        "    return 3\n"
    )
    store, _ = _make_store(tmp_path, {"solve.py": initial_py})
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")

        # 1. Non-overlapping edits: W1 edits top_func, W2 edits bot_func.
        _write_via_view(
            v1,
            "solve.py",
            initial_py.replace("return 1", "return 100"),
        )
        _record_synthetic_activity(
            store,
            "w1",
            "pytest -q tests/test_top.py",
            exit_code=0,
            read_paths=("solve.py",),
            stdout="1 passed\n",
        )
        FileQueries(store, "w1").note("solve.py", "Updated top_func constant")
        p1 = publish(store, "w1", "W1 updates top_func", ["solve.py"])
        assert p1.state == "published"

        _write_via_view(
            v2,
            "solve.py",
            initial_py.replace("return 3", "return 300"),
        )
        p2 = publish(store, "w2", "W2 updates bot_func", ["solve.py"])
        assert p2.state == "published"
        assert len(p2.merged) == 1
        merged_content = store.live_content("w2", "solve.py").decode("utf-8")
        assert "return 100" in merged_content
        assert "return 300" in merged_content

        # Verify dual-parent DAG lineage in pf_merge_parents!
        merged_vid = p2.changes[0].version_id
        parents = lineage(store, merged_vid)
        assert {p["role"] for p in parents} == {"draft", "public"}

        # 2. Overlapping edits on mid_func: W1 syncs and edits mid_func -> publish; W2 edits mid_func -> conflict!
        sync_w1 = sync(store, "w1")
        assert sync_w1.state == "synced"
        cur_w1 = store.live_content("w1", "solve.py").decode("utf-8")
        _write_via_view(v1, "solve.py", cur_w1.replace("return 2", "return 211"))
        _record_synthetic_activity(
            store,
            "w1",
            "pytest -q tests/test_mid.py",
            exit_code=0,
            read_paths=("solve.py",),
            stdout="2 passed\n",
        )
        FileQueries(store, "w1").note("solve.py", "mid_func uses W1 formula 211")
        p3 = publish(store, "w1", "W1 updates mid_func", ["solve.py"])
        assert p3.state == "published"

        cur_w2 = store.live_content("w2", "solve.py").decode("utf-8")
        _write_via_view(v2, "solve.py", cur_w2.replace("return 2", "return 222"))
        p4 = publish(store, "w2", "W2 overlapping mid_func", ["solve.py"])
        assert p4.state == "conflict"
        assert len(p4.conflicts) == 1
        c = p4.conflicts[0]
        assert c["kind"] == "text"
        assert c["path"] == "solve.py"
        assert any("<<<<<<< PF draft" in ln for ln in c["diff"])
        assert any(">>>>>>> PF public" in ln for ln in c["diff"])
        assert c["peer"]["note"] == "mid_func uses W1 formula 211"
        assert c["peer"]["verification"]["status"] == "passed"
        assert c["peer"]["verification"]["exit_code"] == 0
        assert "pytest" in c["peer"]["verification"]["cmd"]

        # Re-publishing without removing conflict markers stays conflicted.
        p4_retry = publish(store, "w2", "Still has markers", ["solve.py"])
        assert p4_retry.state == "conflict"

        # Resolve conflict markers in W2 and publish cleanly.
        resolved_code = cur_w2.replace("return 2", "return 211 + 222")
        _write_via_view(v2, "solve.py", resolved_code)
        p5 = publish(store, "w2", "Resolved mid_func conflict", ["solve.py"])
        assert p5.state == "published"
        assert store.live_content("w2", "solve.py").decode("utf-8") == resolved_code
        assert {p["role"] for p in lineage(store, p5.changes[0].version_id)} == {"draft", "public"}
    finally:
        store.close()


def test_tier2_binary_conflict_producer_provenance_recompute_and_ours(tmp_path: Path) -> None:
    base_npz = b"PK\x03\x04\x00" + b"BASE" * 256
    store, _ = _make_store(tmp_path, {"results/walk.npz": base_npz})
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        store.dispatch("w3", worker_id="w3")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        v3 = View(store, "w3")

        # W1 produces Tier 2 artifact & publishes.
        _write_via_view(v1, "results/walk.npz", b"PK\x03\x04\x00" + b"W1_RUN" * 256)
        _record_synthetic_activity(
            store,
            "w1",
            "python3 solve.py --seed 1",
            exit_code=0,
            write_paths=("results/walk.npz",),
        )
        p1 = publish(store, "w1", "W1 walk artifact", ["results/walk.npz"])
        assert p1.state == "published"

        # W2 produces competing Tier 2 artifact -> conflict with BOTH producers' cmd/exit/timestamp!
        w2_bytes = b"PK\x03\x04\x00" + b"W2_RUN" * 256
        _write_via_view(v2, "results/walk.npz", w2_bytes)
        _record_synthetic_activity(
            store,
            "w2",
            "python3 solve.py --seed 2",
            exit_code=0,
            write_paths=("results/walk.npz",),
        )
        p2 = publish(store, "w2", "W2 competing walk", ["results/walk.npz"])
        assert p2.state == "conflict"
        c = p2.conflicts[0]
        assert c["kind"] == "artifact"
        assert c["is_tier2"] is True
        assert c["ours_producer"]["cmd"] == "python3 solve.py --seed 2"
        assert c["ours_producer"]["exit_code"] == 0
        assert c["ours_producer"]["timestamp"] is not None
        assert c["peer_producer"]["cmd"] == "python3 solve.py --seed 1"
        assert c["peer_producer"]["exit_code"] == 0
        assert c["peer_producer"]["timestamp"] is not None
        # Binary bytes in W2 must NEVER be corrupted by conflict markers!
        assert store.live_content("w2", "results/walk.npz") == w2_bytes

        # Resolution path A: explicit `--ours` override publishes W2's artifact cleanly!
        p2_ours = publish(store, "w2", "Override walk with W2", ["results/walk.npz"], ours=True)
        assert p2_ours.state == "published"
        assert store.live_content("w2", "results/walk.npz") == w2_bytes
        assert {p["role"] for p in lineage(store, p2_ours.changes[0].version_id)} == {"draft", "public"}

        # Resolution path B: W3 conflicts, then re-computes a fresh artifact version -> publishes without `--ours`!
        _write_via_view(v3, "results/walk.npz", b"PK\x03\x04\x00" + b"W3_OLD" * 256)
        _record_synthetic_activity(
            store,
            "w3",
            "python3 solve.py --seed 3a",
            exit_code=0,
            write_paths=("results/walk.npz",),
        )
        p3_conf = publish(store, "w3", "W3 old walk", ["results/walk.npz"])
        assert p3_conf.state == "conflict"
        # Re-compute fresh artifact after seeing conflict.
        w3_recomputed = b"PK\x03\x04\x00" + b"W3_RECOMPUTED" * 256
        _write_via_view(v3, "results/walk.npz", w3_recomputed)
        _record_synthetic_activity(
            store,
            "w3",
            "python3 solve.py --seed 3b",
            exit_code=0,
            write_paths=("results/walk.npz",),
        )
        p3_ok = publish(store, "w3", "W3 recomputed walk", ["results/walk.npz"])
        assert p3_ok.state == "published"
        assert store.live_content("w3", "results/walk.npz") == w3_recomputed
    finally:
        store.close()


def test_discard_dead_ends_silent_vs_noted_and_passive_autosilence(tmp_path: Path) -> None:
    base_code = "def step(x, dt):\n    return x + dt\n\ndef helper():\n    return 0\n"
    store, _ = _make_store(tmp_path, {"solve.py": base_code})
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        store.dispatch("w3", worker_id="w3")
        store.dispatch("w4", worker_id="w4")
        store.dispatch("w5", worker_id="w5")
        v1 = View(store, "w1")

        # 1. Silent discard (no `-m`): query-only, NEVER enters passive reminders!
        _write_via_view(v1, "solve.py", base_code.replace("return x + dt", "return x + 999 * dt"))
        d_silent = discard(store, "w1", ["solve.py"], note="")
        assert d_silent.discarded is True
        assert d_silent.record is not None
        assert d_silent.record.dead_end_id == "d1"
        assert d_silent.record.eligible_for_passive_notice is False
        assert store.live_content("w1", "solve.py").decode("utf-8") == base_code
        assert store.drafts("w1") == []

        # W2 touching solve.py must NOT receive a passive reminder for silent d1!
        q2 = FileQueries(store, "w2")
        ctx_silent = q2.on_file_touch("solve.py", op="read")
        assert ctx_silent.is_empty

        # 2. Noted discard (`-m "Euler diverged"`) linked to failed command + stderr!
        broken_code = base_code.replace("return x + dt", "return x / 0.0  # Euler exploded")
        _write_via_view(v1, "solve.py", broken_code)
        fail_act = _record_synthetic_activity(
            store,
            "w1",
            "python3 solve.py",
            exit_code=1,
            read_paths=("solve.py",),
            stdout="step=0\n",
            stderr="ZeroDivisionError: float division by zero\n",
        )
        d_noted = discard(store, "w1", ["solve.py"], note="Euler diverged at dt=0.05")
        assert d_noted.discarded is True
        assert d_noted.record is not None
        rec = d_noted.record
        assert rec.dead_end_id == "d2"
        assert rec.eligible_for_passive_notice is True
        assert rec.last_failed_act_id is None
        assert rec.last_exit_code is None
        assert "step" in rec.touched_symbols
        assert rec.diff_blob_sha256 is not None

        # Verify SQLite pf_dead_ends table columns satisfy STORE_REQUIRED_TABLES contract.
        cols = {r[1] for r in store.db.execute("PRAGMA table_info(pf_dead_ends)").fetchall()}
        assert STORE_REQUIRED_TABLES["pf_dead_ends"].issubset(cols)

        # `pf log solve.py` shows trailing "2 discarded attempts"; `--dead-ends` shows both d2 and d1.
        log_default = q2.log("solve.py")
        assert log_default.dead_end_count == 2
        assert log_default.dead_ends == ()
        log_de = q2.log("solve.py", dead_ends=True)
        assert [d.record.dead_end_id for d in log_de.dead_ends] == ["d2", "d1"]

        # `pf show d2` keeps author-only version evidence separate from discard reasons.
        detail = get_dead_end(store, "d2")
        assert "Euler exploded" in detail.diff_text
        assert detail.failed_activity is None
        assert fail_act in detail.discarded[0]["readers"]
        assert not q2.show("d2")[1].discarded

        # W2 touches solve.py -> receives 1-line dead-end signpost ONCE!
        ctx1 = q2.on_file_touch("solve.py", op="read")
        de_notices = [n for n in ctx1.notices if n.kind == PassiveNoticeKind.DEAD_END]
        assert len(de_notices) == 1
        assert "d2" in de_notices[0].line
        assert "Euler diverged at dt=0.05" in de_notices[0].line
        assert "pf show d2" in de_notices[0].line

        # Second touch by W2 -> silenced (one-shot)!
        ctx2 = q2.on_file_touch("solve.py", op="write")
        assert not [n for n in ctx2.notices if n.kind == PassiveNoticeKind.DEAD_END]

        # 3. Auto-silence after target file advances > 2 trunk versions via successful `pf publish`!
        assert DEAD_END_AUTOSILENCE_TRUNK_ADVANCES == 2
        # Advance #1 (still <= 2 -> active for W3)
        _write_via_view(v1, "solve.py", base_code + "# pub 1\n")
        assert publish(store, "w1", "Advance 1", ["solve.py"]).state == "published"
        assert trunk_advances_since(store, "solve.py", rec.base_pub) == 1
        ctx_w3 = FileQueries(store, "w3").on_file_touch("solve.py", op="read")
        assert any(n.kind == PassiveNoticeKind.DEAD_END and "d2" in n.line for n in ctx_w3.notices)

        # Advance #2 (still == 2 -> active for W4)
        _write_via_view(v1, "solve.py", base_code + "# pub 1\n# pub 2\n")
        assert publish(store, "w1", "Advance 2", ["solve.py"]).state == "published"
        assert trunk_advances_since(store, "solve.py", rec.base_pub) == 2
        ctx_w4 = FileQueries(store, "w4").on_file_touch("solve.py", op="read")
        assert any(n.kind == PassiveNoticeKind.DEAD_END and "d2" in n.line for n in ctx_w4.notices)

        # Advance #3 (now 3 > 2 -> AUTO-SILENCED for W5!)
        _write_via_view(v1, "solve.py", base_code + "# pub 1\n# pub 2\n# pub 3\n")
        assert publish(store, "w1", "Advance 3", ["solve.py"]).state == "published"
        assert trunk_advances_since(store, "solve.py", rec.base_pub) == 3
        ctx_w5 = FileQueries(store, "w5").on_file_touch("solve.py", op="read")
        assert not [n for n in ctx_w5.notices if n.kind == PassiveNoticeKind.DEAD_END]
        assert list_dead_ends(store, path="solve.py")[0].auto_silenced is True
    finally:
        store.close()


def test_in_flight_zero_leak_and_peer_update_one_shot_gating(tmp_path: Path) -> None:
    base_code = "def step(x):\n    return x + 1\n"
    store, _ = _make_store(tmp_path, {"solve.py": base_code})
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        q2 = FileQueries(store, "w2")

        secret = "TOP_SECRET_UNPUBLISHED_DRAFT_TOKEN_8848"
        _write_via_view(v1, "solve.py", f"def step(x):\n    # {secret}\n    return x + 42\n")

        # W2 first read -> receives 1-line in-flight metadata notice with ZERO draft content leak!
        ctx1 = q2.on_file_touch("solve.py", op="read")
        in_flight = [n for n in ctx1.notices if n.kind == PassiveNoticeKind.IN_FLIGHT]
        assert len(in_flight) == 1
        assert "w1" in in_flight[0].line
        assert "solve.py" in in_flight[0].line
        assert "step" in in_flight[0].line
        assert secret not in ctx1.text
        assert "42" not in ctx1.text

        # W2 second read/write -> at most once per (peer, file) per session!
        ctx2 = q2.on_file_touch("solve.py", op="write")
        assert not [n for n in ctx2.notices if n.kind == PassiveNoticeKind.IN_FLIGHT]

        # W1 now publishes with explicit note -> W2 first touch gets peer update notice ONCE!
        FileQueries(store, "w1").note("solve.py", "Switched step offset to +42")
        p = publish(store, "w1", "Update step offset", ["solve.py"])
        assert p.state == "published"

        ctx3 = q2.on_file_touch("solve.py", op="read")
        peer_up = [n for n in ctx3.notices if n.kind == PassiveNoticeKind.PEER_UPDATE]
        assert len(peer_up) == 1
        assert "solve.py@v2" in peer_up[0].line
        assert "~step" in peer_up[0].line
        assert "Switched step offset to +42" in peer_up[0].line

        # Subsequent touch by W2 -> zero repeat notice!
        ctx4 = q2.on_file_touch("solve.py", op="read")
        assert ctx4.is_empty
    finally:
        store.close()


def test_unpublished_note_zero_leak_trunk_note_oneshot_and_new_file_discard(tmp_path: Path) -> None:
    store, _ = _make_store(tmp_path, {"solve.py": "def step(x):\n    return x\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        q1 = FileQueries(store, "w1")
        q2 = FileQueries(store, "w2")

        # 1. Trunk-version explicit note is delivered once on W2's first read.
        q1.note("solve.py", "Baseline contract: step must stay pure")
        c_note1 = q2.on_file_touch("solve.py", op="read")
        assert any(n.kind == PassiveNoticeKind.FILE_NOTE and "Baseline contract" in n.line for n in c_note1.notices)
        c_note2 = q2.on_file_touch("solve.py", op="read")
        assert c_note2.is_empty

        # 2. Unpublished draft file_note must NEVER leak before publish!
        _write_via_view(v1, "solve.py", "def step(x):\n    return x + 5\n")
        q1.note("solve.py", "PRIVATE_DRAFT_NOTE_SECRET_777")
        c_draft = q2.on_file_touch("solve.py", op="read")
        assert "PRIVATE_DRAFT_NOTE_SECRET_777" not in c_draft.text
        assert any(n.kind == PassiveNoticeKind.IN_FLIGHT for n in c_draft.notices)

        # 3. Discarding a newly created file removes it from session and captures /dev/null -> file diff.
        _write_via_view(v1, "experimental.py", "def exp_solver():\n    return -1\n")
        d_new = discard(store, "w1", ["experimental.py"], note="Experimental solver unstable")
        assert d_new.discarded is True
        assert d_new.removed_paths == ("experimental.py",)
        assert d_new.record is not None
        assert "exp_solver" in d_new.record.touched_symbols
        detail = get_dead_end(store, d_new.record.dead_end_id)
        assert "+++ experimental.py@~1" in detail.diff_text
        assert "+def exp_solver():" in detail.diff_text

        # Cross-file bare symbol match MUST NOT trigger `experimental.py`'s dead-end on `solve.py`;
        # touching `experimental.py` directly DOES trigger it!
        c_other = q2.on_file_touch("solve.py", op="write", touched_symbols=["exp_solver"])
        assert not [n for n in c_other.notices if n.kind == PassiveNoticeKind.DEAD_END]
        c_same = q2.on_file_touch("experimental.py", op="write")
        assert any(n.kind == PassiveNoticeKind.DEAD_END and "Experimental solver unstable" in n.line for n in c_same.notices)
    finally:
        store.close()


def test_upgraded_status_panel_and_rpc_server_cancel_and_multisession(tmp_path: Path) -> None:
    base_code = "def compute(a):\n    return a * 2\n"
    store, _ = _make_store(tmp_path, {"solve.py": base_code, "other.py": "X = 1\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")

        # W1 records a dead-end and leaves an in-flight edit on other.py, and publishes solve.py.
        _write_via_view(v1, "solve.py", "def compute(a):\n    return a / 0\n")
        discard(store, "w1", ["solve.py"], note="Division by zero")
        _write_via_view(v1, "solve.py", "def compute(a):\n    return a * 3\n")
        publish(store, "w1", "Use factor 3", ["solve.py"])
        _write_via_view(v1, "other.py", "X = 999  # SECRET_OTHER_DRAFT\n")

        # W2 touches solve.py locally so it's in W2's draft & touched scope.
        _write_via_view(v2, "solve.py", "def compute(a):\n    return a * 4\n")

        ws_w2 = tmp_path / "ws-w2"
        ws_w2.mkdir()
        runner_w2 = ValidationRunner(store, "w2", ws_w2, boundary=v2)
        disp_w2 = PFCliDispatcher(runner_w2)

        # CLI `pf status` returns upgraded objective recovery panel!
        resp = disp_w2.dispatch(["status"])
        assert resp.exit_code == 0
        out = resp.stdout
        assert "DRAFTS:" in out
        assert "~compute" in out
        assert "PEER UPDATES:" in out
        assert "Use factor 3" in out
        assert "IN-FLIGHT:" in out
        assert "other.py" in out
        assert "SECRET_OTHER_DRAFT" not in out
        assert "STALE ARTIFACTS: none" in out
        assert "STALE COMMANDS" not in out
        assert "RECENT DEAD-ENDS:" in out
        assert "Division by zero" in out

        # CLI `pf log --dead-ends`, `pf show d1`, `pf note`, unknown flag -> exit 2.
        r_log = disp_w2.dispatch(["log", "solve.py", "--dead-ends"])
        assert r_log.exit_code == 0
        assert "DEAD-ENDS:" in r_log.stdout
        assert "Division by zero" in r_log.stdout

        r_show = disp_w2.dispatch(["show", "d1"])
        assert r_show.exit_code == 0
        assert "DIFF:" not in r_show.stdout
        assert "return a / 0" not in r_show.stdout

        r_note = disp_w2.dispatch(["note", "solve.py", "W2 factor note"])
        assert r_note.exit_code == 0
        assert "Saved" in r_note.stdout

        r_bad = disp_w2.dispatch(["publish", "--bogus-flag", "-m", "x"])
        assert r_bad.exit_code == 2
        assert "unknown flag" in r_bad.stdout

        # Test PFRpcServer multi-session routing & RpcCancelFrame cancellation!
        cancel_observed = threading.Event()

        class _SlowDispatcher:
            def dispatch_request(
                self,
                req: RpcRequestFrame,
                *,
                cancel_event: threading.Event | None = None,
            ) -> RpcResponseFrame:
                if req.argv == ("sleep",):
                    assert cancel_event is not None
                    if cancel_event.wait(timeout=5.0):
                        cancel_observed.set()
                        return RpcResponseFrame(exit_code=143, cancelled=True)
                    return RpcResponseFrame(exit_code=0, stdout="finished\n")
                return RpcResponseFrame(exit_code=0, stdout=json.dumps({"sid": req.session_id}) + "\n")

        sock_path = tmp_path / "rpc" / "pf.sock"
        with PFRpcServer(
            sock_path,
            session_dispatchers={"w2": disp_w2, "slow": _SlowDispatcher()},
        ):
            r_rpc = send_rpc_request(sock_path, RpcRequestFrame(argv=("status", "--json"), cwd=".", session_id="w2"))
            assert r_rpc.exit_code == 0
            data = json.loads(r_rpc.stdout)
            assert data["session_id"] == "w2"
            assert len(data["recent_dead_ends"]) == 1

            # Explicit RpcCancelFrame test over raw AF_UNIX socket.
            import socket as _socket

            with _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM) as s:
                s.settimeout(5.0)
                s.connect(str(sock_path))
                s.sendall(RpcRequestFrame(argv=("sleep",), cwd=".", session_id="slow").to_jsonl())
                time.sleep(0.05)
                s.sendall(RpcCancelFrame(cancel=True, signal=15, reason="test").to_jsonl())
                raw_resp = b""
                while b"\n" not in raw_resp:
                    chunk = s.recv(4096)
                    if not chunk:
                        break
                    raw_resp += chunk
            cancel_resp = RpcResponseFrame.from_jsonl(raw_resp.split(b"\n", 1)[0])
            assert cancel_observed.is_set()
            assert cancel_resp.cancelled is True
            assert cancel_resp.exit_code == 143
    finally:
        store.close()
