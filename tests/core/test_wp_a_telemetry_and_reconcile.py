"""Unit tests for Stage 1 Wave 2 Part B:
1. P4 — Unified `pf_stale_notice_events` telemetry counting in `pf_core/cli.py`
   (`status`, `status --all`, `publish`, `sync` all record `len(tier_a_stale)`).
2. Hidden Defect #2 (reconcile half) — Tier 1 `[derived]` conflict freshness in
   `pf_core/reconcile.py`: Tier 1 derived files still use normal 3-way text merge
   (auto-merging non-overlapping edits cleanly), and attach `ours_producer`,
   `peer_producer`, and `freshness_comparison` whenever a conflict occurs (including
   pending conflict re-reporting and trunk-advance refresh).
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

from pf_core.activity import ActivityRecorder
from pf_core.cli import PFCliDispatcher
from pf_core.contracts import RpcRequestFrame, Tier
from pf_core.observer import CommandObservation
from pf_core.publication import publish, sync
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_core.view import View


def _make_store(
    tmp_path: Path,
    files: dict[str, bytes | str],
    *,
    host_toml: str | None = None,
) -> Store:
    seed = tmp_path / "seed"
    seed.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        dst = seed / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            dst.write_bytes(content)
        else:
            dst.write_text(content, encoding="utf-8")
    host_policy = None
    if host_toml is not None:
        host_policy = tmp_path / "host_policy.toml"
        host_policy.write_text(host_toml, encoding="utf-8")
    db_path = tmp_path / "pf-state" / "store.sqlite3"
    return Store.initialize(
        db_path,
        seed,
        origin="test:wp-a-telemetry-reconcile",
        host_task_policy=host_policy,
    )


def _write_via_view(
    view: View,
    relpath: str,
    payload: bytes | str,
    *,
    mode: int = 0o644,
) -> None:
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
        fh = view.create(relpath, stat.S_IFREG | mode, pid)
    else:
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, pid)
    view.write(fh, raw, 0, pid)
    view.flush(fh, pid)
    view.release(fh, pid)


def _record_traced_build(
    store: Store,
    session: str,
    view: View,
    cmd: str,
    *,
    reads: tuple[str, ...],
    writes: dict[str, bytes | str],
    exit_code: int = 0,
) -> str:
    rec = ActivityRecorder(store, session, boundary=view)
    scope = rec.begin_activity(cmd, ".")
    for rel, payload in writes.items():
        _write_via_view(view, rel, payload)
    act = rec.finish_activity(
        scope,
        observation=CommandObservation(
            read_paths=reads,
            write_paths=tuple(writes.keys()),
            exit_code=exit_code,
        ),
        exit_code=exit_code,
    )
    return act.act_id


# ---------------------------------------------------------------------------
# Part 1: P4 — Unified `pf_stale_notice_events` telemetry counting
# ---------------------------------------------------------------------------


def test_p4_status_all_records_only_tier_a_count_matching_publish_and_sync(tmp_path: Path) -> None:
    store = _make_store(
        tmp_path,
        {
            "pf.toml": '[derived]\ninclude = ["archive-clone"]\n',
            "src/app.py": "VAL = 1\n",
            "src/note.txt": "note v1\n",
            "src/peer.txt": "peer v1\n",
            "results/.keep": "",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")

        # Produce 2 Tier A deliverables (1 trunk Tier 2 `.npz` + 1 explicit `[derived]` Tier 1 text)
        # and 12 Tier B private-subdir `.npz` artifacts from src/app.py@v1.
        tier_b_paths = [f"private_sweep/s{i:02d}.npz" for i in range(12)]
        writes: dict[str, bytes | str] = {
            "results/out.npz": b"PK\x03\x04\x00OUT1" * 16,
            "archive-clone": "HEADER v1\nBODY v1\n",
        }
        for p in tier_b_paths:
            writes[p] = b"PK\x03\x04\x00PRIV" * 8
        _record_traced_build(
            store,
            "w1",
            v1,
            "python3 build_all.py",
            reads=("src/app.py",),
            writes=writes,
        )
        assert publish(store, "w1", "publish trunk artifact", ["results/out.npz"], boundary=v1).state == "published"

        # Mutate upstream src/app.py -> 2 Tier A + 12 Tier B = 14 total stale artifacts.
        _write_via_view(v1, "src/app.py", "VAL = 2\n")

        ws1 = tmp_path / "ws-w1"
        ws1.mkdir()
        cli1 = PFCliDispatcher(ValidationRunner(store, "w1", ws1, boundary=v1))

        # 1) `pf status`: records Tier A count = 2.
        r_st = cli1.dispatch_request(RpcRequestFrame(argv=("status",), cwd=".", attempt_id="a1"))
        assert r_st.exit_code == 0
        assert "stale_artifacts: 2 (+12 local)" in r_st.stdout

        # 2) `pf status --all`: renders all 14 in stdout, but telemetry MUST record Tier A count = 2!
        r_all = cli1.dispatch_request(RpcRequestFrame(argv=("status", "--all"), cwd=".", attempt_id="a2"))
        assert r_all.exit_code == 0
        assert "STALE ARTIFACTS (14):" in r_all.stdout

        # 3) `pf publish` on unrelated file: unchanged stale artifacts are deduped (suppressed_dedup),
        #    while mutating `src/app.py` (new drift) emits the 2 Tier A stale artifacts once.
        _write_via_view(v1, "src/note.txt", "note v2\n")
        r_pub_unrel = cli1.dispatch_request(
            RpcRequestFrame(argv=("publish", "src/note.txt", "-m", "update note"), cwd=".", attempt_id="a3")
        )
        assert r_pub_unrel.exit_code == 0
        assert "STALE ARTIFACTS" not in r_pub_unrel.stdout

        _write_via_view(v1, "src/app.py", "VAL = 3\n")
        r_pub_drift = cli1.dispatch_request(
            RpcRequestFrame(argv=("publish", "src/app.py", "-m", "update app"), cwd=".", attempt_id="a3b")
        )
        assert r_pub_drift.exit_code == 0
        assert "STALE ARTIFACTS (2):" in r_pub_drift.stdout

        # 4) Peer publishes unrelated file -> `pf sync` suppresses unchanged risks;
        #    peer publishes new `src/app.py` -> `pf sync` emits Tier A count = 2.
        _write_via_view(v2, "src/peer.txt", "peer v2\n")
        assert publish(store, "w2", "peer update", ["src/peer.txt"], boundary=v2).state == "published"
        r_sync_unrel = cli1.dispatch_request(RpcRequestFrame(argv=("sync",), cwd=".", attempt_id="a4"))
        assert r_sync_unrel.exit_code == 0
        assert "STALE ARTIFACTS" not in r_sync_unrel.stdout

        assert sync(store, "w2", boundary=v2).state == "synced"
        _write_via_view(v2, "src/app.py", "VAL = 4\n")
        assert publish(store, "w2", "peer app update", ["src/app.py"], boundary=v2).state == "published"
        r_sync_drift = cli1.dispatch_request(RpcRequestFrame(argv=("sync",), cwd=".", attempt_id="a4b"))
        assert r_sync_drift.exit_code == 0
        assert "STALE ARTIFACTS (2):" in r_sync_drift.stdout

        rows = store.db.execute(
            "SELECT cmd, attempt_id, stale_artifacts_count, stale_tests_count, delivery_state, suppressed_count "
            "FROM pf_stale_notice_events ORDER BY id ASC"
        ).fetchall()
        assert [
            (r["cmd"], r["attempt_id"], int(r["stale_artifacts_count"]), int(r["stale_tests_count"]), r["delivery_state"])
            for r in rows
        ] == [
            ("status", "a1", 2, 0, "generated"),
            ("status", "a2", 2, 0, "generated"),
            ("publish", "a3", 0, 0, "suppressed_dedup"),
            ("publish", "a3b", 2, 0, "generated"),
            ("sync", "a4", 0, 0, "suppressed_dedup"),
            ("sync", "a4b", 2, 0, "generated"),
        ]
    finally:
        store.close()


def test_p4_status_all_zero_tier_a_with_many_tier_b_never_inflates_telemetry(tmp_path: Path) -> None:
    store = _make_store(
        tmp_path,
        {
            "src/app.py": "VAL = 1\n",
            "src/note.txt": "note v1\n",
            "src/peer.txt": "peer v1\n",
            "tests/test_app.py": "def test_ok(): assert True\n",
            "results/.keep": "",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        rec1 = ActivityRecorder(store, "w1", boundary=v1)

        # Build 12 Tier B private artifacts from src/app.py@v1 (0 Tier A artifacts).
        tier_b_writes = {f"private_sweep/s{i:02d}.npz": b"PK\x03\x04\x00PRIV" * 8 for i in range(12)}
        _record_traced_build(
            store,
            "w1",
            v1,
            "python3 sweep.py",
            reads=("src/app.py",),
            writes=tier_b_writes,
        )

        # Mutate src/app.py -> 0 Tier A stale, 12 Tier B stale, 0 stale tests.
        _write_via_view(v1, "src/app.py", "VAL = 2\n")

        ws1 = tmp_path / "ws-w1"
        ws1.mkdir()
        cli1 = PFCliDispatcher(ValidationRunner(store, "w1", ws1, boundary=v1))

        # `pf status` and `pf status --all` MUST NOT record any row when Tier A == 0 and stale_tests == 0.
        r_st = cli1.dispatch_request(RpcRequestFrame(argv=("status",), cwd=".", attempt_id="b1"))
        assert r_st.exit_code == 0
        assert "STALE ARTIFACTS (0):" in r_st.stdout

        r_all = cli1.dispatch_request(RpcRequestFrame(argv=("status", "--all"), cwd=".", attempt_id="b2"))
        assert r_all.exit_code == 0
        assert "STALE ARTIFACTS (12):" in r_all.stdout

        # `pf publish` and `pf sync` also record 0 rows when Tier A == 0.
        _write_via_view(v1, "src/note.txt", "note v2\n")
        assert (
            cli1.dispatch_request(
                RpcRequestFrame(argv=("publish", "src/note.txt", "-m", "note"), cwd=".", attempt_id="b3")
            ).exit_code
            == 0
        )
        _write_via_view(v2, "src/peer.txt", "peer v2\n")
        assert publish(store, "w2", "peer note", ["src/peer.txt"], boundary=v2).state == "published"
        assert cli1.dispatch_request(RpcRequestFrame(argv=("sync",), cwd=".", attempt_id="b4")).exit_code == 0

        # Zero emitted stale-notice events when Tier A == 0; automatic mutations account Tier B
        # exclusively as `ignored_not_eligible` (with stale_artifacts_count == 0).
        emitted_cnt = store.db.execute(
            "SELECT COUNT(*) FROM pf_stale_notice_events "
            "WHERE delivery_state IS NULL OR delivery_state NOT IN ('suppressed_dedup', 'ignored_not_eligible')"
        ).fetchone()[0]
        assert emitted_cnt == 0
        ignored_rows = store.db.execute(
            "SELECT cmd, attempt_id, stale_artifacts_count, stale_tests_count, delivery_state, ignored_count "
            "FROM pf_stale_notice_events ORDER BY id ASC"
        ).fetchall()
        assert [
            (r["cmd"], r["attempt_id"], int(r["stale_artifacts_count"]), int(r["stale_tests_count"]), r["delivery_state"], int(r["ignored_count"] or 0))
            for r in ignored_rows
        ] == [
            ("publish", "b3", 0, 0, "ignored_not_eligible", 12),
            ("sync", "b4", 0, 0, "ignored_not_eligible", 12),
        ]

        # Now add 1 stale test while Tier A == 0 and Tier B == 12:
        # `pf status --all` records stale_tests_count=1 and stale_artifacts_count=0 (NEVER 12!).
        s_t = rec1.begin_activity("pytest -v tests/test_app.py", ".")
        rec1.finish_activity(
            s_t,
            observation=CommandObservation(read_paths=("src/app.py", "tests/test_app.py"), exit_code=0),
            exit_code=0,
            stdout="tests/test_app.py::test_ok PASSED [100%]\n1 passed in 0.01s\n",
        )
        _write_via_view(v1, "src/app.py", "VAL = 3\n")

        r_all_t = cli1.dispatch_request(RpcRequestFrame(argv=("status", "--all"), cwd=".", attempt_id="b5"))
        assert r_all_t.exit_code == 0
        assert "STALE ARTIFACTS (12):" in r_all_t.stdout
        assert "STALE TESTS:" in r_all_t.stdout

        rows = store.db.execute(
            "SELECT cmd, attempt_id, stale_artifacts_count, stale_tests_count FROM pf_stale_notice_events "
            "WHERE delivery_state NOT IN ('suppressed_dedup', 'ignored_not_eligible')"
        ).fetchall()
        assert len(rows) == 1
        assert (rows[0]["cmd"], rows[0]["attempt_id"], int(rows[0]["stale_artifacts_count"]), int(rows[0]["stale_tests_count"])) == (
            "status",
            "b5",
            0,
            1,
        )
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Part 2: Hidden Defect #2 — Tier 1 `[derived]` conflict freshness in reconcile
# ---------------------------------------------------------------------------


def test_tier1_derived_non_overlapping_edits_auto_merge_via_normal_text_merge(tmp_path: Path) -> None:
    base_lines = [f"line {i:02d} base" for i in range(1, 21)]
    base_text = "\n".join(base_lines) + "\n"
    store = _make_store(
        tmp_path,
        {
            "pf.toml": '[derived]\ninclude = ["archive-clone"]\n',
            "archive-clone": base_text,
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")

        # w1 edits line 2 and publishes.
        w1_lines = list(base_lines)
        w1_lines[1] = "line 02 from w1"
        _write_via_view(v1, "archive-clone", "\n".join(w1_lines) + "\n")
        assert publish(store, "w1", "edit top of archive-clone", ["archive-clone"], boundary=v1).state == "published"

        # w2 edits line 18 (non-overlapping) -> sync MUST auto-merge cleanly as Tier 1 text!
        w2_lines = list(base_lines)
        w2_lines[17] = "line 18 from w2"
        _write_via_view(v2, "archive-clone", "\n".join(w2_lines) + "\n")
        res = sync(store, "w2", boundary=v2)
        assert res.state == "synced"
        assert res.conflicts == ()

        merged = store.live_content("w2", "archive-clone").decode("utf-8")
        assert "line 02 from w1" in merged
        assert "line 18 from w2" in merged
        assert "PF draft" not in merged
        tier_row = store.db.execute(
            "SELECT v.tier FROM nodes n JOIN versions v ON v.id = n.version "
            "WHERE n.session='w2' AND n.path='archive-clone'"
        ).fetchone()
        assert int(tier_row["tier"]) == int(Tier.SOURCE)
    finally:
        store.close()


def test_tier1_derived_text_conflict_attaches_and_refreshes_producer_freshness(tmp_path: Path) -> None:
    store = _make_store(
        tmp_path,
        {
            "pf.toml": '[derived]\ninclude = ["archive-clone"]\n',
            "src/repair.py": "MODE = 'base'\n",
            "archive-clone": "section_a = base\ncommon = ok\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")

        # w1 updates src/repair.py -> rebuilds Tier 1 `[derived]` archive-clone -> validates -> publishes pub #2.
        _write_via_view(v1, "src/repair.py", "MODE = 'w1_v2'\n")
        _record_traced_build(
            store,
            "w1",
            v1,
            "python3 src/repair.py --emit archive-clone --v2",
            reads=("src/repair.py",),
            writes={"archive-clone": "section_a = w1_v2\ncommon = ok\n"},
        )
        rec1 = ActivityRecorder(store, "w1", boundary=v1)
        s_v1 = rec1.begin_activity("pytest tests/test_archive.py", ".")
        rec1.finish_activity(
            s_v1,
            observation=CommandObservation(read_paths=("archive-clone",), exit_code=0),
            exit_code=0,
        )
        assert publish(store, "w1", "rebuild archive-clone v2", boundary=v1).state == "published"

        # w2 (on basis #1, src/repair.py@v1) concurrently rebuilds archive-clone with overlapping edit.
        _record_traced_build(
            store,
            "w2",
            v2,
            "python3 src/repair.py --emit archive-clone --draft",
            reads=("src/repair.py",),
            writes={"archive-clone": "section_a = w2_draft\ncommon = ok\n"},
        )

        # Verify archive-clone remained Tier 1 (`Tier.SOURCE`) on both sessions.
        for sid in ("w1", "w2"):
            row = store.db.execute(
                "SELECT v.tier FROM nodes n JOIN versions v ON v.id = n.version "
                "WHERE n.session=? AND n.path='archive-clone'",
                (sid,),
            ).fetchone()
            assert int(row["tier"]) == int(Tier.SOURCE)

        ws2 = tmp_path / "ws-w2"
        ws2.mkdir()
        cli2 = PFCliDispatcher(ValidationRunner(store, "w2", ws2, boundary=v2))

        # 1) Initial `pf sync --json`: normal 3-way text merge conflict + producer freshness metadata!
        r1 = cli2.dispatch(["sync", "--json"])
        assert r1.exit_code == 1
        p1 = json.loads(r1.stdout)
        assert len(p1["conflicts"]) == 1
        c1 = p1["conflicts"][0]
        assert c1["path"] == "archive-clone"
        assert c1["kind"] == "text"
        assert c1["is_tier2"] is False
        assert c1["marker_size"] == 7
        assert any("PF draft" in ln for ln in c1["diff"])
        assert b"<<<<<<< PF draft" in store.live_content("w2", "archive-clone")

        assert c1["ours_producer"]["cmd"] == "python3 src/repair.py --emit archive-clone --draft"
        assert c1["ours_producer"]["tier"] == int(Tier.SOURCE)
        assert c1["peer_producer"]["cmd"] == "python3 src/repair.py --emit archive-clone --v2"
        assert c1["peer_producer"]["author_label"] == "w1"
        assert c1["peer_producer"]["verification"]["status"] == "passed"
        assert c1["freshness_comparison"]["trunk_head"] == 2
        assert c1["freshness_comparison"]["ours"]["status"] == "stale"
        assert c1["freshness_comparison"]["ours"]["stale_inputs"][0]["path"] == "src/repair.py"
        assert c1["freshness_comparison"]["peer"]["status"] == "fresh"

        # 2) Re-running `pf sync --json` while pending (Place 3) preserves original pre-marker `ours_producer`!
        r2 = cli2.dispatch(["sync", "--json"])
        assert r2.exit_code == 1
        c2 = json.loads(r2.stdout)["conflicts"][0]
        assert c2["kind"] == "text"
        assert c2["ours_producer"]["cmd"] == "python3 src/repair.py --emit archive-clone --draft"
        assert c2["freshness_comparison"]["ours"]["status"] == "stale"
        assert c2["freshness_comparison"]["peer"]["status"] == "fresh"

        # 3) Trunk advances again (pub #3) while text conflict is pending (Place 2):
        #    BOTH `diff` AND producer freshness refresh to trunk #3!
        _write_via_view(v1, "src/repair.py", "MODE = 'w1_v3'\n")
        _record_traced_build(
            store,
            "w1",
            v1,
            "python3 src/repair.py --emit archive-clone --v3",
            reads=("src/repair.py",),
            writes={"archive-clone": "section_a = w1_v3\ncommon = ok\n"},
        )
        assert publish(store, "w1", "rebuild archive-clone v3", boundary=v1).state == "published"

        r3 = cli2.dispatch(["sync", "--json"])
        assert r3.exit_code == 1
        c3 = json.loads(r3.stdout)["conflicts"][0]
        assert c3["kind"] == "text"
        assert any("section_a = w1_v3" in ln for ln in c3["diff"])
        assert c3["ours_producer"]["cmd"] == "python3 src/repair.py --emit archive-clone --draft"
        assert c3["peer_producer"]["cmd"] == "python3 src/repair.py --emit archive-clone --v3"
        assert c3["freshness_comparison"]["trunk_head"] == 3
        assert c3["freshness_comparison"]["ours"]["status"] == "stale"
        assert c3["freshness_comparison"]["peer"]["status"] == "fresh"

        # 4) Adopting peer via `pf sync --theirs archive-clone` resolves cleanly even after trunk advanced.
        r4 = cli2.dispatch(["sync", "--theirs", "archive-clone"])
        assert r4.exit_code == 0, r4.stdout
        assert store.live_content("w2", "archive-clone") == b"section_a = w1_v3\ncommon = ok\n"
    finally:
        store.close()


def test_tier1_non_derived_and_negated_derived_text_conflicts_omit_freshness(tmp_path: Path) -> None:
    store = _make_store(
        tmp_path,
        {
            "pf.toml": '[derived]\ninclude = ["*.gen", "!src/manual.gen"]\n',
            "src/app.py": "VAL = 1\n",
            "src/manual.gen": "GEN = 1\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")

        _write_via_view(v1, "src/app.py", "VAL = 10\n")
        _write_via_view(v1, "src/manual.gen", "GEN = 10\n")
        assert publish(store, "w1", "w1 edits", boundary=v1).state == "published"

        _write_via_view(v2, "src/app.py", "VAL = 20\n")
        _write_via_view(v2, "src/manual.gen", "GEN = 20\n")
        res = sync(store, "w2", boundary=v2)
        assert res.state == "conflict"
        by_path = {c["path"]: c for c in res.conflicts}
        assert set(by_path) == {"src/app.py", "src/manual.gen"}
        for p in ("src/app.py", "src/manual.gen"):
            conf = by_path[p]
            assert conf["kind"] == "text"
            assert "ours_producer" not in conf
            assert "peer_producer" not in conf
            assert "freshness_comparison" not in conf
    finally:
        store.close()


def test_tier1_derived_via_host_policy_and_delete_modify_conflict(tmp_path: Path) -> None:
    store = _make_store(
        tmp_path,
        {
            "src/spec.txt": "SPEC = 1\n",
            "out/bundle.txt": "line = base\n",
            "out/removed.txt": "line = base\n",
        },
        host_toml='[derived]\ninclude = ["out/*.txt"]\n',
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")

        _write_via_view(v1, "src/spec.txt", "SPEC = 2\n")
        _record_traced_build(
            store,
            "w1",
            v1,
            "python3 gen_out.py",
            reads=("src/spec.txt",),
            writes={
                "out/bundle.txt": "line = w1\n",
                "out/removed.txt": "line = w1_updated\n",
            },
        )
        assert publish(store, "w1", "update out", boundary=v1).state == "published"

        # w2 modifies out/bundle.txt (text conflict) and deletes out/removed.txt (delete/modify conflict).
        _record_traced_build(
            store,
            "w2",
            v2,
            "python3 gen_out.py --local",
            reads=("src/spec.txt",),
            writes={"out/bundle.txt": "line = w2\n"},
        )
        v2.unlink("out/removed.txt", os.getpid())

        res = sync(store, "w2", boundary=v2)
        assert res.state == "conflict"
        by_path = {c["path"]: c for c in res.conflicts}

        bundle_c = by_path["out/bundle.txt"]
        assert bundle_c["kind"] == "text"
        assert bundle_c["ours_producer"]["cmd"] == "python3 gen_out.py --local"
        assert bundle_c["peer_producer"]["cmd"] == "python3 gen_out.py"
        assert bundle_c["freshness_comparison"]["ours"]["status"] == "stale"
        assert bundle_c["freshness_comparison"]["peer"]["status"] == "fresh"

        rem_c = by_path["out/removed.txt"]
        assert rem_c["kind"] == "delete/modify"
        assert rem_c["ours_producer"]["sha256_short"] == "none"
        assert rem_c["ours_producer"]["size"] == 0
        assert rem_c["freshness_comparison"]["ours"]["status"] == "unknown"
        assert rem_c["peer_producer"]["cmd"] == "python3 gen_out.py"
        assert rem_c["freshness_comparison"]["peer"]["status"] == "fresh"

        # Resolving the text conflict by removing markers and publishing succeeds cleanly.
        _write_via_view(v2, "out/bundle.txt", "line = resolved\n")
        pub_bundle = publish(store, "w2", "resolve bundle", ["out/bundle.txt"], boundary=v2)
        assert pub_bundle.state == "published"
    finally:
        store.close()
