"""Regression tests for TB4-R2-3.4-005 / 006 / 3.2-007 unified audit fixes.

Covers:
1. Session-scoped `_has_tracked_tests()` and `stale_tests` reporting/recording on `pf sync` & `pf publish`.
2. Built-in Tier 3 scratch routing for tool caches (`.pytest_tmp/` / `.vitest-cache/`) without
   guessing user directory names, non-CPR unpublished Tier 2 unlink tombstone suppression, and
   `pf discard` diff truncation + `rm` guidance for throwaway scratch files.
3. Display-path escaping/truncation in `pf status` (embedded newlines & 255-char filenames) and
   hiding idle-parked peer sessions from `IN-FLIGHT` without disturbing CAS GC protection.
"""

from __future__ import annotations

import json
import os
import stat
import time
from pathlib import Path

from pf_core.cli import PFCliDispatcher
from pf_core.cli_format import format_discard_text, format_display_handle, format_display_path, format_status_text
from pf_core.contracts import Tier
from pf_core.dead_ends import MAX_DEAD_END_DIFF_BYTES, discard, get_dead_end
from pf_core.policy import PolicyEngine
from pf_core.publication import publish
from pf_core.queries import FileQueries
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_core.view import View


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
    store_dir = tmp_path / "pf-state"
    store = Store.initialize(store_dir / "store.sqlite3", seed, origin="test:r2-34-006")
    return store, store_dir


def _write_file(view: View, rel: str, content: str | bytes, pid: int | None = None) -> None:
    data = content.encode("utf-8") if isinstance(content, str) else content
    eff_pid = os.getpid() if pid is None else pid
    parts = [p for p in rel.split("/")[:-1] if p]
    cur = ""
    for part in parts:
        cur = f"{cur}/{part}" if cur else part
        try:
            view.node(cur)
        except OSError:
            view.create(cur, stat.S_IFDIR | 0o755, eff_pid)
    try:
        view.node(rel)
        exists = True
    except OSError:
        exists = False
    if not exists:
        fh = view.create(rel, stat.S_IFREG | 0o644, eff_pid)
    else:
        fh = view.open(rel, os.O_WRONLY | os.O_TRUNC, eff_pid)
    if data:
        view.write(fh, data, 0, eff_pid)
    view.release(fh, eff_pid)


def _record_passing_test(store: Store, session_id: str, act_id: str, nodeid: str, test_file: str, dep_paths: list[str]) -> None:
    now_ns = time.time_ns()
    with store.transaction():
        store.db.execute(
            """
            INSERT INTO activities(act_id, session_id, cmd, cwd, exit_code, duration_ms, started_ns, ended_ns)
            VALUES(?, ?, ?, '.', 0, 120, ?, ?)
            """,
            (act_id, session_id, f"pytest {test_file}", now_ns - 120_000_000, now_ns),
        )
        store.db.execute(
            """
            INSERT INTO pf_activity_test_cases(
                act_id, framework, nodeid, status, duration_ms, message_head, file_path, test_group, test_ended_ns, file_complete
            ) VALUES(?, 'pytest', ?, 'pass', 100, NULL, ?, 'g1', ?, 1)
            """,
            (act_id, nodeid, test_file, now_ns),
        )
        for p in dep_paths:
            row = store.db.execute(
                "SELECT version FROM nodes WHERE session=? AND path=?",
                (session_id, p),
            ).fetchone()
            assert row is not None, f"missing node {p} in session {session_id}"
            store.db.execute(
                "INSERT INTO pf_test_inputs(act_id, test_group, input_path, input_version) VALUES(?, 'g1', ?, ?)",
                (act_id, p, int(row["version"])),
            )


# ---------------------------------------------------------------------------
# Issue 1: Session-scoped tracked-test hint + stale_tests on sync / publish
# ---------------------------------------------------------------------------


def test_has_tracked_tests_is_session_scoped(tmp_path: Path) -> None:
    store, _ = _make_store(tmp_path, {"src/app.py": "def run():\n    return 1\n", "tests/test_app.py": "def test_ok():\n    assert True\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        _write_file(v1, "src/app.py", "def run():\n    return 2\n")
        _write_file(v2, "src/other.py", "X = 1\n")

        _record_passing_test(store, "w1", "a1", "tests/test_app.py::test_ok", "tests/test_app.py", ["src/app.py", "tests/test_app.py"])

        r1 = ValidationRunner(store, "w1", workspace_root=tmp_path, boundary=v1).status()
        r2 = ValidationRunner(store, "w2", workspace_root=tmp_path, boundary=v2).status()

        assert r1.has_tracked_tests is True
        assert r2.has_tracked_tests is False
        assert "pf run --check" not in format_status_text(r1)
        assert "pf run --check" in format_status_text(r2)
        v1.destroy()
        v2.destroy()
    finally:
        store.close()


def test_sync_and_publish_report_and_record_stale_tests(tmp_path: Path) -> None:
    store, _ = _make_store(
        tmp_path,
        {
            "src/lib.py": "def val():\n    return 1\n",
            "src/extra.py": "Y = 1\n",
            "tests/test_lib.py": "def test_val():\n    assert True\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")

        # w2 records a passing test depending on src/lib.py@v1.
        _record_passing_test(store, "w2", "a10", "tests/test_lib.py::test_val", "tests/test_lib.py", ["src/lib.py", "tests/test_lib.py"])

        # w1 updates src/lib.py and publishes pub #2.
        _write_file(v1, "src/lib.py", "def val():\n    return 2\n")
        pub_res = publish(store, "w1", "update lib", ["src/lib.py"], boundary=v1)
        assert pub_res.state == "published"

        # w2 runs `pf sync` -> must show STALE TESTS and record stale_tests_count = 1.
        disp_w2 = PFCliDispatcher(ValidationRunner(store, "w2", workspace_root=tmp_path, boundary=v2))
        sync_resp = disp_w2.dispatch(["sync"])
        assert sync_resp.exit_code == 0
        assert "STALE TESTS (1):" in sync_resp.stdout
        assert "tests/test_lib.py::test_val" in sync_resp.stdout

        sync_evt = store.db.execute(
            "SELECT cmd, stale_artifacts_count, stale_tests_count FROM pf_stale_notice_events WHERE session_id='w2' AND cmd='sync'"
        ).fetchone()
        assert sync_evt is not None
        assert int(sync_evt["stale_tests_count"]) == 1

        # w2 modifies unrelated src/extra.py and publishes -> JSON keeps complete snapshot
        # while dedupe suppresses duplicate automatic notice; editing src/lib.py triggers new notice!
        _write_file(v2, "src/extra.py", "Y = 2\n")
        pub_json_resp = disp_w2.dispatch(["publish", "src/extra.py", "-m", "update extra", "--json"])
        assert pub_json_resp.exit_code == 0
        payload = json.loads(pub_json_resp.stdout)
        assert len(payload["stale_tests"]) == 1
        assert payload["stale_tests"][0]["nodeid"] == "tests/test_lib.py::test_val"
        assert payload["new_stale_tests"] == []
        assert payload["suppressed_stale_test_count"] == 1
        assert payload["notice_delivery_state"] == "suppressed_dedup"

        # Now mutate src/lib.py (new drift!) and publish -> emits & records stale_tests_count = 1.
        _write_file(v2, "src/lib.py", "def val():\n    return 3\n")
        pub_drift_resp = disp_w2.dispatch(["publish", "src/lib.py", "-m", "update lib again", "--json"])
        assert pub_drift_resp.exit_code == 0
        payload2 = json.loads(pub_drift_resp.stdout)
        assert len(payload2["new_stale_tests"]) == 1
        assert payload2["notice_delivery_state"] == "generated"

        pub_evt = store.db.execute(
            "SELECT cmd, stale_tests_count, delivery_state FROM pf_stale_notice_events "
            "WHERE session_id='w2' AND cmd='publish' AND delivery_state='generated'"
        ).fetchone()
        assert pub_evt is not None
        assert int(pub_evt["stale_tests_count"]) == 1

        v1.destroy()
        v2.destroy()
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Issue 2: Tier 3 scratch dirs, non-CPR unlink tombstone suppression, discard cleanup
# ---------------------------------------------------------------------------


def test_builtin_tier3_ignores_tool_caches_without_guessing_user_dirs(tmp_path: Path) -> None:
    engine = PolicyEngine()
    for path in (
        ".pytest_tmp/a.txt",
        ".vitest-cache/cache.json",
    ):
        assert engine.classify_path(path).tier == Tier.SCRATCH, f"{path} should be Tier 3 SCRATCH"

    # Normal source/test and user-named directories remain tracked (no heuristic directory guessing).
    for path in (
        "src/app.py",
        "tests/difftest.py",
        "src/_run/runner.py",
        "tests/_run/ref/out.bin",
    ):
        assert engine.classify_path(path).tier != Tier.SCRATCH, f"{path} must not be heuristically ignored"

    # Verify zero SQLite version rows created when churning files inside built-in tool caches.
    store, _ = _make_store(tmp_path, {"src/app.py": "x = 1\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        before = int(store.db.execute("SELECT COUNT(*) FROM versions").fetchone()[0])
        for i in range(5):
            _write_file(v1, ".pytest_tmp/ref/out.bin", f"payload-{i}".encode())
            v1.unlink(".pytest_tmp/ref/out.bin", os.getpid())
        after = int(store.db.execute("SELECT COUNT(*) FROM versions").fetchone()[0])
        assert after == before
        assert store.drafts("w1") == []
        v1.destroy()
    finally:
        store.close()


def test_non_cpr_unlink_unpublished_tier2_skips_tombstone_version(tmp_path: Path) -> None:
    store, _ = _make_store(tmp_path, {"tracked.bin": b"\x00\x01\x02"})
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        pid = os.getpid()

        # Unpublished Tier 2 binary artifact deleted outside CPR skips redundant tombstone version.
        _write_file(v1, "ephemeral_probe.bin", b"\x00\x01\x02\x03", pid=pid)
        v1.unlink("ephemeral_probe.bin", pid)
        tombstones = int(
            store.db.execute("SELECT COUNT(*) FROM versions WHERE path='ephemeral_probe.bin' AND mode=0").fetchone()[0]
        )
        assert tombstones == 0
        assert store.drafts("w1") == []

        # Deleting a trunk-tracked file still records a tombstone version & draft change.
        v1.unlink("tracked.bin", pid)
        tracked_tombstones = int(
            store.db.execute("SELECT COUNT(*) FROM versions WHERE path='tracked.bin' AND mode=0").fetchone()[0]
        )
        assert tracked_tombstones == 1
        assert [d["path"] for d in store.drafts("w1")] == ["tracked.bin"]
        v1.destroy()
    finally:
        store.close()


def test_discard_caps_huge_diff_blob_and_guides_rm_for_scratch(tmp_path: Path) -> None:
    store, _ = _make_store(tmp_path, {"solve.py": "def f():\n    return 1\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")

        # Bulk-discarding huge unpublished scratch files stays query-only, caps diff blob size, and hints `rm`.
        big_payload = ("line of probe output\n") * 20000  # ~420 KiB > 256 KiB cap
        _write_file(v1, "cli-probes/big.txt", big_payload)
        res_clean = discard(store, "w1", ["cli-probes"], note="", boundary=v1)
        assert res_clean.discarded is True
        assert res_clean.record is not None
        assert res_clean.record.eligible_for_passive_notice is False
        detail = get_dead_end(store, res_clean.record.dead_end_id)
        assert len(detail.diff_text.encode("utf-8")) <= MAX_DEAD_END_DIFF_BYTES + 256
        assert "diff truncated" in detail.diff_text
        clean_txt = format_discard_text(res_clean)
        assert "prefer `rm`" in clean_txt

        # Explicit -m discard still records full passive-reminder dead-end.
        _write_file(v1, "exp.py", "def bad():\n    pass\n")
        res_noted = discard(store, "w1", ["exp.py"], note="Unstable prototype", boundary=v1)
        assert res_noted.discarded is True
        assert res_noted.record is not None
        assert res_noted.record.eligible_for_passive_notice is True

        v1.destroy()
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Issue 3: Path display escaping/truncation + hiding idle-parked peers from IN-FLIGHT
# ---------------------------------------------------------------------------


def test_status_escapes_newlines_and_truncates_pathological_filenames(tmp_path: Path) -> None:
    long_name = "f" * 255
    nl_path = "cli-probes/bad\npath/file.txt"
    assert "\\n" in format_display_path(nl_path)
    assert "\n" not in format_display_path(nl_path)
    trunc = format_display_path(long_name)
    assert len(trunc) <= 120
    assert "..." in trunc
    assert format_display_handle(f"{long_name}@v3").endswith("@v3")

    store, _ = _make_store(tmp_path, {"src/app.py": "x = 1\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w3", worker_id="w3")
        v1 = View(store, "w1")
        v3 = View(store, "w3")

        _write_file(v1, nl_path, "hi\n")
        _write_file(v3, long_name, "junk")

        disp_w1 = PFCliDispatcher(ValidationRunner(store, "w1", workspace_root=tmp_path, boundary=v1))
        txt = disp_w1.dispatch(["status"]).stdout
        # Every line inside DRAFTS / IN-FLIGHT must stay single-line and bounded.
        assert "cli-probes/bad\\npath/file.txt@~1" in txt
        assert long_name not in txt
        assert "w3 creating " in txt
        for line in txt.splitlines():
            if line.strip().startswith("w3 creating "):
                assert len(line) < 160
                assert "..." in line

        # JSON payload keeps lossless raw paths.
        j = json.loads(disp_w1.dispatch(["status", "--json"]).stdout)
        assert any(d["path"] == nl_path for d in j["drafts"])
        assert any(p["path"] == long_name for p in j["in_flight_peers"])

        v1.destroy()
        v3.destroy()
    finally:
        store.close()


def test_idle_parked_session_hidden_from_in_flight_peers_and_restored_on_wake(tmp_path: Path) -> None:
    store, _ = _make_store(tmp_path, {"src/app.py": "x = 1\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w3", worker_id="w3")
        v3 = View(store, "w3")
        _write_file(v3, "scratch_junk", "temp")
        _write_file(v3, "artifact.bin", b"\x00\x01\x02\x03")

        q1 = FileQueries(store, "w1")
        assert [p.path for p in q1.in_flight_peers()] == ["scratch_junk"]

        # Parking w3 hides its drafts from IN-FLIGHT while keeping sessions.status='active' for CAS GC safety!
        store.set_session_idle("w3", True)
        assert store.session_status("w3") == "active"
        assert q1.in_flight_peers() == []
        store.gc_cas()
        assert store.live_content("w3", "artifact.bin") == b"\x00\x01\x02\x03"

        # Waking w3 restores IN-FLIGHT visibility immediately.
        store.set_session_idle("w3", False)
        assert [p.path for p in q1.in_flight_peers()] == ["scratch_junk"]

        v3.destroy()
    finally:
        store.close()
