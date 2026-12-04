"""Tests for WP1: staleness command eligibility contract and `pf_sync_events` source of truth."""

from __future__ import annotations

import os
import sqlite3
import stat
from pathlib import Path

import pytest

from pf_core.activity import ActivityRecorder, get_activity
from pf_core.contracts import STORE_REQUIRED_TABLES, Tier
from pf_core.observer import CommandObservation
from pf_core.plugin_api import TestCaseOutcome, TestCaseStatus, TestParseResult
from pf_core.publication import publish, sync
from pf_core.queries import parse_shell_command
from pf_core.staleness import StalenessEngine, _ActivityInfo, _is_staleness_eligible_command
from pf_core.store import Store
from pf_core.view import View

OFFLINE_PF003_DB = Path("/home/feiyang/codes/provenancefs/runs/TB4-R1-4.1-PF-003/pf-state/store.sqlite3")


def _make_seed(tmp_path: Path) -> Path:
    seed = tmp_path / "seed"
    (seed / "submission").mkdir(parents=True)
    (seed / "tools").mkdir(parents=True)
    (seed / "lib").mkdir(parents=True)
    (seed / "results").mkdir(parents=True)
    (seed / "submission" / "solve.py").write_text("VALUE = 1\n", encoding="utf-8")
    (seed / "tools" / "check.py").write_text("print('ok')\n", encoding="utf-8")
    (seed / "lib" / "kin.py").write_text("def fk(): return 1\n", encoding="utf-8")
    (seed / "lib" / "kin_selftest.py").write_text("import kin\n", encoding="utf-8")
    (seed / "configs").mkdir(parents=True)
    (seed / "configs" / "visible.json").write_text("{}\n", encoding="utf-8")
    return seed


def _write_via_view(view: View, relpath: str, payload: bytes, *, mode: int = 0o644) -> None:
    try:
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, pid=100)
    except OSError:
        fh = view.create(relpath, stat.S_IFREG | mode, pid=100)
    view.write(fh, payload, 0, pid=100)
    view.flush(fh, pid=100)
    view.release(fh, pid=100)


def _fake_act(
    cmd: str,
    *,
    act_id: str = "a1",
    reads: dict[str, tuple[int, int, Tier]] | None = None,
    writes: dict[str, tuple[int, int, Tier]] | None = None,
    test_cases: list[TestCaseOutcome] | None = None,
) -> _ActivityInfo:
    return _ActivityInfo(
        act_id=act_id,
        session_id="w1",
        cmd=cmd,
        cwd=".",
        exit_code=0,
        duration_ms=10,
        started_ns=1,
        ended_ns=2,
        rowid=1,
        reads=reads if reads is not None else {"submission/solve.py": (1, 1, Tier.SOURCE)},
        writes=writes if writes is not None else {},
        test_framework="pytest" if test_cases else None,
        test_cases=test_cases if test_cases is not None else [],
    )


# ---------------------------------------------------------------------------
# Rule 1: Strong keep (Tier-2 artifact producers & parsed test cases)
# ---------------------------------------------------------------------------


def test_rule1_keeps_clean_producers_and_tests_while_excluding_heredoc_inline_and_source_edits() -> None:
    # Clean repeatable Tier-2 artifact producers stay eligible even with `mv`/`tee`.
    for cmd in (
        "python3 submission/solve.py",
        "gcc -O2 -o solver.tmp solver.c && mv solver.tmp solver",
        "python3 submission/solve.py 2>&1 | tee run.log",
    ):
        clean_prod = _fake_act(
            cmd,
            act_id="a9",
            reads={"submission/solve.py": (1, 1, Tier.SOURCE)},
            writes={"results/walk.npz": (3, 1, Tier.ARTIFACT)},
        )
        assert _is_staleness_eligible_command(clean_prod, {"a9"}) is True

    # Orthogonality with STALE ARTIFACTS: one-off heredoc / inline `-c` / `sed -i` / `cat >>`
    # / in-place Tier-1 RMW scripts are excluded from STALE COMMANDS even when they produced
    # a Tier-2 artifact (the artifact itself stays tracked in STALE ARTIFACTS).
    for cmd in (
        "python3 - <<'EOF'\n# don't crash\nbuild()\nEOF",
        "python3 -c 'build_and_patch()'",
        "sed -i 's/1/2/' submission/solve.py && build",
        "cat >> submission/solve.py <<'PYEOF'\nx = 1\nPYEOF\npython3 sweep.py",
    ):
        act = _fake_act(
            cmd,
            act_id="a10",
            reads={"submission/solve.py": (1, 1, Tier.SOURCE)},
            writes={
                "submission/solve.py": (2, 2, Tier.SOURCE),
                "results/walk.npz": (3, 1, Tier.ARTIFACT),
            },
        )
        assert _is_staleness_eligible_command(act, {"a10"}) is False

    # Activity with parsed test cases (without heredoc or Tier-1 RMW) stays eligible.
    tc = [TestCaseOutcome(nodeid="tests/test_a.py::test_one", status=TestCaseStatus.PASS)]
    act_tc = _fake_act("python3 -c 'import pytest; pytest.main()'", act_id="a11", test_cases=tc)
    assert _is_staleness_eligible_command(act_tc, set()) is True


# ---------------------------------------------------------------------------
# Rule 2: Exclude in-place Tier-1 RMW & explicit shell mutators; keep reports
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cmd",
    [
        "sed -i 's/1/2/' submission/solve.py",
        "sed -i.bak 's/1/2/' submission/solve.py",
        "sed -Ei 's/1/2/' submission/solve.py",
        "sed --in-place 's/1/2/' submission/solve.py",
        "sed --in-place=.bak 's/1/2/' submission/solve.py",
        "cd /app && sed -i 's/a/b/' tools/check.py && python tools/check.py",
        "perl -i -pe 's/1/2/' submission/solve.py",
        "perl -i.bak scripts/patch.pl submission/solve.py",
        "mv submission/solve.py submission/solve2.py",
        "cp submission/solve.py submission/copy.py",
        "cat submission/solve.py > submission/copy.py",
        "cat submission/solve.py >> submission/copy.py",
        "python3 tools/check.py | tee check.log",
    ],
)
def test_rule2_excludes_explicit_mutators_without_tier2(cmd: str) -> None:
    act = _fake_act(cmd)
    assert _is_staleness_eligible_command(act, set()) is False


def test_rule2_excludes_tier1_rmw_but_keeps_separate_tier1_outputs() -> None:
    # Read-modify-write of the same Tier-1 source file is excluded.
    rmw = _fake_act(
        "python3 tools/patcher.py tools/check.py",
        reads={"tools/check.py": (1, 1, Tier.SOURCE)},
        writes={"tools/check.py": (2, 2, Tier.SOURCE)},
    )
    assert _is_staleness_eligible_command(rmw, set()) is False

    # Repeatable validation writing a SEPARATE Tier-1 report file is kept.
    report_cmd = _fake_act(
        "python tools/check.py > report.json",
        reads={"tools/check.py": (1, 1, Tier.SOURCE)},
        writes={"report.json": (5, 1, Tier.SOURCE)},
    )
    assert _is_staleness_eligible_command(report_cmd, set()) is True

    # `touch lib/__init__.py && python lib/kin_selftest.py` (separate Tier-1 write) is kept.
    selftest = _fake_act(
        "cd /app && touch lib/__init__.py && python lib/kin_selftest.py",
        reads={
            "lib/kin.py": (1, 1, Tier.SOURCE),
            "lib/kin_selftest.py": (2, 1, Tier.SOURCE),
        },
        writes={"lib/__init__.py": (3, 1, Tier.SOURCE)},
    )
    assert _is_staleness_eligible_command(selftest, set()) is True


# ---------------------------------------------------------------------------
# Rule 3: Exclude pure control-plane & read-only inspection commands
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cmd",
    [
        "pf status",
        "pf diff submission/solve.py",
        "pf log submission/solve.py --dead-ends",
        "pf sync 2>&1 | tail -3",
        "pf show a1",
        "board list",
        "cd /app && board list 2>&1 | head -50; echo '---'; which board pf",
        "git status",
        "git diff HEAD",
        "git log -n 5",
        "git -C /app show HEAD:submission/solve.py",
        "git branch -a",
        "git grep VALUE",
        "cd /app && ls -la",
        "cat submission/solve.py",
        "head -n 20 submission/solve.py",
        "tail -20 submission/solve.py",
        "sed -n '1,60p' submission/solve.py",
        "grep -n VALUE submission/solve.py | head -20",
        "rg VALUE submission/solve.py",
        "find . -name '*.py'",
        "wc -l submission/solve.py",
        "stat submission/solve.py",
        "file submission/solve.py",
        "pwd && env && nproc && free -h",
        "echo hi && printf '%s\\n' ok",
        "cd /app && ls -la configs && for f in configs/*; do echo \"=== $f\"; cat \"$f\"; done",
    ],
)
def test_rule3_excludes_pure_control_plane_and_readonly_commands(cmd: str) -> None:
    act = _fake_act(cmd)
    assert _is_staleness_eligible_command(act, set()) is False


@pytest.mark.parametrize(
    "cmd",
    [
        "pf run -- pytest",
        "pf run python3 tools/check.py",
        "cd /app && python tools/check.py --config configs/visible.json --dir /tmp/t1/results 2>&1 | tail -80",
        "find . -name '*.py' -exec python3 tools/check.py {} \\;",
        "pytest tests/test_unit.py",
        "make test",
        "cargo test",
    ],
)
def test_rule3_keeps_real_validation_and_pf_run_commands(cmd: str) -> None:
    act = _fake_act(cmd)
    assert _is_staleness_eligible_command(act, set()) is True


# ---------------------------------------------------------------------------
# Rule 4: Exclude one-off anonymous inline scripts (heredoc / here-string / -c / -e)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cmd",
    [
        "cd /app && python - <<'EOF'\nimport sys\n# don't break shlex\nprint(1)\nEOF",
        "python3 <<-EOF\n\tprint(1)\n\tEOF",
        "python3 - <<<'print(1)'",
        "python -c 'print(1)'",
        "python3 -u -c 'import solve'",
        "python3 -uc 'print(1)'",
        "sh -c 'python3 tools/check.py'",
        "bash -lc 'python3 tools/check.py'",
        "bash -eu -c 'echo ok'",
        "node -e 'console.log(1)'",
        "node --eval 'console.log(1)'",
        "perl -e 'print 1'",
        "ruby -e 'puts 1'",
    ],
)
def test_rule4_excludes_heredoc_herestring_and_inline_interpreters(cmd: str) -> None:
    act = _fake_act(cmd)
    assert _is_staleness_eligible_command(act, set()) is False


@pytest.mark.parametrize(
    "cmd",
    [
        "python3 tools/check.py -c configs/visible.json",
        "python3 -m pytest -c pytest.ini",
        "python3 tools/check.py --sep '<<'",
        "bash scripts/verify.sh -c cfg",
        "node scripts/verify.js -e prod",
        "perl scripts/verify.pl -e arg",
        "ruby scripts/verify.rb -e arg",
    ],
)
def test_rule4_does_not_false_positive_on_script_flags_or_quoted_heredoc_tokens(cmd: str) -> None:
    act = _fake_act(cmd)
    assert _is_staleness_eligible_command(act, set()) is True


def test_parse_shell_command_handles_unmatched_quotes_inside_heredoc() -> None:
    cmd = "cd /app/lib && python - <<'EOF'\n# it's an apostrophe\ns = '''triple\nEOF\npython tools/check.py"
    parsed = parse_shell_command(cmd)
    assert parsed.parse_error is False
    assert parsed.has_heredoc is True
    assert [seg.cmd_name for seg in parsed.segments] == ["cd", "python", "python"]


# ---------------------------------------------------------------------------
# End-to-end StalenessEngine integration (`analyze` + `impact` + lossless DB)
# ---------------------------------------------------------------------------


def test_staleness_engine_filters_stale_and_fresh_commands_while_preserving_db(tmp_path: Path) -> None:
    seed = _make_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        recorder = ActivityRecorder(store, "w1", boundary=view)
        engine = StalenessEngine(store, "w1")

        # a1: read-only inspection (`cat`) -> excluded from both fresh & stale commands
        s1 = recorder.begin_activity("cat submission/solve.py", ".")
        recorder.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("submission/solve.py",), exit_code=0),
        )

        # a2: heredoc one-off script -> excluded
        s2 = recorder.begin_activity("python3 - <<'EOF'\nimport solve\nEOF", ".")
        recorder.finish_activity(
            s2,
            observation=CommandObservation(read_paths=("submission/solve.py",), exit_code=0),
        )

        # a3: repeatable validation writing a separate Tier-1 report -> KEPT
        s3 = recorder.begin_activity("python3 tools/check.py > report.json", ".")
        _write_via_view(view, "report.json", b'{"ok": true}\n')
        recorder.finish_activity(
            s3,
            observation=CommandObservation(
                read_paths=("submission/solve.py", "tools/check.py"),
                write_paths=("report.json",),
                exit_code=0,
            ),
        )

        # a4: inline script WITH parsed test cases -> KEPT by Rule 1
        s4 = recorder.begin_activity("python3 -c 'run_tests()'", ".")
        recorder.finish_activity(
            s4,
            observation=CommandObservation(read_paths=("submission/solve.py",), exit_code=0),
        )
        store.record_activity_test_cases(
            "a4",
            TestParseResult(
                act_id="a4",
                framework="pytest",
                cases=(TestCaseOutcome(nodeid="tests/test_s.py::test_ok", status=TestCaseStatus.PASS),),
            ),
        )

        # Fresh `impact` only reports eligible commands (a3, a4), never a1/a2.
        imp_fresh = engine.impact(["submission/solve.py"])
        assert [c.act_id for c in imp_fresh.fresh_commands] == ["a3", "a4"]

        # Mutate submission/solve.py via in-place `sed -i` (a5) -> a5 itself excluded by Rule 2,
        # while a3 and a4 become stale.
        s5 = recorder.begin_activity("sed -i 's/1/2/' submission/solve.py", ".")
        _write_via_view(view, "submission/solve.py", b"VALUE = 2\n")
        recorder.finish_activity(
            s5,
            observation=CommandObservation(
                read_paths=("submission/solve.py",),
                write_paths=("submission/solve.py",),
                exit_code=0,
            ),
        )

        rep = engine.analyze()
        assert [c.act_id for c in rep.stale_commands] == ["a3", "a4"]

        imp_stale = engine.impact(["submission/solve.py"])
        assert [c.act_id for c in imp_stale.stale_commands] == ["a3", "a4"]
        assert imp_stale.fresh_commands == ()

        # Underlying activities & read/write edges stay lossless for `pf show aN`.
        for aid in ("a1", "a2", "a5"):
            rec = get_activity(store, aid)
            assert rec is not None
            assert any(r.path == "submission/solve.py" for r in rec.reads)


# ---------------------------------------------------------------------------
# Requirement 2: `pf_sync_events` source of truth in `store.sqlite3`
# ---------------------------------------------------------------------------


def test_pf_sync_events_lifecycle_noop_synced_merged_conflict_and_migration(tmp_path: Path) -> None:
    # Backward compatibility with swe-milestone-watch: STORE_REQUIRED_TABLES must NOT require pf_sync_events.
    assert "pf_sync_events" not in STORE_REQUIRED_TABLES

    seed = _make_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        # Verify schema + index exist immediately after initialize.
        cols = {row["name"] for row in store.db.execute("PRAGMA table_info(pf_sync_events)").fetchall()}
        assert cols == {
            "id",
            "session_id",
            "from_basis",
            "to_basis",
            "pulled_count",
            "merged_count",
            "conflict_count",
            "state",
            "created_at",
        }
        indexes = {row["name"] for row in store.db.execute("PRAGMA index_list(pf_sync_events)").fetchall()}
        assert "pf_sync_events_session" in indexes

        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")

        # 1. No-op sync when already at trunk head with no pulls/merges.
        res_noop = sync(store, "w2", boundary=v2)
        assert res_noop.state == "synced"
        rows = store.db.execute("SELECT * FROM pf_sync_events ORDER BY id ASC").fetchall()
        assert len(rows) == 1
        assert dict(rows[0])["session_id"] == "w2"
        assert rows[0]["from_basis"] == 1
        assert rows[0]["to_basis"] == 1
        assert (rows[0]["pulled_count"], rows[0]["merged_count"], rows[0]["conflict_count"]) == (0, 0, 0)
        assert rows[0]["state"] == "noop"
        assert rows[0]["created_at"].endswith("Z")

        # 2. Clean pull sync (`synced`, pulled_count=1).
        _write_via_view(v1, "submission/solve.py", b"LINE1\nLINE2\nLINE3\nLINE4\nLINE5\n")
        pub2 = publish(store, "w1", "w1 initial multi-line solve", boundary=v1)
        assert pub2.state == "published" and pub2.publication == 2

        res_pull = sync(store, "w2", boundary=v2)
        assert res_pull.state == "synced"
        assert len(res_pull.pulled) == 1
        r2 = store.db.execute("SELECT * FROM pf_sync_events ORDER BY id DESC LIMIT 1").fetchone()
        assert r2 is not None
        assert (r2["session_id"], r2["from_basis"], r2["to_basis"]) == ("w2", 1, 2)
        assert (r2["pulled_count"], r2["merged_count"], r2["conflict_count"]) == (1, 0, 0)
        assert r2["state"] == "synced"

        # 3. Clean 3-way merge sync (`synced`, merged_count=1).
        _write_via_view(v1, "submission/solve.py", b"LINE1_W1\nLINE2\nLINE3\nLINE4\nLINE5\n")
        pub3 = publish(store, "w1", "w1 top edit", boundary=v1)
        assert pub3.state == "published" and pub3.publication == 3
        _write_via_view(v2, "submission/solve.py", b"LINE1\nLINE2\nLINE3\nLINE4\nLINE5_W2\n")

        res_merge = sync(store, "w2", boundary=v2)
        assert res_merge.state == "synced"
        assert len(res_merge.merged) == 1
        r3 = store.db.execute("SELECT * FROM pf_sync_events ORDER BY id DESC LIMIT 1").fetchone()
        assert r3 is not None
        assert (r3["session_id"], r3["from_basis"], r3["to_basis"]) == ("w2", 2, 3)
        assert (r3["pulled_count"], r3["merged_count"], r3["conflict_count"]) == (0, 1, 0)
        assert r3["state"] == "synced"

        # 4. Conflicting sync (`conflict`, conflict_count=1).
        _write_via_view(v1, "tools/check.py", b"print('w1')\n")
        pub4 = publish(store, "w1", "w1 check", boundary=v1)
        assert pub4.state == "published" and pub4.publication == 4
        _write_via_view(v2, "tools/check.py", b"print('w2')\n")

        res_conf = sync(store, "w2", boundary=v2)
        assert res_conf.state == "conflict"
        assert len(res_conf.conflicts) == 1
        r4 = store.db.execute("SELECT * FROM pf_sync_events ORDER BY id DESC LIMIT 1").fetchone()
        assert r4 is not None
        assert (r4["session_id"], r4["from_basis"], r4["to_basis"]) == ("w2", 3, 4)
        assert r4["conflict_count"] == 1
        assert r4["state"] == "conflict"

        # CHECK constraint rejects invalid state values.
        with pytest.raises(sqlite3.IntegrityError):
            store.db.execute(
                """
                INSERT INTO pf_sync_events(session_id, from_basis, to_basis, state, created_at)
                VALUES('w2', 1, 1, 'invalid', '2026-12-04T00:00:00Z')
                """
            )

    # 5. Simulate an older v2 store without `pf_sync_events`: reopening writable creates it safely.
    raw = sqlite3.connect(db_path)
    raw.execute("DROP TABLE pf_sync_events")
    raw.commit()
    raw.close()

    with Store(db_path) as reopened:
        row = reopened.db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='pf_sync_events'"
        ).fetchone()
        assert row is not None
        res_after = sync(reopened, "w1")
        assert res_after.state == "synced"
        cnt = reopened.db.execute("SELECT COUNT(*) FROM pf_sync_events WHERE session_id='w1'").fetchone()[0]
        assert cnt == 1


# ---------------------------------------------------------------------------
# Offline read-only replay regression on TB4-R1-4.1-PF-003
# ---------------------------------------------------------------------------


def test_offline_replay_tb4_r1_4_1_pf_003_staleness() -> None:
    if not OFFLINE_PF003_DB.is_file():
        pytest.skip(f"offline fixture missing: {OFFLINE_PF003_DB}")

    with Store(OFFLINE_PF003_DB, read_only=True) as store:
        rep_w1 = StalenessEngine(store, "w1").analyze()
        assert len(rep_w1.stale_commands) == 0

        rep_w3 = StalenessEngine(store, "w3").analyze()
        assert [c.act_id for c in rep_w3.stale_commands] == ["a31", "a35", "a50"]

        # Underlying activities remain lossless even when filtered from STALE COMMANDS.
        a62 = get_activity(store, "a62")
        assert a62 is not None and a62.reads
        a39 = get_activity(store, "a39")
        assert a39 is not None and a39.reads and a39.writes
