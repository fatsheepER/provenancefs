"""Regression tests for R4 canonical command-key dedup and superseded Tier-2 producer suppression.

Covers:
1. `normalize_command_key`:
   - Strips strictly non-semantic display/timing wrappers (`time`, `time -p`, `time --`,
     `2>&1`, `|&`, trailing pure display-only `| tail`, `| head`, `| cat` including chained
     `| head | tail | cat`, and leading no-op `cd <norm_cwd> &&`).
   - Preserves semantic pipes (`| grep`, `| awk`, `| sed`, `| tee`), file output redirections
     (`>`, `>>`, `| tail -5 > out.log`), file-reading/following paging args (`| cat other.txt`,
     `| tail -f`), quoted strings, heredocs, and malformed shell syntax.
2. Command deduplication in `StalenessEngine`:
   - Repeated runs differing only in display/timing wrappers (`| tail -5` vs `| tail -10`
     vs `time ...`) collapse into a single latest command entry while keeping `activities.cmd`
     lossless in SQLite and output.
3. Superseded Tier-2 artifact producer suppression:
   - Pure Tier-2 producer activities whose artifacts have ALL been freshly rebuilt by a newer
     producer (including a heredoc-combined command excluded from `STALE COMMANDS`) are
     suppressed from both `STALE COMMANDS` and `impact().fresh_commands`.
   - Re-emerges if a rebuilt artifact later becomes stale or is deleted.
   - Preserved when any produced artifact is still stale/at-act-version/deleted, when a
     separate Tier-1 output remains at the activity's version, when the activity has parsed
     test cases, or when the activity ran a compound/post-write verification step (`gen && verify`).
4. Read-only temp-copy replay verification on `TB4-R1-4.1-PF-006` and `TB4-R1-4.1-PF-005`.
"""

from __future__ import annotations

import os
import shutil
import stat
from pathlib import Path

import pytest

from pf_core.activity import ActivityRecorder, get_activity
from pf_core.contracts import AccessMode, TraceEventFrame, TraceEventKind
from pf_core.observer import CommandObservation
from pf_core.plugin_api import TestCaseOutcome, TestCaseStatus, TestParseResult
from pf_core.staleness import StalenessEngine, normalize_command_key
from pf_core.store import Store
from pf_core.view import View

OFFLINE_PF006_STATE = Path("/home/feiyang/codes/provenancefs/runs/TB4-R1-4.1-PF-006/pf-state")
OFFLINE_PF005_STATE = Path("/home/feiyang/codes/provenancefs/runs/TB4-R1-4.1-PF-005/pf-state")


def _make_seed(tmp_path: Path) -> Path:
    seed = tmp_path / "seed"
    (seed / "submission").mkdir(parents=True)
    (seed / "tools").mkdir(parents=True)
    (seed / "configs").mkdir(parents=True)
    (seed / "results").mkdir(parents=True)
    (seed / "submission" / "jump_gen.py").write_text("JUMP = 1\n", encoding="utf-8")
    (seed / "submission" / "verify_local.py").write_text("VERIFY = 1\n", encoding="utf-8")
    (seed / "tools" / "check_traj.py").write_text("CHECK = 1\n", encoding="utf-8")
    (seed / "configs" / "visible.json").write_text('{"v": 1}\n', encoding="utf-8")
    return seed


def _write_via_view(view: View, relpath: str, payload: bytes, *, mode: int = 0o644) -> None:
    try:
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, pid=100)
    except OSError:
        fh = view.create(relpath, stat.S_IFREG | mode, pid=100)
    view.write(fh, payload, 0, pid=100)
    view.flush(fh, pid=100)
    view.release(fh, pid=100)


# ---------------------------------------------------------------------------
# 1. Canonical command-key normalization (`normalize_command_key`)
# ---------------------------------------------------------------------------


def test_normalize_command_key_strips_display_and_timing_wrappers() -> None:
    expected = ("cd /app && python submission/jump_gen.py configs/visible.json results", ".")

    variants = [
        "cd /app && python submission/jump_gen.py configs/visible.json results",
        "cd /app && python submission/jump_gen.py configs/visible.json results 2>&1 | tail -5",
        "cd /app && time python submission/jump_gen.py configs/visible.json results 2>&1 | tail -10",
        "cd /app && time -p python submission/jump_gen.py configs/visible.json results 2>& 1|tail -12",
        "cd /app && time -- python submission/jump_gen.py configs/visible.json results |& tail -n +2",
        "cd /app && python submission/jump_gen.py configs/visible.json results 2>&1 | head -n 50 | tail -20 | cat -n",
        "cd /app && time python submission/jump_gen.py configs/visible.json results | head -30 | cat -",
        "cd /app && python submission/jump_gen.py configs/visible.json results 2>&1",
    ]
    for raw in variants:
        assert normalize_command_key(raw, ".") == expected, f"failed on {raw!r}"

    # Compound `&&` pipelines each strip their own display/timing wrappers cleanly.
    a60_v1 = (
        "cd /app && time python submission/jump_gen.py configs/visible.json results 2>&1 | tail -5 && "
        "python submission/verify_local.py --config configs/visible.json --dir results --file jump 2>&1|tail -35"
    )
    a60_v2 = (
        "cd /app && python submission/jump_gen.py configs/visible.json results 2>&1 | tail -10 && "
        "time python submission/verify_local.py --config configs/visible.json --dir results --file jump 2>&1 | tail -40"
    )
    assert normalize_command_key(a60_v1, ".") == normalize_command_key(a60_v2, ".")
    assert normalize_command_key(a60_v1, ".") == (
        "cd /app && python submission/jump_gen.py configs/visible.json results && "
        "python submission/verify_local.py --config configs/visible.json --dir results --file jump",
        ".",
    )

    # Leading no-op `cd <dir> &&` stripped ONLY when `<dir>` matches normalized `cwd`.
    assert normalize_command_key("cd . && python solve.py", ".") == ("python solve.py", ".")
    assert normalize_command_key("cd /app && time python solve.py | tail -5", "/app") == ("python solve.py", "/app")
    assert normalize_command_key("cd /tmp && python solve.py", "/app") == ("cd /tmp && python solve.py", "/app")
    assert normalize_command_key("cd /app && python solve.py", ".") == ("cd /app && python solve.py", ".")


def test_normalize_command_key_preserves_semantic_pipes_redirs_quotes_and_heredocs() -> None:
    # Filtering pipes (`grep`, `awk`, `sed`) and `tee` are NEVER stripped.
    assert normalize_command_key("python gen.py | grep PASS", ".") == ("python gen.py | grep PASS", ".")
    assert normalize_command_key("python gen.py | grep PASS | tail -5", ".") == ("python gen.py | grep PASS", ".")
    assert normalize_command_key("python gen.py | head -20 | grep PASS", ".") == (
        "python gen.py | head -20 | grep PASS",
        ".",
    )
    assert normalize_command_key("python gen.py | awk '{print $1}'", ".") == ("python gen.py | awk '{print $1}'", ".")
    assert normalize_command_key("python gen.py | sed 's/a/b/'", ".") == ("python gen.py | sed 's/a/b/'", ".")
    assert normalize_command_key("python gen.py 2>&1 | tee out.log", ".") == ("python gen.py | tee out.log", ".")

    # Output redirections (`>`, `>>`) on the command or on trailing `tail`/`head`/`cat` MUST stay intact.
    assert normalize_command_key("python gen.py > results/out.log", ".") == ("python gen.py > results/out.log", ".")
    assert normalize_command_key("python gen.py >> results/out.log", ".") == ("python gen.py >> results/out.log", ".")
    assert normalize_command_key("python gen.py | tail -n 5 > results/out.npz", ".") == (
        "python gen.py | tail -n 5 > results/out.npz",
        ".",
    )
    assert normalize_command_key("python gen.py | head -20 >> summary.txt", ".") == (
        "python gen.py | head -20 >> summary.txt",
        ".",
    )
    assert normalize_command_key("python gen.py | cat > out.txt", ".") == ("python gen.py | cat > out.txt", ".")

    # Paging commands with file operands or `-f` follow mode are NOT pure stdin display wrappers.
    assert normalize_command_key("python gen.py | cat extra.txt", ".") == ("python gen.py | cat extra.txt", ".")
    assert normalize_command_key("python gen.py | tail -f server.log", ".") == (
        "python gen.py | tail -f server.log",
        ".",
    )
    assert normalize_command_key("python gen.py | head -5 other.txt", ".") == (
        "python gen.py | head -5 other.txt",
        ".",
    )

    # Quoted strings containing `time`, `2>&1`, `| tail -5` are NEVER mangled.
    assert normalize_command_key("python gen.py --msg '2>&1 | tail -5'", ".") == (
        "python gen.py --msg '2>&1 | tail -5'",
        ".",
    )
    assert normalize_command_key('python gen.py --msg "time foo | head -5"', ".") == (
        'python gen.py --msg "time foo | head -5"',
        ".",
    )
    # Non-adjacent `2` before `>&1` is an argument, NOT fd 2!
    assert normalize_command_key("echo 2 >&1", ".") == ("echo 2 >& 1", ".")
    # Bare `time` with no following command is preserved.
    assert normalize_command_key("time", ".") == ("time", ".")

    # Heredocs fall back without mangling or collapsing distinct bodies.
    h1 = "python - <<'EOF'\nprint('alpha')\nEOF\npython gen.py | tail -5"
    h2 = "python - <<'EOF'\nprint('beta')\nEOF\npython gen.py | tail -5"
    assert normalize_command_key(h1, ".") != normalize_command_key(h2, ".")
    assert "alpha" in normalize_command_key(h1, ".")[0]
    assert "beta" in normalize_command_key(h2, ".")[0]

    # Unclosed quotes fall back safely without raising.
    bad = "python gen.py 'unclosed | tail -5"
    assert normalize_command_key(bad, ".") == ("python gen.py 'unclosed | tail -5", ".")


# ---------------------------------------------------------------------------
# 2. Repeated runs differing only in display wrappers collapse to latest
# ---------------------------------------------------------------------------


def test_repeated_runs_with_display_wrappers_collapse_to_latest_entry(tmp_path: Path) -> None:
    seed = _make_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w3", worker_id="w3")
        view = View(store, "w3")
        recorder = ActivityRecorder(store, "w3", boundary=view)
        engine = StalenessEngine(store, "w3")

        # a1: `| tail -5` on jump_gen.py@v1 -> writes jump.npz@v1
        s1 = recorder.begin_activity(
            "cd /app && python submission/jump_gen.py configs/visible.json results 2>&1 | tail -5",
            ".",
        )
        _write_via_view(view, "results/jump.npz", b"PK\x03\x04\x00jump-v1")
        recorder.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("submission/jump_gen.py", "configs/visible.json"),
                write_paths=("results/jump.npz",),
                exit_code=0,
            ),
        )

        # Edit jump_gen.py -> v2; re-run with `time ... | tail -10` (a2) -> writes jump.npz@v2.
        # Because a1 and a2 share the same canonical key, a2 supersedes a1 cleanly -> fresh!
        _write_via_view(view, "submission/jump_gen.py", b"JUMP = 2\n")
        s2 = recorder.begin_activity(
            "cd /app && time python submission/jump_gen.py configs/visible.json results 2>&1 | tail -10",
            ".",
        )
        _write_via_view(view, "results/jump.npz", b"PK\x03\x04\x00jump-v2")
        recorder.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("submission/jump_gen.py", "configs/visible.json"),
                write_paths=("results/jump.npz",),
                exit_code=0,
            ),
        )
        assert engine.analyze().is_fresh

        # Edit jump_gen.py -> v3; re-run with `time ... | tail -12` (a3, fails before writing jump.npz).
        _write_via_view(view, "submission/jump_gen.py", b"JUMP = 3\n")
        s3 = recorder.begin_activity(
            "cd /app && time python submission/jump_gen.py configs/visible.json results 2>&1 | tail -12",
            ".",
        )
        recorder.finish_activity(
            s3,
            observation=CommandObservation(
                read_paths=("submission/jump_gen.py", "configs/visible.json"),
                exit_code=0,
            ),
        )

        # Edit jump_gen.py -> v4: ONLY latest run `a3` appears in STALE COMMANDS (NOT a1 or a2!),
        # and `a3.cmd` remains lossless in both the report and SQLite.
        _write_via_view(view, "submission/jump_gen.py", b"JUMP = 4\n")
        rep = engine.analyze()
        assert [c.act_id for c in rep.stale_commands] == ["a3"]
        assert "| tail -12" in rep.stale_commands[0].cmd
        loaded_a1 = get_activity(store, "a1")
        assert loaded_a1 is not None and "| tail -5" in loaded_a1.cmd


# ---------------------------------------------------------------------------
# 3. Superseded Tier-2 artifact producer suppression & safety guardrails
# ---------------------------------------------------------------------------


def test_superseded_tier2_producer_suppressed_by_heredoc_and_reemerges_when_stale_or_deleted(
    tmp_path: Path,
) -> None:
    seed = _make_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w3", worker_id="w3")
        view = View(store, "w3")
        recorder = ActivityRecorder(store, "w3", boundary=view)
        engine = StalenessEngine(store, "w3")

        # a1: pure Tier-2 producer writing results/jump.npz@v1 from jump_gen.py@v1
        s1 = recorder.begin_activity(
            "cd /app && time python submission/jump_gen.py configs/visible.json results 2>&1 | tail -10",
            ".",
        )
        _write_via_view(view, "results/jump.npz", b"PK\x03\x04\x00jump-v1")
        recorder.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("submission/jump_gen.py", "configs/visible.json"),
                write_paths=("results/jump.npz",),
                exit_code=0,
            ),
        )

        # a2: heredoc edit of jump_gen.py -> v2 + rebuild producing fresh results/jump.npz@v2.
        # a2 is excluded from STALE COMMANDS (heredoc + Tier-1 RMW), and freshly supersedes a1's artifact!
        heredoc_cmd = (
            "cd /app && python - <<'EOF'\n"
            "open('/app/submission/jump_gen.py','w').write('JUMP = 2\\n')\n"
            "EOF\n"
            "cd /app && time python submission/jump_gen.py configs/visible.json results 2>&1 | tail -10"
        )
        s2 = recorder.begin_activity(heredoc_cmd, ".")
        _write_via_view(view, "submission/jump_gen.py", b"JUMP = 2\n")
        _write_via_view(view, "results/jump.npz", b"PK\x03\x04\x00jump-v2")
        recorder.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("submission/jump_gen.py", "configs/visible.json"),
                write_paths=("submission/jump_gen.py", "results/jump.npz"),
                exit_code=0,
            ),
        )

        # Both artifacts and commands are fresh: obsolete producer a1 is suppressed!
        rep_fresh = engine.analyze()
        assert rep_fresh.stale_artifacts == ()
        assert rep_fresh.stale_commands == ()
        assert rep_fresh.is_fresh

        # `impact()` must NOT falsely classify suppressed obsolete producer a1 as a `fresh_command`!
        imp_fresh = engine.impact(["submission/jump_gen.py"])
        assert [a.artifact_path for a in imp_fresh.fresh_artifacts] == ["results/jump.npz"]
        assert imp_fresh.stale_commands == ()
        assert imp_fresh.fresh_commands == ()

        # Now mutate jump_gen.py -> v3: results/jump.npz@v2 becomes stale, so repeatable producer
        # `a1` is no longer suppressed and re-emerges in STALE COMMANDS.
        _write_via_view(view, "submission/jump_gen.py", b"JUMP = 3\n")
        rep_stale = engine.analyze()
        assert [a.artifact_path for a in rep_stale.stale_artifacts] == ["results/jump.npz"]
        assert [c.act_id for c in rep_stale.stale_commands] == ["a1"]

        # Deleting the artifact also ensures a1 is NOT suppressed.
        view.unlink("results/jump.npz", pid=100)
        rep_del = engine.analyze()
        assert rep_del.stale_artifacts == ()
        assert [c.act_id for c in rep_del.stale_commands] == ["a1"]


def test_superseded_producer_kept_for_partial_rebuild_compound_verify_post_write_read_tests_and_tier1_output(
    tmp_path: Path,
) -> None:
    seed = _make_seed(tmp_path)

    # Case A: Partial rebuild (a1 wrote walk.npz + jump.npz; a2 only freshly rebuilt jump.npz) -> KEEP a1!
    with Store.initialize(tmp_path / "case_a" / "store.sqlite3", seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        s1 = rec.begin_activity("python submission/jump_gen.py --all", ".")
        _write_via_view(view, "results/walk.npz", b"PK\x03\x04\x00walk-v1")
        _write_via_view(view, "results/jump.npz", b"PK\x03\x04\x00jump-v1")
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("submission/jump_gen.py",),
                write_paths=("results/walk.npz", "results/jump.npz"),
                exit_code=0,
            ),
        )
        _write_via_view(view, "submission/jump_gen.py", b"JUMP = 2\n")
        s2 = rec.begin_activity("python submission/jump_gen.py --only-jump", ".")
        _write_via_view(view, "results/jump.npz", b"PK\x03\x04\x00jump-v2")
        rec.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("submission/jump_gen.py",),
                write_paths=("results/jump.npz",),
                exit_code=0,
            ),
        )
        rep = eng.analyze()
        assert [a.artifact_path for a in rep.stale_artifacts] == ["results/walk.npz"]
        assert [c.act_id for c in rep.stale_commands] == ["a1"]

    # Case B: Compound `gen && verify` without trace timestamps -> KEEP a1 even after jump.npz is fresh!
    with Store.initialize(tmp_path / "case_b" / "store.sqlite3", seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        s1 = rec.begin_activity(
            "cd /app && python submission/jump_gen.py && python submission/verify_local.py",
            ".",
        )
        _write_via_view(view, "results/jump.npz", b"PK\x03\x04\x00jump-v1")
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("submission/jump_gen.py", "submission/verify_local.py"),
                write_paths=("results/jump.npz",),
                exit_code=0,
            ),
        )
        _write_via_view(view, "submission/jump_gen.py", b"JUMP = 2\n")
        s2 = rec.begin_activity("cd /app && python submission/jump_gen.py", ".")
        _write_via_view(view, "results/jump.npz", b"PK\x03\x04\x00jump-v2")
        rec.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("submission/jump_gen.py",),
                write_paths=("results/jump.npz",),
                exit_code=0,
            ),
        )
        rep = eng.analyze()
        assert rep.stale_artifacts == ()
        assert [c.act_id for c in rep.stale_commands] == ["a1"]

    # Case C: Single command with OS-level post-write read (first_read_ns > write_done_ns) -> KEEP a1!
    with Store.initialize(tmp_path / "case_c" / "store.sqlite3", seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        evs = (
            TraceEventFrame(kind=TraceEventKind.CMD_START, ts_ns=100, pid=900, cmd="gen_and_verify", cwd="/app"),
            TraceEventFrame(
                kind=TraceEventKind.OPEN,
                ts_ns=110,
                pid=901,
                ppid=900,
                path="/app/submission/jump_gen.py",
                mode=AccessMode.READ,
            ),
            TraceEventFrame(
                kind=TraceEventKind.OPEN,
                ts_ns=150,
                pid=901,
                ppid=900,
                path="/app/results/jump.npz",
                mode=AccessMode.TRUNCATE,
            ),
            TraceEventFrame(
                kind=TraceEventKind.OPEN,
                ts_ns=300,
                pid=902,
                ppid=900,
                path="/app/tools/check_traj.py",
                mode=AccessMode.READ,
            ),
            TraceEventFrame(kind=TraceEventKind.CMD_END, ts_ns=350, pid=900, exit_code=0),
        )
        s1 = rec.begin_activity("python submission/jump_gen.py --with-check", ".")
        _write_via_view(view, "results/jump.npz", b"PK\x03\x04\x00jump-v1")
        rec.finish_activity(s1, events=evs, workspace_root="/app")

        _write_via_view(view, "submission/jump_gen.py", b"JUMP = 2\n")
        s2 = rec.begin_activity("python submission/jump_gen.py", ".")
        _write_via_view(view, "results/jump.npz", b"PK\x03\x04\x00jump-v2")
        rec.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("submission/jump_gen.py",),
                write_paths=("results/jump.npz",),
                exit_code=0,
            ),
        )
        rep = eng.analyze()
        assert rep.stale_artifacts == ()
        assert [c.act_id for c in rep.stale_commands] == ["a1"]

    # Case D: Activity with parsed test_cases -> KEEP a1 even after artifact is rebuilt!
    with Store.initialize(tmp_path / "case_d" / "store.sqlite3", seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        s1 = rec.begin_activity("pytest tests/test_jump.py", ".")
        _write_via_view(view, "results/jump.npz", b"PK\x03\x04\x00jump-v1")
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("submission/jump_gen.py",),
                write_paths=("results/jump.npz",),
                exit_code=0,
            ),
        )
        store.record_activity_test_cases(
            "a1",
            TestParseResult(
                act_id="a1",
                framework="pytest",
                cases=(TestCaseOutcome(nodeid="tests/test_jump.py::test_ok", status=TestCaseStatus.PASS),),
            ),
        )

        _write_via_view(view, "submission/jump_gen.py", b"JUMP = 2\n")
        s2 = rec.begin_activity("python submission/jump_gen.py", ".")
        _write_via_view(view, "results/jump.npz", b"PK\x03\x04\x00jump-v2")
        rec.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("submission/jump_gen.py",),
                write_paths=("results/jump.npz",),
                exit_code=0,
            ),
        )
        rep = eng.analyze()
        assert rep.stale_artifacts == ()
        assert [c.act_id for c in rep.stale_commands] == ["a1"]

    # Case E: Activity also wrote a separate live Tier-1 report file -> KEEP a1!
    with Store.initialize(tmp_path / "case_e" / "store.sqlite3", seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        s1 = rec.begin_activity("python submission/jump_gen.py --report results/report.json", ".")
        _write_via_view(view, "results/jump.npz", b"PK\x03\x04\x00jump-v1")
        _write_via_view(view, "results/report.json", b'{"ok": true}\n')
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("submission/jump_gen.py",),
                write_paths=("results/jump.npz", "results/report.json"),
                exit_code=0,
            ),
        )

        _write_via_view(view, "submission/jump_gen.py", b"JUMP = 2\n")
        s2 = rec.begin_activity("python submission/jump_gen.py", ".")
        _write_via_view(view, "results/jump.npz", b"PK\x03\x04\x00jump-v2")
        rec.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("submission/jump_gen.py",),
                write_paths=("results/jump.npz",),
                exit_code=0,
            ),
        )
        rep = eng.analyze()
        assert rep.stale_artifacts == ()
        assert [c.act_id for c in rep.stale_commands] == ["a1"]


# ---------------------------------------------------------------------------
# 4. Offline temp-copy replay on PF-006 and PF-005 (NEVER writes to runs/)
# ---------------------------------------------------------------------------


def test_offline_replay_pf006_and_pf005_temp_copies(tmp_path: Path) -> None:
    if not (OFFLINE_PF006_STATE / "store.sqlite3").is_file():
        pytest.skip(f"offline PF-006 fixture missing: {OFFLINE_PF006_STATE}")

    pf006_copy = tmp_path / "pf006-state"
    shutil.copytree(OFFLINE_PF006_STATE, pf006_copy)
    with Store(pf006_copy / "store.sqlite3") as store:
        for sess in ("w1", "w2"):
            rep = StalenessEngine(store, sess).analyze()
            assert rep.stale_artifacts == ()
            assert rep.stale_commands == ()

        rep_w3 = StalenessEngine(store, "w3").analyze()
        assert rep_w3.stale_artifacts == ()
        # a86 (`| tail -5`), a89 (`time ... | tail -10`), and a97 (`time ... | tail -12`) collapse
        # to a single canonical key whose latest run is a97 (crashed before writing jump.npz);
        # a60 (`jump_gen && verify_local`) stays as the un-rerun verification command.
        assert [c.act_id for c in rep_w3.stale_commands] == ["a60", "a97"]

        # Counterfactual on the temp copy: if crashed a97 had not occurred, a86 collapses into a89
        # and a89 is suppressed because heredoc a100 freshly rebuilt results/jump.npz@v4 -> only a60 stays!
        with store.transaction():
            store.db.execute("DELETE FROM pf_activity_reads WHERE act_id = 'a97'")
            store.db.execute("DELETE FROM pf_activity_writes WHERE act_id = 'a97'")
            store.db.execute("DELETE FROM pf_activity_outputs WHERE act_id = 'a97'")
            store.db.execute("DELETE FROM activities WHERE act_id = 'a97'")
        rep_w3_no_a97 = StalenessEngine(store, "w3").analyze()
        assert rep_w3_no_a97.stale_artifacts == ()
        assert [c.act_id for c in rep_w3_no_a97.stale_commands] == ["a60"]

    if not (OFFLINE_PF005_STATE / "store.sqlite3").is_file():
        return

    pf005_copy = tmp_path / "pf005-state"
    shutil.copytree(OFFLINE_PF005_STATE, pf005_copy)
    with Store(pf005_copy / "store.sqlite3") as store:
        rep_w1 = StalenessEngine(store, "w1").analyze()
        assert len(rep_w1.stale_artifacts) == 7
        assert [c.act_id for c in rep_w1.stale_commands] == ["a98"]

        rep_w2 = StalenessEngine(store, "w2").analyze()
        assert [c.act_id for c in rep_w2.stale_commands] == ["a52", "a86"]

        rep_w3 = StalenessEngine(store, "w3").analyze()
        assert rep_w3.stale_artifacts == ()
        assert rep_w3.stale_commands == ()
