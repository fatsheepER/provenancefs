"""Regression tests for PF staleness filtering, AXI status compactness, and bash activity output persistence."""

from __future__ import annotations

import os
import stat
from pathlib import Path

from pf_core.activity import ActivityRecord, ActivityRecorder
from pf_core.cli_format import (
    DEFAULT_STATUS_DRAFTS_LIMIT,
    DEFAULT_STATUS_IN_FLIGHT_LIMIT,
    DEFAULT_STATUS_STALE_ARTIFACTS_LIMIT,
    DEFAULT_STATUS_STALE_COMMANDS_LIMIT,
    DEFAULT_STATUS_STALE_TESTS_LIMIT,
    format_check_text,
    format_impact_text,
    format_show_activity_text,
    format_show_dead_end_text,
    format_status_text,
)
from pf_core.contracts import Tier
from pf_core.dead_ends import discard
from pf_core.observer import CommandObservation
from pf_core.plugin_api import TestCaseStatus
from pf_core.queries import FileQueries
from pf_core.staleness import (
    DependentArtifact,
    DependentCommand,
    InputDrift,
    StaleArtifactDetail,
    StaleCommandRecord,
    StalenessEngine,
    StalenessReport,
    StaleTestRecord,
    compact_cmd,
)
from pf_core.store import Store
from pf_core.validation import CheckReport, DraftEntry, StatusReport
from pf_core.view import View


def _make_seed(tmp_path: Path) -> Path:
    seed = tmp_path / "seed"
    (seed / "submission").mkdir(parents=True)
    (seed / "results").mkdir(parents=True)
    (seed / "submission" / "gen_walk.py").write_text("STEP = 1\n", encoding="utf-8")
    (seed / "submission" / "biped_core.py").write_text("CORE = 1\n", encoding="utf-8")
    (seed / "config.toml").write_text("dt = 0.01\n", encoding="utf-8")
    return seed


def _write_via_view(view: View, relpath: str, payload: bytes, *, mode: int = 0o644) -> None:
    try:
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, pid=100)
    except OSError:
        fh = view.create(relpath, stat.S_IFREG | mode, pid=100)
    view.write(fh, payload, 0, pid=100)
    view.flush(fh, pid=100)
    view.release(fh, pid=100)


def test_tier1_source_files_not_flagged_as_stale_artifacts(tmp_path: Path) -> None:
    seed = _make_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        recorder = ActivityRecorder(store, "w1", boundary=view)
        engine = StalenessEngine(store, "w1")

        # Command writes BOTH a Tier-1 .py source file and a Tier-2 binary .npz artifact
        # while reading submission/gen_walk.py@v1.
        s1 = recorder.begin_activity("python3 -c 'edit_and_build()'", ".")
        _write_via_view(view, "submission/biped_core.py", b"CORE = 2\n")
        _write_via_view(view, "results/walk.npz", b"PK\x03\x04\x00walk-v1")
        recorder.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("submission/gen_walk.py",),
                write_paths=("submission/biped_core.py", "results/walk.npz"),
                exit_code=0,
            ),
        )

        # Fresh impact check: Tier-2 artifact is in fresh_artifacts, Tier-1 source is NOT.
        imp_fresh = engine.impact(["submission/gen_walk.py"])
        assert [a.artifact_path for a in imp_fresh.fresh_artifacts] == ["results/walk.npz"]

        # Modify upstream gen_walk.py -> ONLY Tier-2 results/walk.npz is stale, NOT Tier-1 biped_core.py.
        # Inline `python3 -c` producer stays orthogonal: artifact is in STALE ARTIFACTS while the
        # one-off inline script is excluded from STALE COMMANDS.
        _write_via_view(view, "submission/gen_walk.py", b"STEP = 2\n")
        rep = engine.analyze()
        assert [a.artifact_path for a in rep.stale_artifacts] == ["results/walk.npz"]
        assert rep.stale_commands == ()

        imp_stale = engine.impact(["submission/gen_walk.py"])
        assert [a.artifact_path for a in imp_stale.stale_artifacts] == ["results/walk.npz"]
        assert imp_stale.stale_commands == ()

        # Pure Tier-1 shell edit chain (a.py -> b.py) produces zero stale artifacts.
        s2 = recorder.begin_activity("cat submission/biped_core.py > submission/copy.py", ".")
        _write_via_view(view, "submission/copy.py", b"CORE = 2\n")
        recorder.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("submission/biped_core.py",),
                write_paths=("submission/copy.py",),
                exit_code=0,
            ),
        )
        _write_via_view(view, "submission/biped_core.py", b"CORE = 3\n")
        rep2 = engine.analyze()
        assert [a.artifact_path for a in rep2.stale_artifacts] == ["results/walk.npz"]


def test_cross_session_unpublished_private_draft_never_leaks_as_deleted(tmp_path: Path) -> None:
    seed = _make_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        rec1 = ActivityRecorder(store, "w1", boundary=v1)

        # w1 creates private unpublished scratch files and builds a Tier-2 artifact from both
        # private scratch/core.py and trunk config.toml, plus edits Tier-1 submission/biped_core.py.
        v1.create("scratch", stat.S_IFDIR | 0o755, pid=100)
        _write_via_view(v1, "scratch/core.py", b"SECRET_HELPER = 1\n")
        _write_via_view(v1, "scratch/diag.py", b"SECRET_DIAG = 1\n")

        s1 = rec1.begin_activity("python3 scratch/core.py", ".")
        _write_via_view(v1, "results/out.npz", b"PK\x03\x04\x00out-v1")
        _write_via_view(v1, "submission/biped_core.py", b"CORE = 2\n")
        rec1.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("scratch/core.py", "scratch/diag.py", "config.toml"),
                write_paths=("results/out.npz", "submission/biped_core.py"),
                exit_code=0,
            ),
        )

        # w1 selectively publishes ONLY results/out.npz and submission/biped_core.py (scratch/* stays unpublished).
        pub2 = store.publish_trunk(
            "w1",
            "publish artifact and core",
            paths=["results/out.npz", "submission/biped_core.py"],
        )

        # w2 dispatches from pub2: w1's private scratch/* must NEVER leak as "now deleted".
        store.dispatch("w2", worker_id="w2", publication=pub2)
        v2 = View(store, "w2")
        eng2 = StalenessEngine(store, "w2")

        rep2_initial = eng2.analyze()
        assert rep2_initial.is_fresh
        assert rep2_initial.stale_artifacts == ()
        assert rep2_initial.stale_commands == ()

        # When w2 modifies shared config.toml, ONLY config.toml drift is reported (no scratch/* leak).
        _write_via_view(v2, "config.toml", b"dt = 0.005\n")
        rep2_mod = eng2.analyze()
        assert len(rep2_mod.stale_artifacts) == 1
        assert rep2_mod.stale_artifacts[0].format_compact() == "results/out.npz@v1 (from config.toml@v1, now @v2)"
        assert "scratch/" not in rep2_mod.stale_artifacts[0].format_compact()

        # When w2 deletes shared trunk config.toml, legitimate deleted-input drift IS reported.
        v2.unlink("config.toml", pid=100)
        rep2_del = eng2.analyze()
        assert len(rep2_del.stale_artifacts) == 1
        assert rep2_del.stale_artifacts[0].format_compact() == "results/out.npz@v1 (from config.toml@v1, now deleted)"
        assert "scratch/" not in rep2_del.stale_artifacts[0].format_compact()

        # Same-session deletion in w1 itself still detects deleted private input.
        v1.unlink("scratch/core.py", pid=100)
        rep1_del = StalenessEngine(store, "w1").analyze()
        assert len(rep1_del.stale_artifacts) == 1
        assert "from scratch/core.py@v1, now deleted" in rep1_del.stale_artifacts[0].format_compact()


def test_multiline_commands_compacted_in_status_impact_and_check(tmp_path: Path) -> None:
    seed = _make_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    heredoc_cmd = "cd /app/submission && python3 - <<'EOF'\n" + "\n".join(
        f"x_{i} = {i} * 2  # line {i}" for i in range(150)
    ) + "\nEOF"
    assert len(heredoc_cmd) > 2000
    assert "\n" in heredoc_cmd

    short = compact_cmd(heredoc_cmd, max_chars=120)
    assert "\n" not in short
    assert len(short) <= 120
    assert short.endswith("...")

    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        recorder = ActivityRecorder(store, "w1", boundary=view)
        engine = StalenessEngine(store, "w1")

        s1 = recorder.begin_activity(heredoc_cmd, ".")
        _write_via_view(view, "results/walk.npz", b"PK\x03\x04\x00walk-v1")
        act = recorder.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("submission/gen_walk.py",),
                write_paths=("results/walk.npz",),
                exit_code=0,
            ),
        )

        # Fresh impact text compacts DependentArtifact display; heredoc producer is excluded
        # from fresh_commands/stale_commands while its Tier-2 artifact stays tracked.
        imp_fresh = engine.impact(["submission/gen_walk.py"])
        assert len(imp_fresh.fresh_artifacts) == 1
        assert imp_fresh.fresh_commands == ()
        assert "\n" not in imp_fresh.fresh_artifacts[0].format_compact()
        imp_fresh_txt = format_impact_text(imp_fresh)
        assert len(imp_fresh_txt) < 600
        assert "x_149" not in imp_fresh_txt

        # Stale status, impact, and check text keep the Tier-2 artifact stale while excluding
        # the heredoc wrapper from STALE COMMANDS, and still compact recent_activities.
        _write_via_view(view, "submission/gen_walk.py", b"STEP = 2\n")
        rep = engine.analyze()
        assert [a.artifact_path for a in rep.stale_artifacts] == ["results/walk.npz"]
        assert rep.stale_commands == ()

        imp_stale_txt = format_impact_text(engine.impact(["submission/gen_walk.py"]))
        assert len(imp_stale_txt) < 600
        assert "x_149" not in imp_stale_txt

        chk = CheckReport(
            session_id="w1",
            basis=1,
            trunk_head=1,
            target_paths=(),
            drafts=(
                DraftEntry(path="scratch", version=1, tier=Tier.SOURCE, mode=stat.S_IFDIR | 0o755, size=0),
                DraftEntry(path="submission/gen_walk.py", version=2, tier=Tier.SOURCE, mode=stat.S_IFREG | 0o644, size=9),
            ),
            staleness=rep,
            recent_activities=(act,),
        )
        chk_txt = format_check_text(chk)
        assert "drafts: 1 |" in chk_txt
        assert "x_149" not in chk_txt
        assert len(chk_txt) < 800

    # Also verify DependentArtifact & DependentCommand directly.
    da = DependentArtifact("results/walk.npz", 1, Tier.ARTIFACT, "a1", heredoc_cmd)
    dc = DependentCommand("a1", heredoc_cmd, ".", 0)
    assert "\n" not in da.format_compact()
    assert "\n" not in dc.format_compact()
    assert da.to_dict()["compact"] == da.format_compact()
    assert dc.to_dict()["compact"] == dc.format_compact()


def test_status_section_caps_bare_dirs_and_show_all_toggle() -> None:
    drafts = [
        DraftEntry(path="scratch", version=1, tier=Tier.SOURCE, mode=stat.S_IFDIR | 0o755, size=0),
        DraftEntry(path="dev", version=1, tier=Tier.SOURCE, mode=stat.S_IFDIR | 0o755, size=0),
    ] + [
        DraftEntry(path=f"src/f{i:02d}.py", version=1, tier=Tier.SOURCE, mode=stat.S_IFREG | 0o644, size=10)
        for i in range(1, 19)
    ]

    in_flight = tuple(
        {"author_label": "w2", "action": "creating", "path": f"dev/p{i:02d}.py", "symbols": []}
        for i in range(1, 15)
    )

    drift = InputDrift("src/f01.py", 1, 1, 2, 2, deleted=False)
    stale_artifacts = tuple(
        StaleArtifactDetail(
            artifact_path=f"results/a{i:02d}.npz",
            artifact_version_id=i,
            artifact_version=1,
            artifact_tier=Tier.ARTIFACT,
            producer_act_id=f"a{i}",
            producer_cmd=f"python3 build.py {i}",
            producer_exit_code=0,
            direct_drifts=(drift,),
            root_drifts=(drift,),
        )
        for i in range(1, 14)
    )
    stale_commands = tuple(
        StaleCommandRecord(
            act_id=f"a{i}",
            session_id="w1",
            cmd=f"python3 run_{i:02d}.py\n# extra line {i}",
            cwd=".",
            exit_code=0 if i % 3 else 1,
            duration_ms=10,
            direct_drifts=(drift,),
            root_drifts=(drift,),
        )
        for i in range(1, 13)
    )
    stale_tests = tuple(
        StaleTestRecord(
            act_id="a12",
            framework="pytest",
            nodeid=f"tests/test_suite.py::test_case_{i:02d}",
            last_status=TestCaseStatus.PASS,
            direct_drifts=(drift,),
            root_drifts=(drift,),
        )
        for i in range(1, 13)
    )

    report = StatusReport(
        session_id="w1",
        basis=1,
        trunk_head=1,
        drafts=tuple(drafts),
        staleness=StalenessReport(
            session_id="w1",
            stale_artifacts=stale_artifacts,
            stale_commands=stale_commands,
            stale_tests=stale_tests,
        ),
        in_flight_peers=in_flight,
    )

    default_txt = format_status_text(report, show_all=False)
    # Bare directories omitted from count and listing.
    assert "drafts: 18 |" in default_txt
    assert "scratch@v1" not in default_txt
    assert "dev@v1" not in default_txt

    # Section headers preserve true total counts and show capped footers.
    assert "DRAFTS (18):" in default_txt
    assert f"... (+{18 - DEFAULT_STATUS_DRAFTS_LIMIT} more; run `pf status --all`)" in default_txt

    assert "IN-FLIGHT (14):" in default_txt
    assert f"... (+{14 - DEFAULT_STATUS_IN_FLIGHT_LIMIT} more; run `pf status --all`)" in default_txt

    assert "STALE ARTIFACTS (13):" in default_txt
    assert f"... (+{13 - DEFAULT_STATUS_STALE_ARTIFACTS_LIMIT} more; run `pf status --all`)" in default_txt

    assert "STALE COMMANDS (12):" in default_txt
    assert f"... (+{12 - DEFAULT_STATUS_STALE_COMMANDS_LIMIT} more; run `pf status --all`)" in default_txt
    # Most recent stale commands (a12..a10 under R5 cap=3) are preferred over older (a9..a1).
    assert "  a12: python3 run_12.py" in default_txt
    assert "  a10: python3 run_10.py" in default_txt
    assert "  a9: python3 run_09.py" not in default_txt
    assert "  a1: python3 run_01.py" not in default_txt
    assert "  a4: python3 run_04.py" not in default_txt

    assert "STALE TESTS (12):" in default_txt
    assert f"... (+{12 - DEFAULT_STATUS_STALE_TESTS_LIMIT} more; run `pf status --all`)" in default_txt

    # show_all=True shows every item and zero overflow footers.
    all_txt = format_status_text(report, show_all=True)
    assert "... (+" not in all_txt
    assert "src/f18.py@v1" in all_txt
    assert "dev/p14.py" in all_txt
    assert "results/a13.npz@v1" in all_txt
    assert "  a1: python3 run_01.py" in all_txt
    assert "  a12: python3 run_12.py" in all_txt
    assert "tests/test_suite.py::test_case_12" in all_txt


def test_finish_activity_persists_outputs_for_pf_show_activity_and_dead_end(tmp_path: Path) -> None:
    seed = _make_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        recorder = ActivityRecorder(store, "w1", boundary=view)

        # Normal bash activity with stdout + stderr (no manual store.record_activity_output call).
        s1 = recorder.begin_activity("python3 submission/gen_walk.py", ".")
        _write_via_view(view, "submission/gen_walk.py", b"STEP = 1 / 0\n")
        rec1: ActivityRecord = recorder.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("submission/gen_walk.py",),
                write_paths=("submission/gen_walk.py",),
                exit_code=1,
            ),
            exit_code=1,
            stdout="starting walk synthesis...\n",
            stderr="ZeroDivisionError: division by zero\n",
        )

        out = store.get_activity_output(rec1.act_id)
        assert out is not None
        assert out["stdout"] == "starting walk synthesis...\n"
        assert out["stderr"] == "ZeroDivisionError: division by zero\n"

        # `pf show a1` surfaces the persisted stdout & stderr.
        queries = FileQueries(store, "w1")
        kind_a, payload_a = queries.show(rec1.act_id)
        assert kind_a == "activity"
        act_txt = format_show_activity_text(payload_a)
        assert "STDOUT:" in act_txt
        assert "starting walk synthesis..." in act_txt
        assert "STDERR:" in act_txt
        assert "ZeroDivisionError: division by zero" in act_txt

        # Discarding after the failing bash activity makes `pf show d1` surface FAILED STDOUT & STDERR.
        disc = discard(store, "w1", ["submission/gen_walk.py"], note="bad divisor")
        assert disc.record is not None
        kind_d, payload_d = queries.show(disc.record.dead_end_id)
        assert kind_d == "dead_end"
        de_txt = format_show_dead_end_text(payload_d)
        assert "FAILED STDOUT:" in de_txt
        assert "starting walk synthesis..." in de_txt
        assert "FAILED STDERR:" in de_txt
        assert "ZeroDivisionError: division by zero" in de_txt

        # Silent activity with empty stdout/stderr does not insert an empty row.
        s2 = recorder.begin_activity("true", ".")
        rec2 = recorder.finish_activity(s2, exit_code=0, stdout="", stderr="")
        assert store.get_activity_output(rec2.act_id) is None
