"""TB4-R4-2.3: Non-test artifact lineage, multi-source byte-identical ambiguity,
copy/overwrite/rename/delete/rebuild/revert lifecycle, and pipe/temp-copy provenance.

Covers TB4-R4-1.3 frozen contract (`DT-03`, `DT-08`, `CE-02a`, `CTL-02a`, `CTL-02b`, `CTL-04a`)
across compiled binaries (C/ELF), explicit `[derived]` text reports (Python), and shell/pipe
pipelines with paired counterexamples ensuring zero false ambiguity and zero private leaks.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

from pf_core.activity import ActivityRecorder
from pf_core.cli import PFCliDispatcher
from pf_core.contracts import (
    PF_TRACE_SCHEMA_VERSION,
    AccessMode,
    InputCompleteness,
    PolicySource,
    TraceEventFrame,
    TraceEventKind,
)
from pf_core.dead_ends import discard
from pf_core.observer import CommandObservation, RenameRecord
from pf_core.policy import PolicyLayer
from pf_core.publication import publish, sync
from pf_core.queries import FileQueries
from pf_core.staleness import StalenessEngine
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_core.view import View


def _write_via_view(view: View, relpath: str, payload: bytes, *, mode: int = 0o644) -> None:
    try:
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, pid=100)
    except OSError:
        fh = view.create(relpath, stat.S_IFREG | mode, pid=100)
    view.write(fh, payload, 0, pid=100)
    view.flush(fh, pid=100)
    view.release(fh, pid=100)


def _make_c_seed(tmp_path: Path) -> Path:
    seed = tmp_path / "seed_c"
    (seed / "src").mkdir(parents=True)
    (seed / "out").mkdir(parents=True)
    (seed / "src" / "a.c").write_text("int a(void) { return 1; }\n", encoding="utf-8")
    (seed / "src" / "b.c").write_text("int b(void) { return 1; }\n", encoding="utf-8")
    (seed / "src" / "in.txt").write_text("input v1\n", encoding="utf-8")
    (seed / "src" / "other.txt").write_text("other v1\n", encoding="utf-8")
    (seed / "src" / "unrelated.txt").write_text("unrelated v1\n", encoding="utf-8")
    return seed


def _make_py_report_seed(tmp_path: Path) -> Path:
    seed = tmp_path / "seed_py_report"
    (seed / "data").mkdir(parents=True)
    (seed / "reports").mkdir(parents=True)
    (seed / "scripts").mkdir(parents=True)
    (seed / "data" / "a.csv").write_text("k,v\nx,42\n", encoding="utf-8")
    (seed / "data" / "b.csv").write_text("k,v\ny,42\n", encoding="utf-8")
    (seed / "scripts" / "gen_a.py").write_text("# gen_a\n", encoding="utf-8")
    (seed / "scripts" / "gen_b.py").write_text("# gen_b\n", encoding="utf-8")
    return seed


def _read_ev(ts: int, pid: int, path: str, *, ppid: int = 100, fd: int = 3) -> tuple[TraceEventFrame, TraceEventFrame]:
    """Emit a v4 open(r) + identity-proven positive-byte read pair."""
    return (
        TraceEventFrame(
            kind=TraceEventKind.OPEN,
            ts_ns=ts,
            pid=pid,
            ppid=ppid,
            tgid=pid,
            path=path,
            mode=AccessMode.READ,
            extra={"fd": fd, "open_id": ts},
            schema_version=PF_TRACE_SCHEMA_VERSION,
        ),
        TraceEventFrame(
            kind=TraceEventKind.READ,
            ts_ns=ts + 1,
            pid=pid,
            ppid=ppid,
            tgid=pid,
            path=path,
            extra={"fd": fd, "open_id": ts, "result": "data", "bytes": 16, "start": ts},
            schema_version=PF_TRACE_SCHEMA_VERSION,
        ),
    )


# ===========================================================================
# 1. Byte-identical multi-source producer ambiguity (CE-02a, DT-08)
# ===========================================================================


def test_byte_identical_distinct_inputs_preserved_across_analyze_impact_show_and_restart(
    tmp_path: Path,
) -> None:
    """Two producers writing identical bytes from distinct inputs keep full ambiguity across
    analyze(), impact(), pf status/impact/check/show, cold restart, and read-only open."""
    seed = _make_c_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")
        runner = ValidationRunner(store, "w1", tmp_path / "ws")
        cli = PFCliDispatcher(runner)

        # Producer 1: reads src/a.c -> writes out/same.elf
        s1 = rec.begin_activity("cc src/a.c -o out/same.elf", ".")
        _write_via_view(view, "out/same.elf", b"\x7fELF-IDENTICAL")
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("src/a.c",),
                write_paths=("out/same.elf",),
                exit_code=0,
            ),
        )

        # Producer 2: reads src/b.c -> writes byte-identical out/same.elf
        s2 = rec.begin_activity("cc src/b.c -o out/same.elf", ".")
        _write_via_view(view, "out/same.elf", b"\x7fELF-IDENTICAL")
        rec.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("src/b.c",),
                write_paths=("out/same.elf",),
                exit_code=0,
            ),
        )

        # Before either input changes: nothing is stale yet, but producer ambiguity is already visible.
        rep_before = eng.analyze()
        assert rep_before.is_fresh is True
        assert rep_before.stale_artifacts == ()
        assert len(rep_before.ambiguous_artifacts) == 1
        amb_before = rep_before.ambiguous_artifacts[0]
        assert amb_before.artifact_path == "out/same.elf"
        assert amb_before.has_stale_candidate is False
        assert [c.act_id for c in amb_before.candidates] == [s2.act_id, s1.act_id]
        assert amb_before.candidates[0].is_primary is True
        assert amb_before.candidates[1].is_primary is False

        # Mutate src/a.c: primary a2 is still 0-drift on src/b.c, but alternate a1 is now stale!
        _write_via_view(view, "src/a.c", b"int a(void) { return 2; }\n")

        rep = eng.analyze()
        assert rep.is_fresh is False
        assert rep.stale_artifacts == ()
        assert len(rep.ambiguous_artifacts) == 1
        amb = rep.ambiguous_artifacts[0]
        assert amb.has_stale_candidate is True
        by_act = {c.act_id: c for c in amb.candidates}
        assert by_act[s2.act_id].is_primary is True and by_act[s2.act_id].is_stale is False
        assert by_act[s1.act_id].is_primary is False and by_act[s1.act_id].is_stale is True
        assert [d.input_path for d in by_act[s1.act_id].direct_drifts] == ["src/a.c"]

        # impact(["src/a.c"]) exposes ambiguity and MUST NOT falsely label out/same.elf fresh.
        imp_a = eng.impact(["src/a.c"])
        assert imp_a.is_fresh is False
        assert imp_a.fresh_artifacts == ()
        assert [a.artifact_path for a in imp_a.ambiguous_artifacts] == ["out/same.elf"]
        imp_a_dict = imp_a.to_dict()
        assert imp_a_dict["ambiguous_artifact_count"] == 1
        assert len(imp_a_dict["ambiguous_artifacts"][0]["producer_candidates"]) == 2

        # impact(["src/b.c"]) still sees primary fresh dependency AND surfaces producer ambiguity.
        imp_b = eng.impact(["src/b.c"])
        assert [a.artifact_path for a in imp_b.fresh_artifacts] == ["out/same.elf"]
        assert [a.artifact_path for a in imp_b.ambiguous_artifacts] == ["out/same.elf"]

        # CLI surfaces ambiguity in status, impact, check, and pf show (text + JSON).
        st_txt = cli.dispatch(["status"]).stdout
        assert "AMBIGUOUS ARTIFACTS:" in st_txt
        assert "out/same.elf@~1" in st_txt
        assert s1.act_id in st_txt and s2.act_id in st_txt

        imp_txt = cli.dispatch(["impact", "src/a.c"]).stdout
        assert "AMBIGUOUS ARTIFACTS:" in imp_txt
        assert s1.act_id in imp_txt

        chk_res = cli.dispatch(["check", "src/a.c"])
        assert "check: stale" in chk_res.stdout
        assert "AMBIGUOUS ARTIFACTS:" in chk_res.stdout

        show_txt = cli.dispatch(["show", "out/same.elf"]).stdout
        assert "PRODUCER CANDIDATES (ambiguous, 2):" in show_txt
        assert s1.act_id in show_txt and s2.act_id in show_txt

        show_json = json.loads(cli.dispatch(["show", "out/same.elf", "--json"]).stdout)
        assert show_json["producer_ambiguous"] is True
        assert {c["act_id"] for c in show_json["producer_candidates"]} == {s1.act_id, s2.act_id}

    # Cold reopen & read-only open preserve exact same ambiguity with zero DB mutation.
    before_bytes = db_path.read_bytes()
    with Store(db_path, read_only=True) as ro_store:
        ro_eng = StalenessEngine(ro_store, "w1")
        ro_rep = ro_eng.analyze()
        assert ro_rep.is_fresh is False
        assert [a.artifact_path for a in ro_rep.ambiguous_artifacts] == ["out/same.elf"]
        assert ro_eng.impact(["src/a.c"]).ambiguous_artifacts[0].has_stale_candidate is True
        _, ro_show = FileQueries(ro_store, "w1").show("out/same.elf")
        assert ro_show["producer_ambiguous"] is True
    assert db_path.read_bytes() == before_bytes


def test_byte_identical_distinct_inputs_explicit_derived_text_report_python(tmp_path: Path) -> None:
    """Cross-language verification: Tier 1 explicit `[derived]` text report obeys the exact same
    multi-source ambiguity contract as compiled Tier 2 ELF binaries."""
    seed = _make_py_report_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    derived_policy = PolicyLayer(
        source=PolicySource.HOST_TASK,
        derived_include=("reports/summary.txt",),
        origin_label="test_report_policy",
    )
    with Store.initialize(db_path, seed, origin="unit", host_task_policy=derived_policy) as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        s1 = rec.begin_activity("python3 scripts/gen_a.py", ".")
        _write_via_view(view, "reports/summary.txt", b"TOTAL=42\n")
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("scripts/gen_a.py", "data/a.csv"),
                write_paths=("reports/summary.txt",),
                exit_code=0,
            ),
        )

        s2 = rec.begin_activity("python3 scripts/gen_b.py", ".")
        _write_via_view(view, "reports/summary.txt", b"TOTAL=42\n")
        rec.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("scripts/gen_b.py", "data/b.csv"),
                write_paths=("reports/summary.txt",),
                exit_code=0,
            ),
        )

        _write_via_view(view, "data/a.csv", b"k,v\nx,99\n")
        imp = eng.impact(["data/a.csv"])
        assert imp.is_fresh is False
        assert [a.artifact_path for a in imp.ambiguous_artifacts] == ["reports/summary.txt"]
        cands = {c.act_id: c for c in imp.ambiguous_artifacts[0].candidates}
        assert cands[s1.act_id].is_stale is True
        assert cands[s2.act_id].is_stale is False


def test_byte_identical_zero_input_override_and_downstream_impact_propagation(tmp_path: Path) -> None:
    """Overwriting with identical bytes from 0 workspace inputs still preserves prior source candidate,
    and impact() propagates forward through the ambiguous artifact to downstream dependents."""
    seed = _make_c_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        # a1: src/a.c -> out/same.elf
        s1 = rec.begin_activity("cc src/a.c -o out/same.elf", ".")
        _write_via_view(view, "out/same.elf", b"\x7fELF-ZERO-IN")
        rec.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/a.c",), write_paths=("out/same.elf",), exit_code=0),
        )

        # a2: external prebuilt copy with 0 workspace reads -> byte-identical out/same.elf
        s2 = rec.begin_activity("cp /tmp/prebuilt.elf out/same.elf", ".")
        _write_via_view(view, "out/same.elf", b"\x7fELF-ZERO-IN")
        rec.finish_activity(
            s2,
            observation=CommandObservation(read_paths=(), write_paths=("out/same.elf",), exit_code=0),
        )

        # a3: out/same.elf -> out/final.elf
        s3 = rec.begin_activity("pack out/same.elf -o out/final.elf", ".")
        _write_via_view(view, "out/final.elf", b"\x7fELF-FINAL")
        rec.finish_activity(
            s3,
            observation=CommandObservation(
                read_paths=("out/same.elf",),
                write_paths=("out/final.elf",),
                exit_code=0,
            ),
        )

        _write_via_view(view, "src/a.c", b"int a(void) { return 3; }\n")
        imp = eng.impact(["src/a.c"])
        assert [a.artifact_path for a in imp.ambiguous_artifacts] == ["out/same.elf"]
        assert [a.artifact_path for a in imp.fresh_artifacts] == ["out/final.elf"]


def test_byte_identical_consecutive_version_bump_via_note_preserves_ambiguity(tmp_path: Path) -> None:
    """When a byte-identical rewrite gets a new version_id (e.g. via `pf note` private version),
    consecutive same-content `versions.previous` traversal still preserves earlier candidate."""
    seed = _make_c_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        s1 = rec.begin_activity("cc src/a.c -o out/same.elf", ".")
        _write_via_view(view, "out/same.elf", b"\x7fELF-NOTE-BUMP")
        rec.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/a.c",), write_paths=("out/same.elf",), exit_code=0),
        )
        vid1 = int(view.node("out/same.elf")["id"])

        # Publish so a subsequent note on a byte-identical rewrite allocates a new version_id with previous=vid1.
        assert publish(store, "w1", "publish v1", boundary=view).state == "published"

        s2 = rec.begin_activity("cc src/b.c -o out/same.elf", ".")
        _write_via_view(view, "out/same.elf", b"\x7fELF-NOTE-BUMP")
        FileQueries(store, "w1", view).note("out/same.elf", "rebuilt from b")
        rec.finish_activity(
            s2,
            observation=CommandObservation(read_paths=("src/b.c",), write_paths=("out/same.elf",), exit_code=0),
        )
        vid2 = int(view.node("out/same.elf")["id"])
        assert vid2 != vid1

        _write_via_view(view, "src/a.c", b"int a(void) { return 7; }\n")
        imp = eng.impact(["src/a.c"])
        assert [a.artifact_path for a in imp.ambiguous_artifacts] == ["out/same.elf"]
        assert {c.act_id for c in imp.ambiguous_artifacts[0].candidates} == {s1.act_id, s2.act_id}


# ===========================================================================
# 2. Paired controls: deterministic rebuild & cross-session privacy isolation
# ===========================================================================


def test_same_input_paths_deterministic_rebuild_clears_staleness_without_ambiguity(tmp_path: Path) -> None:
    """Control: editing src/a.c (e.g. comment) and rebuilding byte-identical out/app.elf from the
    SAME causal input path set MUST clear staleness with ZERO false ambiguity."""
    seed = _make_c_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        s1 = rec.begin_activity("cc src/a.c -o out/app.elf", ".")
        _write_via_view(view, "out/app.elf", b"\x7fELF-DETERMINISTIC")
        rec.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/a.c",), write_paths=("out/app.elf",), exit_code=0),
        )

        # Edit src/a.c -> stale
        _write_via_view(view, "src/a.c", b"/* comment */\nint a(void) { return 1; }\n")
        assert [a.artifact_path for a in eng.analyze().stale_artifacts] == ["out/app.elf"]

        # Deterministic byte-identical rebuild from the same input path set {src/a.c}
        s2 = rec.begin_activity("cc src/a.c -o out/app.elf", ".")
        _write_via_view(view, "out/app.elf", b"\x7fELF-DETERMINISTIC")
        rec.finish_activity(
            s2,
            observation=CommandObservation(read_paths=("src/a.c",), write_paths=("out/app.elf",), exit_code=0),
        )

        rep = eng.analyze()
        assert rep.is_fresh is True
        assert rep.stale_artifacts == ()
        assert rep.ambiguous_artifacts == ()
        _, show_data = FileQueries(store, "w1").show("out/app.elf")
        assert show_data.get("producer_ambiguous") is False


def test_peer_unpublished_private_draft_rewrite_does_not_create_ambiguity_or_leak(tmp_path: Path) -> None:
    """Control: a peer rewriting a published artifact byte-identically using an unpublished private
    file MUST NEVER leak the private path or create ambiguity for another session; once both inputs
    are published and synced, both published candidates become visible."""
    seed = _make_c_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        r1 = ActivityRecorder(store, "w1", boundary=v1)
        r2 = ActivityRecorder(store, "w2", boundary=v2)

        # w1 builds & publishes out/same.elf from src/a.c
        s1 = r1.begin_activity("cc src/a.c -o out/same.elf", ".")
        _write_via_view(v1, "out/same.elf", b"\x7fELF-SHARED")
        r1.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/a.c",), write_paths=("out/same.elf",), exit_code=0),
        )
        assert publish(store, "w1", "publish same.elf", boundary=v1).state == "published"
        assert sync(store, "w2", boundary=v2).state == "synced"

        # w2 privately creates src/secret_peer.c (UNPUBLISHED) and rewrites out/same.elf byte-identically
        _write_via_view(v2, "src/secret_peer.c", b"int secret(void) { return 42; }\n")
        s2_priv = r2.begin_activity("cc src/secret_peer.c -o out/same.elf", ".")
        _write_via_view(v2, "out/same.elf", b"\x7fELF-SHARED")
        r2.finish_activity(
            s2_priv,
            observation=CommandObservation(
                read_paths=("src/secret_peer.c",),
                write_paths=("out/same.elf",),
                exit_code=0,
            ),
        )

        # w1 MUST see ZERO ambiguity and ZERO mention of w2's unpublished private path!
        eng1 = StalenessEngine(store, "w1")
        rep1 = eng1.analyze()
        assert rep1.is_fresh is True
        assert rep1.ambiguous_artifacts == ()
        _, show1 = FileQueries(store, "w1").show("out/same.elf")
        assert show1.get("producer_ambiguous") is False
        assert "secret_peer.c" not in json.dumps(show1)

        # Once w2 publishes src/secret_peer.c to trunk and w1 syncs, both published sources are visible.
        assert publish(store, "w2", "publish peer source", boundary=v2).state == "published"
        assert sync(store, "w1", boundary=v1).state == "synced"
        rep1_synced = eng1.analyze()
        assert [a.artifact_path for a in rep1_synced.ambiguous_artifacts] == ["out/same.elf"]
        assert {c.act_id for c in rep1_synced.ambiguous_artifacts[0].candidates} == {s1.act_id, s2_priv.act_id}


# ===========================================================================
# 3. Copy, overwrite, delete, rename, recreate/rebuild, publish-then-revert
# ===========================================================================


def test_copy_delete_intermediate_impact_and_rebuild_isolation(tmp_path: Path) -> None:
    """Deleting an intermediate artifact retires it from reminders while preserving downstream risk
    in BOTH analyze() and impact(upstream); rebuilding both from a new input severs the old link."""
    seed = _make_c_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        # a1: src/in.txt -> out/mid.a
        s1 = rec.begin_activity("pack src/in.txt -o out/mid.a", ".")
        _write_via_view(view, "out/mid.a", b"!<arch>\nMID-V1")
        rec.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/in.txt",), write_paths=("out/mid.a",), exit_code=0),
        )

        # a2: copy out/mid.a -> out/copy.a; a3: link out/copy.a -> out/app.elf
        s2 = rec.begin_activity("cp out/mid.a out/copy.a", ".")
        _write_via_view(view, "out/copy.a", b"!<arch>\nMID-V1")
        rec.finish_activity(
            s2,
            observation=CommandObservation(read_paths=("out/mid.a",), write_paths=("out/copy.a",), exit_code=0),
        )
        s3 = rec.begin_activity("link out/copy.a -o out/app.elf", ".")
        _write_via_view(view, "out/app.elf", b"\x7fELF-APP-V1")
        rec.finish_activity(
            s3,
            observation=CommandObservation(read_paths=("out/copy.a",), write_paths=("out/app.elf",), exit_code=0),
        )

        # Delete BOTH intermediates (out/mid.a and out/copy.a) and mutate src/in.txt.
        view.unlink("out/mid.a", pid=100)
        view.unlink("out/copy.a", pid=100)
        _write_via_view(view, "src/in.txt", b"input v2\n")

        rep = eng.analyze()
        assert [a.artifact_path for a in rep.stale_artifacts] == ["out/app.elf"]
        assert rep.stale_artifacts[0].direct_drifts[0].deleted is True

        # impact(["src/in.txt"]) MUST still reach surviving out/app.elf through the deleted intermediates,
        # without re-surfacing deleted out/mid.a or out/copy.a!
        imp_in = eng.impact(["src/in.txt"])
        assert [a.artifact_path for a in imp_in.stale_artifacts] == ["out/app.elf"]
        assert imp_in.fresh_artifacts == ()

        # Now recreate out/mid.a from src/other.txt and rebuild out/app.elf from new out/mid.a:
        # old retired link from src/in.txt MUST NOT bleed onto the rebuilt out/app.elf.
        s4 = rec.begin_activity("pack src/other.txt -o out/mid.a", ".")
        _write_via_view(view, "out/mid.a", b"!<arch>\nMID-OTHER")
        rec.finish_activity(
            s4,
            observation=CommandObservation(read_paths=("src/other.txt",), write_paths=("out/mid.a",), exit_code=0),
        )
        s5 = rec.begin_activity("link out/mid.a -o out/app.elf", ".")
        _write_via_view(view, "out/app.elf", b"\x7fELF-APP-V2")
        rec.finish_activity(
            s5,
            observation=CommandObservation(read_paths=("out/mid.a",), write_paths=("out/app.elf",), exit_code=0),
        )

        assert eng.analyze().is_fresh is True
        imp_old = eng.impact(["src/in.txt"])
        assert imp_old.stale_artifacts == ()
        assert imp_old.fresh_artifacts == ()
        assert [a.artifact_path for a in eng.impact(["src/other.txt"]).fresh_artifacts] == [
            "out/app.elf",
            "out/mid.a",
        ]


def test_delete_then_recreate_same_bytes_from_new_input_is_fresh_not_ambiguous(tmp_path: Path) -> None:
    """After an artifact is explicitly deleted and later recreated with identical bytes from a new
    source, the retired pre-deletion producer MUST NOT pollute the newly created object."""
    seed = _make_c_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        s1 = rec.begin_activity("cc src/a.c -o out/same.elf", ".")
        _write_via_view(view, "out/same.elf", b"\x7fELF-RECREATE")
        rec.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/a.c",), write_paths=("out/same.elf",), exit_code=0),
        )

        # Explicitly delete out/same.elf in a separate command (tombstone mode=0).
        s_del = rec.begin_activity("rm out/same.elf", ".")
        view.unlink("out/same.elf", pid=100)
        rec.finish_activity(
            s_del,
            observation=CommandObservation(unlinked_paths=("out/same.elf",), exit_code=0),
        )
        assert eng.analyze().is_fresh is True

        # Recreate out/same.elf with identical bytes from src/b.c.
        s2 = rec.begin_activity("cc src/b.c -o out/same.elf", ".")
        _write_via_view(view, "out/same.elf", b"\x7fELF-RECREATE")
        rec.finish_activity(
            s2,
            observation=CommandObservation(read_paths=("src/b.c",), write_paths=("out/same.elf",), exit_code=0),
        )

        # Mutate src/a.c: recreated artifact belongs ONLY to src/b.c (no false ambiguity).
        _write_via_view(view, "src/a.c", b"int a(void) { return 99; }\n")
        rep = eng.analyze()
        assert rep.is_fresh is True
        assert rep.stale_artifacts == ()
        assert rep.ambiguous_artifacts == ()
        assert eng.impact(["src/a.c"]).ambiguous_artifacts == ()


def test_rename_artifact_carries_forward_lineage_and_preserves_existing_staleness(tmp_path: Path) -> None:
    """Renaming a produced artifact (`mv old new`) retires the old path, keeps the new path fresh
    when upstream is clean, preserves existing staleness when upstream already changed, supports
    multi-hop renames, and still flags surviving downstream dependents of the old path."""
    seed = _make_c_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        # 1. Build out/old.elf from src/a.c@v1 and out/down.elf from out/old.elf
        s1 = rec.begin_activity("cc src/a.c -o out/old.elf", ".")
        _write_via_view(view, "out/old.elf", b"\x7fELF-REN-1")
        rec.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/a.c",), write_paths=("out/old.elf",), exit_code=0),
        )
        s_down = rec.begin_activity("link out/old.elf -o out/down.elf", ".")
        _write_via_view(view, "out/down.elf", b"\x7fELF-DOWN-1")
        rec.finish_activity(
            s_down,
            observation=CommandObservation(read_paths=("out/old.elf",), write_paths=("out/down.elf",), exit_code=0),
        )

        # 2. Rename out/old.elf -> out/new.elf via real v4 RENAME trace frame (0 read syscalls).
        s_mv1 = rec.begin_activity("mv out/old.elf out/new.elf", ".")
        view.rename("out/old.elf", "out/new.elf", pid=100)
        mv1_events = (
            TraceEventFrame(
                kind=TraceEventKind.CMD_START,
                ts_ns=10,
                pid=200,
                cmd="mv out/old.elf out/new.elf",
                cwd="/ws",
                schema_version=PF_TRACE_SCHEMA_VERSION,
            ),
            TraceEventFrame(
                kind=TraceEventKind.EXEC,
                ts_ns=11,
                pid=201,
                ppid=200,
                tgid=201,
                path="/bin/mv",
                cwd="/ws",
                schema_version=PF_TRACE_SCHEMA_VERSION,
            ),
            TraceEventFrame(
                kind=TraceEventKind.RENAME,
                ts_ns=12,
                pid=201,
                ppid=200,
                tgid=201,
                path="/ws/out/old.elf",
                dst_path="/ws/out/new.elf",
                schema_version=PF_TRACE_SCHEMA_VERSION,
            ),
            TraceEventFrame(
                kind=TraceEventKind.PROC_EXIT,
                ts_ns=13,
                pid=201,
                ppid=200,
                tgid=201,
                exit_code=0,
                schema_version=PF_TRACE_SCHEMA_VERSION,
            ),
            TraceEventFrame(
                kind=TraceEventKind.CMD_END,
                ts_ns=14,
                pid=200,
                exit_code=0,
                duration_ms=1,
                schema_version=PF_TRACE_SCHEMA_VERSION,
            ),
        )
        rec.finish_activity(s_mv1, events=mv1_events, workspace_root="/ws")

        # out/old.elf is retired; out/new.elf is FRESH (not falsely stale from deleted out/old.elf);
        # out/down.elf IS stale because its direct input out/old.elf is gone!
        rep_after_mv1 = eng.analyze()
        assert [a.artifact_path for a in rep_after_mv1.stale_artifacts] == ["out/down.elf"]
        assert rep_after_mv1.stale_artifacts[0].direct_drifts[0].input_path == "out/old.elf"
        assert rep_after_mv1.stale_artifacts[0].direct_drifts[0].deleted is True
        assert [a.artifact_path for a in eng.impact(["src/a.c"]).fresh_artifacts] == ["out/new.elf"]

        # 3. Edit src/a.c -> out/new.elf MUST become stale (`from src/a.c@v1, now @~1`)!
        _write_via_view(view, "src/a.c", b"int a(void) { return 2; }\n")
        rep_stale = eng.analyze()
        by_art = {a.artifact_path: a for a in rep_stale.stale_artifacts}
        assert "out/new.elf" in by_art
        assert by_art["out/new.elf"].direct_drifts[0].input_path == "src/a.c"
        assert by_art["out/new.elf"].direct_drifts[0].built_from_version == 1

        # 4. Multi-hop rename of an ALREADY-STALE artifact (`mv out/new.elf out/final.elf`) via synthetic
        #    RenameRecord MUST NOT wash away staleness!
        s_mv2 = rec.begin_activity("mv out/new.elf out/final.elf", ".")
        view.rename("out/new.elf", "out/final.elf", pid=100)
        rec.finish_activity(
            s_mv2,
            observation=CommandObservation(
                renamed_paths=(RenameRecord("out/new.elf", "out/final.elf"),),
                exit_code=0,
            ),
        )
        rep_mv2 = eng.analyze()
        by_art2 = {a.artifact_path: a for a in rep_mv2.stale_artifacts}
        assert "out/new.elf" not in by_art2
        assert "out/final.elf" in by_art2
        assert by_art2["out/final.elf"].direct_drifts[0].input_path == "src/a.c"
        assert by_art2["out/final.elf"].direct_drifts[0].built_from_version == 1


def test_publish_then_revert_via_discard_and_content_restore(tmp_path: Path) -> None:
    """Publish -> edit -> rebuild -> selective discard & post-publish content revert accurately
    re-evaluate artifact staleness without losing or inventing lineage."""
    seed = _make_c_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        # Build & publish pub #2: src/a.c@v1 -> out/app.elf@v1
        s1 = rec.begin_activity("cc src/a.c -o out/app.elf", ".")
        _write_via_view(view, "out/app.elf", b"\x7fELF-PUB-V1")
        rec.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/a.c",), write_paths=("out/app.elf",), exit_code=0),
        )
        assert publish(store, "w1", "pub v1", boundary=view).state == "published"

        # Edit src/a.c and rebuild out/app.elf -> draft V2 (fresh)
        _write_via_view(view, "src/a.c", b"int a(void) { return 2; }\n")
        s2 = rec.begin_activity("cc src/a.c -o out/app.elf", ".")
        _write_via_view(view, "out/app.elf", b"\x7fELF-DRAFT-V2")
        rec.finish_activity(
            s2,
            observation=CommandObservation(read_paths=("src/a.c",), write_paths=("out/app.elf",), exit_code=0),
        )
        assert eng.analyze().is_fresh is True

        # Discard ONLY out/app.elf -> reverts to @v1 (built from src/a.c@v1), while src/a.c is @~1 -> STALE!
        discard(store, "w1", ["out/app.elf"], note="bad draft bin", boundary=view)
        rep_disc_art = eng.analyze()
        assert [a.artifact_path for a in rep_disc_art.stale_artifacts] == ["out/app.elf"]
        assert rep_disc_art.stale_artifacts[0].producer_act_id == s1.act_id

        # Now discard src/a.c too -> both back at pub #2 -> FRESH!
        discard(store, "w1", ["src/a.c"], boundary=view)
        assert eng.analyze().is_fresh is True

        # Publish src/a.c@v2 (pub #3) without rebuilding out/app.elf -> stale, then revert src/a.c
        # back to v1's exact bytes -> content-equivalent -> FRESH!
        _write_via_view(view, "src/a.c", b"int a(void) { return 3; }\n")
        assert publish(store, "w1", "pub src v2", boundary=view).state == "published"
        assert [a.artifact_path for a in eng.analyze().stale_artifacts] == ["out/app.elf"]

        _write_via_view(view, "src/a.c", b"int a(void) { return 1; }\n")
        assert eng.analyze().is_fresh is True


# ===========================================================================
# 4. Same-command write-then-read, temp-copy, pipe-to-pipe, redirects & partial
# ===========================================================================


def test_same_command_write_then_read_temp_copy_and_pipe_to_pipe_provenance(tmp_path: Path) -> None:
    """Verify OS-level causal propagation for:
    (a) same-command write-then-read without self-staleness,
    (b) external /tmp temp-copy propagation,
    (c) 3-stage pipe-to-pipe splice propagation isolated from unrelated sequential reads,
    (d) O_TRUNC reset vs O_APPEND union."""
    seed = _make_c_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        # (a) Same-command write-then-read: gen src/in.txt > out/mid.a && link out/mid.a -o out/app.elf
        s_wtr = rec.begin_activity("sh -c 'gen src/in.txt > out/mid.a && link out/mid.a -o out/app.elf'", ".")
        _write_via_view(view, "out/mid.a", b"!<arch>\nWTR-MID")
        _write_via_view(view, "out/app.elf", b"\x7fELF-WTR-APP")
        ev_wtr = [
            TraceEventFrame(kind=TraceEventKind.CMD_START, ts_ns=100, pid=100, cmd="sh", cwd="/ws", schema_version=PF_TRACE_SCHEMA_VERSION),
            TraceEventFrame(kind=TraceEventKind.EXEC, ts_ns=110, pid=101, ppid=100, tgid=101, path="/bin/gen", cwd="/ws", schema_version=PF_TRACE_SCHEMA_VERSION),
            *_read_ev(112, 101, "/ws/src/in.txt"),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=115, pid=101, ppid=100, tgid=101, path="/ws/out/mid.a", mode=AccessMode.TRUNCATE, schema_version=PF_TRACE_SCHEMA_VERSION),
            TraceEventFrame(kind=TraceEventKind.PROC_EXIT, ts_ns=120, pid=101, ppid=100, tgid=101, exit_code=0, schema_version=PF_TRACE_SCHEMA_VERSION),
            TraceEventFrame(kind=TraceEventKind.EXEC, ts_ns=130, pid=102, ppid=100, tgid=102, path="/bin/link", cwd="/ws", schema_version=PF_TRACE_SCHEMA_VERSION),
            *_read_ev(135, 102, "/ws/out/mid.a"),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=140, pid=102, ppid=100, tgid=102, path="/ws/out/app.elf", mode=AccessMode.TRUNCATE, schema_version=PF_TRACE_SCHEMA_VERSION),
            TraceEventFrame(kind=TraceEventKind.PROC_EXIT, ts_ns=150, pid=102, ppid=100, tgid=102, exit_code=0, schema_version=PF_TRACE_SCHEMA_VERSION),
            TraceEventFrame(kind=TraceEventKind.CMD_END, ts_ns=160, pid=100, exit_code=0, duration_ms=1, schema_version=PF_TRACE_SCHEMA_VERSION),
        ]
        rec.finish_activity(s_wtr, events=ev_wtr, workspace_root="/ws")
        assert eng.analyze().is_fresh is True

        # (b) External temp-copy: cp src/in.txt /tmp/stage.tmp && pack /tmp/stage.tmp > out/from_tmp.elf
        s_tmp = rec.begin_activity("sh -c 'cp src/in.txt /tmp/stage.tmp && pack /tmp/stage.tmp > out/from_tmp.elf'", ".")
        _write_via_view(view, "out/from_tmp.elf", b"\x7fELF-TMP")
        ev_tmp = [
            TraceEventFrame(kind=TraceEventKind.CMD_START, ts_ns=200, pid=200, cmd="sh", cwd="/ws", schema_version=PF_TRACE_SCHEMA_VERSION),
            TraceEventFrame(kind=TraceEventKind.EXEC, ts_ns=210, pid=201, ppid=200, tgid=201, path="/bin/cp", cwd="/ws", schema_version=PF_TRACE_SCHEMA_VERSION),
            *_read_ev(212, 201, "/ws/src/in.txt", ppid=200),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=215, pid=201, ppid=200, tgid=201, path="/tmp/stage.tmp", mode=AccessMode.TRUNCATE, schema_version=PF_TRACE_SCHEMA_VERSION),
            TraceEventFrame(kind=TraceEventKind.PROC_EXIT, ts_ns=220, pid=201, ppid=200, tgid=201, exit_code=0, schema_version=PF_TRACE_SCHEMA_VERSION),
            TraceEventFrame(kind=TraceEventKind.EXEC, ts_ns=230, pid=202, ppid=200, tgid=202, path="/bin/pack", cwd="/ws", schema_version=PF_TRACE_SCHEMA_VERSION),
            *_read_ev(235, 202, "/tmp/stage.tmp", ppid=200),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=240, pid=202, ppid=200, tgid=202, path="/ws/out/from_tmp.elf", mode=AccessMode.TRUNCATE, schema_version=PF_TRACE_SCHEMA_VERSION),
            TraceEventFrame(kind=TraceEventKind.PROC_EXIT, ts_ns=250, pid=202, ppid=200, tgid=202, exit_code=0, schema_version=PF_TRACE_SCHEMA_VERSION),
            TraceEventFrame(kind=TraceEventKind.CMD_END, ts_ns=260, pid=200, exit_code=0, duration_ms=1, schema_version=PF_TRACE_SCHEMA_VERSION),
        ]
        rec.finish_activity(s_tmp, events=ev_tmp, workspace_root="/ws")

        # (c) 3-stage pipe-to-pipe (with splice on middle stage) preceded by unrelated read of src/unrelated.txt
        s_pipe = rec.begin_activity("sh -c 'cat src/unrelated.txt >/dev/null && cat src/a.c | splice_mid | sink > out/piped.elf'", ".")
        _write_via_view(view, "out/piped.elf", b"\x7fELF-PIPED")
        ev_pipe = [
            TraceEventFrame(kind=TraceEventKind.CMD_START, ts_ns=300, pid=300, cmd="sh", cwd="/ws", schema_version=PF_TRACE_SCHEMA_VERSION),
            # Unrelated earlier command reading src/unrelated.txt
            TraceEventFrame(kind=TraceEventKind.EXEC, ts_ns=305, pid=301, ppid=300, tgid=301, path="/bin/cat", cwd="/ws", schema_version=PF_TRACE_SCHEMA_VERSION),
            *_read_ev(306, 301, "/ws/src/unrelated.txt", ppid=300),
            TraceEventFrame(kind=TraceEventKind.PROC_EXIT, ts_ns=309, pid=301, ppid=300, tgid=301, exit_code=0, schema_version=PF_TRACE_SCHEMA_VERSION),
            # Create pipe1 and pipe2
            TraceEventFrame(kind=TraceEventKind.PIPE, ts_ns=310, pid=300, ppid=1, tgid=300, extra={"pipe_id": 1, "direction": "create", "count": 0, "start": 310}, schema_version=PF_TRACE_SCHEMA_VERSION),
            TraceEventFrame(kind=TraceEventKind.PIPE, ts_ns=311, pid=300, ppid=1, tgid=300, extra={"pipe_id": 2, "direction": "create", "count": 0, "start": 311}, schema_version=PF_TRACE_SCHEMA_VERSION),
            # Stage 1: reads src/a.c, writes pipe1
            TraceEventFrame(kind=TraceEventKind.EXEC, ts_ns=312, pid=310, ppid=300, tgid=310, path="/bin/cat", cwd="/ws", schema_version=PF_TRACE_SCHEMA_VERSION),
            *_read_ev(314, 310, "/ws/src/a.c", ppid=300),
            TraceEventFrame(kind=TraceEventKind.PIPE, ts_ns=318, pid=310, ppid=300, tgid=310, extra={"pipe_id": 1, "direction": "write", "count": 10, "start": 316}, schema_version=PF_TRACE_SCHEMA_VERSION),
            # Stage 2: pipe-to-pipe splice (same pid/start/ts_ns/count on read pipe1 & write pipe2)
            TraceEventFrame(kind=TraceEventKind.EXEC, ts_ns=313, pid=311, ppid=300, tgid=311, path="/bin/splice_mid", cwd="/ws", schema_version=PF_TRACE_SCHEMA_VERSION),
            TraceEventFrame(kind=TraceEventKind.PIPE, ts_ns=322, pid=311, ppid=300, tgid=311, extra={"pipe_id": 1, "direction": "read", "count": 10, "start": 320}, schema_version=PF_TRACE_SCHEMA_VERSION),
            TraceEventFrame(kind=TraceEventKind.PIPE, ts_ns=322, pid=311, ppid=300, tgid=311, extra={"pipe_id": 2, "direction": "write", "count": 10, "start": 320}, schema_version=PF_TRACE_SCHEMA_VERSION),
            # Stage 3: reads pipe2, writes out/piped.elf
            TraceEventFrame(kind=TraceEventKind.EXEC, ts_ns=314, pid=312, ppid=300, tgid=312, path="/bin/sink", cwd="/ws", schema_version=PF_TRACE_SCHEMA_VERSION),
            TraceEventFrame(kind=TraceEventKind.PIPE, ts_ns=326, pid=312, ppid=300, tgid=312, extra={"pipe_id": 2, "direction": "read", "count": 10, "start": 324}, schema_version=PF_TRACE_SCHEMA_VERSION),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=328, pid=312, ppid=300, tgid=312, path="/ws/out/piped.elf", mode=AccessMode.TRUNCATE, schema_version=PF_TRACE_SCHEMA_VERSION),
            TraceEventFrame(kind=TraceEventKind.PROC_EXIT, ts_ns=330, pid=310, ppid=300, tgid=310, exit_code=0, schema_version=PF_TRACE_SCHEMA_VERSION),
            TraceEventFrame(kind=TraceEventKind.PROC_EXIT, ts_ns=331, pid=311, ppid=300, tgid=311, exit_code=0, schema_version=PF_TRACE_SCHEMA_VERSION),
            TraceEventFrame(kind=TraceEventKind.PROC_EXIT, ts_ns=332, pid=312, ppid=300, tgid=312, exit_code=0, schema_version=PF_TRACE_SCHEMA_VERSION),
            TraceEventFrame(kind=TraceEventKind.CMD_END, ts_ns=335, pid=300, exit_code=0, duration_ms=1, schema_version=PF_TRACE_SCHEMA_VERSION),
        ]
        rec.finish_activity(s_pipe, events=ev_pipe, workspace_root="/ws")

        # (d) O_TRUNC reset vs O_APPEND union in a single command
        s_red = rec.begin_activity("sh -c 'cat src/a.c > out/trunc.elf && cat src/b.c > out/trunc.elf && cat src/a.c > out/append.elf && cat src/b.c >> out/append.elf'", ".")
        _write_via_view(view, "out/trunc.elf", b"\x7fELF-TRUNC")
        _write_via_view(view, "out/append.elf", b"\x7fELF-APPEND")
        ev_red = [
            TraceEventFrame(kind=TraceEventKind.CMD_START, ts_ns=400, pid=400, cmd="sh", cwd="/ws", schema_version=PF_TRACE_SCHEMA_VERSION),
            # trunc.elf: first write from src/a.c, then O_TRUNC overwrite from src/b.c
            TraceEventFrame(kind=TraceEventKind.EXEC, ts_ns=410, pid=401, ppid=400, tgid=401, path="/bin/cat", cwd="/ws", schema_version=PF_TRACE_SCHEMA_VERSION),
            *_read_ev(411, 401, "/ws/src/a.c", ppid=400),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=413, pid=401, ppid=400, tgid=401, path="/ws/out/trunc.elf", mode=AccessMode.TRUNCATE, schema_version=PF_TRACE_SCHEMA_VERSION),
            TraceEventFrame(kind=TraceEventKind.PROC_EXIT, ts_ns=415, pid=401, ppid=400, tgid=401, exit_code=0, schema_version=PF_TRACE_SCHEMA_VERSION),
            TraceEventFrame(kind=TraceEventKind.EXEC, ts_ns=420, pid=402, ppid=400, tgid=402, path="/bin/cat", cwd="/ws", schema_version=PF_TRACE_SCHEMA_VERSION),
            *_read_ev(421, 402, "/ws/src/b.c", ppid=400),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=423, pid=402, ppid=400, tgid=402, path="/ws/out/trunc.elf", mode=AccessMode.TRUNCATE, schema_version=PF_TRACE_SCHEMA_VERSION),
            TraceEventFrame(kind=TraceEventKind.PROC_EXIT, ts_ns=425, pid=402, ppid=400, tgid=402, exit_code=0, schema_version=PF_TRACE_SCHEMA_VERSION),
            # append.elf: first O_TRUNC from src/a.c, then O_APPEND (AccessMode.WRITE) from src/b.c
            TraceEventFrame(kind=TraceEventKind.EXEC, ts_ns=430, pid=403, ppid=400, tgid=403, path="/bin/cat", cwd="/ws", schema_version=PF_TRACE_SCHEMA_VERSION),
            *_read_ev(431, 403, "/ws/src/a.c", ppid=400),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=433, pid=403, ppid=400, tgid=403, path="/ws/out/append.elf", mode=AccessMode.TRUNCATE, schema_version=PF_TRACE_SCHEMA_VERSION),
            TraceEventFrame(kind=TraceEventKind.PROC_EXIT, ts_ns=435, pid=403, ppid=400, tgid=403, exit_code=0, schema_version=PF_TRACE_SCHEMA_VERSION),
            TraceEventFrame(kind=TraceEventKind.EXEC, ts_ns=440, pid=404, ppid=400, tgid=404, path="/bin/cat", cwd="/ws", schema_version=PF_TRACE_SCHEMA_VERSION),
            *_read_ev(441, 404, "/ws/src/b.c", ppid=400),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=443, pid=404, ppid=400, tgid=404, path="/ws/out/append.elf", mode=AccessMode.WRITE, schema_version=PF_TRACE_SCHEMA_VERSION),
            TraceEventFrame(kind=TraceEventKind.PROC_EXIT, ts_ns=445, pid=404, ppid=400, tgid=404, exit_code=0, schema_version=PF_TRACE_SCHEMA_VERSION),
            TraceEventFrame(kind=TraceEventKind.CMD_END, ts_ns=450, pid=400, exit_code=0, duration_ms=1, schema_version=PF_TRACE_SCHEMA_VERSION),
        ]
        rec.finish_activity(s_red, events=ev_red, workspace_root="/ws")

        # Verify exact causal upstream edges:
        assert eng.analyze().is_fresh is True
        # Mutating src/unrelated.txt must NOT stale out/piped.elf
        _write_via_view(view, "src/unrelated.txt", b"unrelated v2\n")
        assert eng.analyze().is_fresh is True

        # Mutating src/in.txt stales out/mid.a, out/app.elf, and out/from_tmp.elf!
        _write_via_view(view, "src/in.txt", b"input v2\n")
        stale_after_in = {a.artifact_path for a in eng.analyze().stale_artifacts}
        assert stale_after_in == {"out/mid.a", "out/app.elf", "out/from_tmp.elf"}

        # Mutating src/a.c stales out/piped.elf and out/append.elf, but NOT out/trunc.elf (reset by O_TRUNC)!
        _write_via_view(view, "src/a.c", b"int a(void) { return 9; }\n")
        stale_after_a = {a.artifact_path for a in eng.analyze().stale_artifacts}
        assert "out/piped.elf" in stale_after_a
        assert "out/append.elf" in stale_after_a
        assert "out/trunc.elf" not in stale_after_a

        # Mutating src/b.c stales out/trunc.elf too!
        _write_via_view(view, "src/b.c", b"int b(void) { return 9; }\n")
        assert "out/trunc.elf" in {a.artifact_path for a in eng.analyze().stale_artifacts}


def test_partial_artifact_evidence_surfaces_in_unknown_coverage(tmp_path: Path) -> None:
    """An artifact built under partial observation (e.g. mmap-only read observation without proven
    read bytes) surfaces an explicit artifact gap in `unknown_coverage` rather than hiding it."""
    seed = _make_c_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        s1 = rec.begin_activity("mmap-builder src/a.c -o out/mapped.elf", ".")
        _write_via_view(view, "out/mapped.elf", b"\x7fELF-MAPPED")
        ev_map = [
            TraceEventFrame(kind=TraceEventKind.CMD_START, ts_ns=10, pid=500, cmd="mmap-builder", cwd="/ws", schema_version=PF_TRACE_SCHEMA_VERSION),
            TraceEventFrame(kind=TraceEventKind.EXEC, ts_ns=11, pid=501, ppid=500, tgid=501, path="/bin/mmap-builder", cwd="/ws", schema_version=PF_TRACE_SCHEMA_VERSION),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=12, pid=501, ppid=500, tgid=501, path="/ws/src/a.c", mode=AccessMode.READ, extra={"fd": 3}, schema_version=PF_TRACE_SCHEMA_VERSION),
            TraceEventFrame(kind=TraceEventKind.MAP, ts_ns=13, pid=501, ppid=500, tgid=501, path="/ws/src/a.c", extra={"fd": 3}, schema_version=PF_TRACE_SCHEMA_VERSION),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=15, pid=501, ppid=500, tgid=501, path="/ws/out/mapped.elf", mode=AccessMode.TRUNCATE, schema_version=PF_TRACE_SCHEMA_VERSION),
            TraceEventFrame(kind=TraceEventKind.PROC_EXIT, ts_ns=16, pid=501, ppid=500, tgid=501, exit_code=0, schema_version=PF_TRACE_SCHEMA_VERSION),
            TraceEventFrame(kind=TraceEventKind.CMD_END, ts_ns=17, pid=500, exit_code=0, duration_ms=1, schema_version=PF_TRACE_SCHEMA_VERSION),
        ]
        act_rec = rec.finish_activity(s1, events=ev_map, workspace_root="/ws")
        assert act_rec.input_completeness == InputCompleteness.PARTIAL

        rep = eng.analyze()
        art_gaps = [u for u in rep.unknown_coverage if u.target_kind == "artifact"]
        assert len(art_gaps) == 1
        assert art_gaps[0].target_id == "out/mapped.elf"
        assert art_gaps[0].input_completeness == InputCompleteness.PARTIAL
        assert art_gaps[0].reason == "partial_inputs"

        imp = eng.impact(["out/mapped.elf"])
        assert [u.target_id for u in imp.unknown_coverage if u.target_kind == "artifact"] == ["out/mapped.elf"]
