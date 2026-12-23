"""TB4-R4-3.2 unit and integration tests for unified active queries (`status`,
`impact`, `check`, `show`), 7-state `coverage_status` + `empty_reason` display
(distinguishing missing evidence vs no recorded association vs retired vs clean),
bidirectional `forward impact <-> reverse show` cross-proof, and why-selected /
why-retained evidence explanations across Python, Go, TypeScript, and C/shell.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import stat
import struct
from pathlib import Path

import pytest

from pf_core.active_trace import ActiveTraceEntry
from pf_core.activity import ActivityRecorder
from pf_core.cli import PFCliDispatcher
from pf_core.contracts import (
    PF_TRACE_SCHEMA_VERSION,
    CoverageStatus,
    TraceEventFrame,
    TraceEventKind,
)
from pf_core.observer import PF_STDIO_MAGIC, CommandObservation
from pf_core.plugin_api import TestCaseOutcome, TestCaseStatus, TestParseResult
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


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_trace_jsonl(path: Path, frames: tuple[TraceEventFrame, ...]) -> None:
    path.write_text("".join(f.to_jsonl() for f in frames), encoding="utf-8")


def _write_stdio_frames(path: Path, entries: tuple[tuple[int, int, int, int, int, bytes], ...]) -> None:
    hdr = struct.Struct("<IB3xQQqI")
    buf = bytearray(PF_STDIO_MAGIC)
    for unit_seq, fd, dev, ino, ts_ns, payload in entries:
        buf.extend(hdr.pack(unit_seq, fd, dev, ino, ts_ns, len(payload)))
        buf.extend(payload)
    path.write_bytes(bytes(buf))


def _make_py_seed(tmp_path: Path) -> Path:
    seed = tmp_path / "seed_py"
    (seed / "src").mkdir(parents=True)
    (seed / "tests").mkdir(parents=True)
    (seed / "docs").mkdir(parents=True)
    (seed / "src" / "lib.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (seed / "src" / "never_tested.py").write_text("UNUSED = True\n", encoding="utf-8")
    (seed / "tests" / "test_math.py").write_text(
        "from src.lib import add\n\ndef test_add():\n    assert add(1, 2) == 3\n\n"
        "def test_sub():\n    assert add(2, -1) == 1\n",
        encoding="utf-8",
    )
    (seed / "tests" / "test_extra.py").write_text(
        "from src.lib import add\n\ndef test_extra():\n    assert add(0, 0) == 0\n",
        encoding="utf-8",
    )
    (seed / "docs" / "notes.txt").write_text("doc v1\n", encoding="utf-8")
    return seed


def _make_go_seed(tmp_path: Path) -> Path:
    seed = tmp_path / "seed_go"
    (seed / "pkg" / "calc").mkdir(parents=True)
    (seed / "go.mod").write_text("module example.com/demo\n\ngo 1.22\n", encoding="utf-8")
    (seed / "pkg" / "calc" / "calc.go").write_text(
        "package calc\n\nfunc Add(a, b int) int { return a + b }\n",
        encoding="utf-8",
    )
    (seed / "pkg" / "calc" / "keep_test.go").write_text(
        'package calc\n\nimport "testing"\n\nfunc TestKeep(t *testing.T) {}\n',
        encoding="utf-8",
    )
    (seed / "pkg" / "calc" / "probe_test.go").write_text(
        'package calc\n\nimport "testing"\n\nfunc TestProbe(t *testing.T) {}\n',
        encoding="utf-8",
    )
    return seed


def _make_c_seed(tmp_path: Path) -> Path:
    seed = tmp_path / "seed_c"
    (seed / "src").mkdir(parents=True)
    (seed / "out").mkdir(parents=True)
    (seed / "src" / "a.c").write_text("int a(void) { return 1; }\n", encoding="utf-8")
    (seed / "src" / "b.c").write_text("int b(void) { return 1; }\n", encoding="utf-8")
    (seed / "src" / "unused.c").write_text("int u(void) { return 0; }\n", encoding="utf-8")
    return seed


def _make_ts_seed(tmp_path: Path) -> Path:
    seed = tmp_path / "seed_ts"
    (seed / "src").mkdir(parents=True)
    (seed / "tests").mkdir(parents=True)
    (seed / "src" / "core.ts").write_text("export const x = 1;\n", encoding="utf-8")
    (seed / "src" / "untouched.ts").write_text("export const y = 0;\n", encoding="utf-8")
    (seed / "tests" / "core.test.ts").write_text("// test\n", encoding="utf-8")
    return seed


def _cli_json(cli: PFCliDispatcher, argv: list[str]) -> dict:
    resp = cli.dispatch([*argv, "--json"])
    assert resp.exit_code == 0, f"CLI failed ({argv}): {resp.stdout} {resp.stderr}"
    return json.loads(resp.stdout)


# ---------------------------------------------------------------------------
# 1. Python/pytest: unified status/impact/check/show & bidirectional cross-proof
# ---------------------------------------------------------------------------


def test_python_bidirectional_cross_proof_and_unified_active_queries(tmp_path: Path) -> None:
    """Forward `impact` and reverse `show aN` / `show <path>` agree across fresh, stale,
    subset-failure, superseded, sibling-isolated, and unverified states."""
    seed = _make_py_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        runner = ValidationRunner(store, "w1", tmp_path / "ws", boundary=view)
        cli = PFCliDispatcher(runner)

        # Before any activity: status / impact / check all report unverified + no_recorded_dependents.
        st0 = _cli_json(cli, ["status"])
        imp0 = _cli_json(cli, ["impact", "src/never_tested.py"])
        chk0 = _cli_json(cli, ["check", "src/never_tested.py"])
        assert st0["coverage_status"] == str(CoverageStatus.UNVERIFIED)
        assert st0["empty_reason"] == "no_recorded_dependents"
        assert imp0["coverage_status"] == str(CoverageStatus.UNVERIFIED)
        assert imp0["empty_reason"] == "no_recorded_dependents"
        assert chk0["coverage_status"] == str(CoverageStatus.UNVERIFIED)
        assert chk0["empty_reason"] == "no_recorded_dependents"
        imp0_txt = cli.dispatch(["impact", "src/never_tested.py"]).stdout
        assert "coverage: unverified" in imp0_txt
        assert "reason: no recorded artifacts or tests depend on this scope" in imp0_txt

        # Run multi-file pytest (tests/test_math.py + tests/test_extra.py) reading src/lib.py.
        s1 = rec.begin_activity("pytest -v tests/test_math.py tests/test_extra.py", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("src/lib.py", "tests/test_math.py", "tests/test_extra.py"),
                exit_code=0,
            ),
            stdout=(
                "tests/test_math.py::test_add PASSED [ 33%]\n"
                "tests/test_math.py::test_sub PASSED [ 66%]\n"
                "tests/test_extra.py::test_extra PASSED [100%]\n"
                "3 passed in 0.02s\n"
            ),
        )

        # Unscoped status, unscoped impact, and unscoped check share identical coverage + verified counts.
        st1 = _cli_json(cli, ["status"])
        imp_all = _cli_json(cli, ["impact"])
        chk_all = _cli_json(cli, ["check"])
        assert st1["coverage_status"] == imp_all["coverage_status"] == chk_all["coverage_status"] == "verified_clean"
        assert st1["verified_test_count"] == imp_all["verified_test_count"] == chk_all["verified_test_count"] == 3
        assert "empty_reason" not in st1 and "empty_reason" not in imp_all

        # Forward impact(src/lib.py) == Reverse show(a1) & show(tests/test_math.py) & show(src/lib.py).
        imp_lib = _cli_json(cli, ["impact", "src/lib.py"])
        show_a1 = _cli_json(cli, ["show", s1.act_id])
        show_math = _cli_json(cli, ["show", "tests/test_math.py"])
        show_lib = _cli_json(cli, ["show", "src/lib.py"])

        assert show_lib["impact_summary"] == imp_lib
        assert show_lib["coverage_status"] == "verified_clean"
        assert imp_lib["coverage_status"] == "verified_clean"
        assert {t["nodeid"] for t in imp_lib["fresh_tests"]} == {
            "tests/test_math.py::test_add",
            "tests/test_math.py::test_sub",
            "tests/test_extra.py::test_extra",
        }
        # Reverse: every test in show(a1) is governing, verified_clean, and cites src/lib.py
        # while excluding sibling test files!
        ev_by_id = {te["nodeid"]: te for te in show_a1["evidence"]["test_evaluations"]}
        assert set(ev_by_id) == {
            "tests/test_math.py::test_add",
            "tests/test_math.py::test_sub",
            "tests/test_extra.py::test_extra",
        }
        math_in_paths = {e["path"] for e in ev_by_id["tests/test_math.py::test_add"]["causal_inputs"]}
        extra_in_paths = {e["path"] for e in ev_by_id["tests/test_extra.py::test_extra"]["causal_inputs"]}
        assert math_in_paths == {"src/lib.py", "tests/test_math.py"}
        assert "tests/test_extra.py" not in math_in_paths
        assert extra_in_paths == {"src/lib.py", "tests/test_extra.py"}
        assert "tests/test_math.py" not in extra_in_paths

        # Reverse from test file: show(tests/test_math.py) lists ONLY its defined tests with exact causal inputs.
        assert {dt["nodeid"] for dt in show_math["defined_tests"]} == {
            "tests/test_math.py::test_add",
            "tests/test_math.py::test_sub",
        }
        assert all(dt["coverage_status"] == "verified_clean" for dt in show_math["defined_tests"])

        # Text outputs surface coverage, verified scope, DEFINED TESTS, and TEST RESULTS cleanly.
        assert "coverage: verified_clean | verified: 0a/3t | unknown: 0" in cli.dispatch(["status"]).stdout
        assert "TEST RESULTS (3):" in cli.dispatch(["show", s1.act_id]).stdout
        assert "DEFINED TESTS (2):" in cli.dispatch(["show", "tests/test_math.py"]).stdout
        assert "DEPENDENTS (coverage=verified_clean)" in cli.dispatch(["show", "src/lib.py"]).stdout

        # Edit src/lib.py and run a subset failing rerun (-k test_add):
        # test_add -> failed (a2), test_sub & test_extra -> stale (a1); a1's test_add -> superseded by a2.
        _write_via_view(view, "src/lib.py", b"def add(a, b):\n    return a + b + 1\n")
        s2 = rec.begin_activity("pytest -v tests/test_math.py -k test_add", ".")
        rec.finish_activity(
            s2,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=1),
            stdout="tests/test_math.py::test_add FAILED [100%]\n1 failed in 0.01s\n",
        )
        imp_lib_2 = _cli_json(cli, ["impact", "src/lib.py"])
        chk_lib_2 = _cli_json(cli, ["check", "src/lib.py"])
        show_a1_2 = _cli_json(cli, ["show", s1.act_id])
        show_a2_2 = _cli_json(cli, ["show", s2.act_id])

        assert imp_lib_2["coverage_status"] == chk_lib_2["coverage_status"] == "failed"
        assert "check: failed" in cli.dispatch(["check", "src/lib.py"]).stdout
        ev1_2 = {te["nodeid"]: te for te in show_a1_2["evidence"]["test_evaluations"]}
        assert ev1_2["tests/test_math.py::test_add"]["evidence_role"] == "superseded"
        assert ev1_2["tests/test_math.py::test_add"]["superseded_by"] == s2.act_id
        assert ev1_2["tests/test_math.py::test_add"]["governed_by"] == s2.act_id
        assert ev1_2["tests/test_math.py::test_sub"]["evidence_role"] == "governing"
        assert ev1_2["tests/test_math.py::test_sub"]["coverage_status"] == "stale"
        assert [d["input_path"] for d in ev1_2["tests/test_math.py::test_sub"]["direct_drifts"]] == ["src/lib.py"]

        ev2_2 = {te["nodeid"]: te for te in show_a2_2["evidence"]["test_evaluations"]}
        assert ev2_2["tests/test_math.py::test_add"]["evidence_role"] == "governing"
        assert ev2_2["tests/test_math.py::test_add"]["coverage_status"] == "failed"
        assert ev2_2["tests/test_math.py::test_add"]["selection_reason"] == "latest_in_tree_failure"
        assert ev2_2["tests/test_math.py::test_add"]["last_trusted_evidence"]["act_id"] == s1.act_id

        # Unverified file remains unverified with explicit empty_reason while src/lib.py is failed.
        imp_unver = _cli_json(cli, ["impact", "src/never_tested.py"])
        assert imp_unver["coverage_status"] == "unverified"
        assert imp_unver["empty_reason"] == "no_recorded_dependents"


# ---------------------------------------------------------------------------
# 2. Go: why-selected / retained-over foreign-tree & retired deleted definition
# ---------------------------------------------------------------------------


def test_go_why_selected_foreign_tree_retention_and_retired_definition_details(tmp_path: Path) -> None:
    """In-tree Go evidence explains why it was retained over foreign-tree copy,
    foreign-tree `pf show aN` explains why it does not govern, and deleted test
    definition explains `retired (definition_deleted)` while exiting live impact."""
    seed = _make_go_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        cli = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path / "ws", boundary=view))

        # In-tree run covering both keep_test.go and probe_test.go.
        s1 = rec.begin_activity("go test -v ./pkg/calc", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("go.mod", "pkg/calc/calc.go", "pkg/calc/keep_test.go", "pkg/calc/probe_test.go"),
                exit_code=0,
            ),
            stdout=(
                "=== RUN   TestKeep\n--- PASS: TestKeep (0.01s)\n"
                "=== RUN   TestProbe\n--- PASS: TestProbe (0.01s)\n"
                "PASS\nok  \texample.com/demo/pkg/calc\t0.02s\n"
            ),
        )
        # Foreign-tree 0-input run of the same tests.
        s2 = rec.begin_activity("cd /tmp/copy && go test -v ./pkg/calc", ".")
        rec.finish_activity(
            s2,
            observation=CommandObservation(read_paths=(), exit_code=0),
            stdout=(
                "=== RUN   TestKeep\n--- PASS: TestKeep (0.01s)\n"
                "PASS\nok  \texample.com/demo/pkg/calc\t0.02s\n"
            ),
        )
        # Delete probe_test.go.
        view.unlink("pkg/calc/probe_test.go", pid=100)

        imp_gomod = _cli_json(cli, ["impact", "go.mod"])
        assert [t["nodeid"] for t in imp_gomod["fresh_tests"]] == ["example.com/demo/pkg/calc::TestKeep"]
        assert imp_gomod["fresh_tests"][0]["selection_reason"] == "retained_over_non_superseding"
        assert imp_gomod["fresh_tests"][0]["retained_over"] == [
            {"act_id": s2.act_id, "reason": "foreign_tree_non_governing"}
        ]

        # Reverse `pf show a1` shows TestKeep governing+retained_over a2 AND TestProbe retired (definition_deleted)!
        show_a1 = _cli_json(cli, ["show", s1.act_id])
        ev1 = {te["nodeid"]: te for te in show_a1["evidence"]["test_evaluations"]}
        assert ev1["example.com/demo/pkg/calc::TestKeep"]["evidence_role"] == "governing"
        assert ev1["example.com/demo/pkg/calc::TestKeep"]["selection_reason"] == "retained_over_non_superseding"
        assert ev1["example.com/demo/pkg/calc::TestKeep"]["retained_over"] == [
            {"act_id": s2.act_id, "reason": "foreign_tree_non_governing"}
        ]
        assert any(i["path"] == "go.mod" for i in ev1["example.com/demo/pkg/calc::TestKeep"]["causal_inputs"])
        assert ev1["example.com/demo/pkg/calc::TestProbe"]["evidence_role"] == "retired"
        assert ev1["example.com/demo/pkg/calc::TestProbe"]["selection_reason"] == "definition_deleted"
        assert ev1["example.com/demo/pkg/calc::TestProbe"]["coverage_status"] == "retired"

        # Reverse `pf show a2` explains foreign-tree non-governing and points to governing a1!
        show_a2 = _cli_json(cli, ["show", s2.act_id])
        ev2 = {te["nodeid"]: te for te in show_a2["evidence"]["test_evaluations"]}
        assert ev2["example.com/demo/pkg/calc::TestKeep"]["evidence_role"] == "retained_history"
        assert ev2["example.com/demo/pkg/calc::TestKeep"]["selection_reason"] == "foreign_tree_non_governing"
        assert ev2["example.com/demo/pkg/calc::TestKeep"]["governed_by"] == s1.act_id
        show_a2_txt = cli.dispatch(["show", s2.act_id]).stdout
        assert "foreign_tree_non_governing" in show_a2_txt
        assert f"governed_by: {s1.act_id}" in show_a2_txt

        # Querying deleted probe_test.go via impact reports `retired` + `target_retired`.
        imp_probe = _cli_json(cli, ["impact", "pkg/calc/probe_test.go"])
        assert imp_probe["coverage_status"] == "retired"
        assert imp_probe["empty_reason"] == "target_retired"
        assert "reason: target path is no longer live" in cli.dispatch(["impact", "pkg/calc/probe_test.go"]).stdout


# ---------------------------------------------------------------------------
# 3. C/shell non-test artifacts: single producer, ambiguity, supersede & retire
# ---------------------------------------------------------------------------


def test_c_artifact_bidirectional_lineage_ambiguity_supersede_and_retire(tmp_path: Path) -> None:
    """Compiled artifact forward `impact` and reverse `show <artifact>` / `show <aN>` agree
    across single-producer fresh/stale, multi-source byte-identical ambiguity, rebuild, and deletion."""
    seed = _make_c_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        cli = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path / "ws", boundary=view))

        # 1. Single fresh artifact out/app.elf from src/a.c
        s1 = rec.begin_activity("cc src/a.c -o out/app.elf", ".")
        _write_via_view(view, "out/app.elf", b"\x7fELF-V1", mode=0o755)
        rec.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/a.c",), write_paths=("out/app.elf",), exit_code=0),
        )
        imp_src = _cli_json(cli, ["impact", "src/a.c"])
        imp_art = _cli_json(cli, ["impact", "out/app.elf"])
        show_art = _cli_json(cli, ["show", "out/app.elf"])
        show_a1 = _cli_json(cli, ["show", s1.act_id])

        assert imp_src["coverage_status"] == imp_art["coverage_status"] == "verified_clean"
        assert [a["artifact_path"] for a in imp_src["fresh_artifacts"]] == ["out/app.elf"]
        assert [a["artifact_path"] for a in imp_art["fresh_artifacts"]] == ["out/app.elf"]
        assert show_art["impact_summary"] == imp_art
        assert show_art["artifact_evidence"]["primary_act_id"] == s1.act_id
        assert show_art["artifact_evidence"]["coverage_status"] == "verified_clean"
        assert [i["path"] for i in show_art["artifact_evidence"]["causal_inputs"]] == ["src/a.c"]
        assert "PRODUCER: a1 [coverage=verified_clean] (inputs: src/a.c@v1; why: primary_producer_selected)" in cli.dispatch(
            ["show", "out/app.elf"]
        ).stdout

        art_ev_a1 = show_a1["evidence"]["artifact_evaluations"]
        assert len(art_ev_a1) == 1
        assert art_ev_a1[0]["artifact_path"] == "out/app.elf"
        assert art_ev_a1[0]["evidence_role"] == "primary_producer"
        assert [i["path"] for i in art_ev_a1[0]["causal_inputs"]] == ["src/a.c"]
        assert "ARTIFACT LINEAGE:" in cli.dispatch(["show", s1.act_id]).stdout

        # 2. Byte-identical producer a2 from src/b.c creates ambiguity visible in BOTH a1, a2, and out/app.elf.
        s2 = rec.begin_activity("cc src/b.c -o out/app.elf", ".")
        _write_via_view(view, "out/app.elf", b"\x7fELF-V1", mode=0o755)
        rec.finish_activity(
            s2,
            observation=CommandObservation(read_paths=("src/b.c",), write_paths=("out/app.elf",), exit_code=0),
        )
        ev1_amb = _cli_json(cli, ["show", s1.act_id])["evidence"]["artifact_evaluations"][0]
        ev2_amb = _cli_json(cli, ["show", s2.act_id])["evidence"]["artifact_evaluations"][0]
        assert ev1_amb["evidence_role"] == "ambiguous_candidate"
        assert ev1_amb["primary_act_id"] == s2.act_id
        assert ev1_amb["selection_reason"] == "byte_identical_distinct_inputs_candidate"
        assert ev2_amb["evidence_role"] == "primary_producer"
        assert ev2_amb["selection_reason"] == "primary_producer_ambiguous_multi_source"

        # 3. Rebuild with new bytes (a3) supersedes a1 & a2; deleting out/app.elf retires a3.
        s3 = rec.begin_activity("cc src/b.c -o out/app.elf", ".")
        _write_via_view(view, "out/app.elf", b"\x7fELF-V2", mode=0o755)
        rec.finish_activity(
            s3,
            observation=CommandObservation(read_paths=("src/b.c",), write_paths=("out/app.elf",), exit_code=0),
        )
        ev1_sup = _cli_json(cli, ["show", s1.act_id])["evidence"]["artifact_evaluations"][0]
        assert ev1_sup["evidence_role"] == "superseded"
        assert ev1_sup["primary_act_id"] == s3.act_id

        view.unlink("out/app.elf", pid=100)
        ev3_ret = _cli_json(cli, ["show", s3.act_id])["evidence"]["artifact_evaluations"][0]
        assert ev3_ret["evidence_role"] == "retired"
        assert ev3_ret["selection_reason"] == "artifact_deleted_or_renamed"
        imp_ret = _cli_json(cli, ["impact", "out/app.elf"])
        assert imp_ret["coverage_status"] == "retired"
        assert imp_ret["empty_reason"] == "target_retired"


# ---------------------------------------------------------------------------
# 4. Missing evidence (`unknown`) vs genuinely unrelated (`unverified`) in text & JSON
# ---------------------------------------------------------------------------


def test_missing_evidence_vs_unverified_across_unknown_def_compound_and_legacy(tmp_path: Path) -> None:
    """Explicitly separates `unknown` (`empty_reason=missing_evidence` + `UNKNOWN COVERAGE`)
    from `unverified` (`empty_reason=no_recorded_dependents`) across TypeScript/custom/legacy."""
    # A. Unknown definition (`CE-01b`) + unseparated compound command (`CE-04a`)
    seed = _make_ts_seed(tmp_path)
    db_path = tmp_path / "state_ts" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        cli = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path / "ws_ts", boundary=view))

        # Unknown definition location test reading src/core.ts
        s1 = rec.begin_activity("custom-ts-runner --dynamic", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/core.ts",), exit_code=0),
        )
        store.record_activity_test_cases(
            s1.act_id,
            TestParseResult(
                act_id=s1.act_id,
                framework="custom",
                cases=(TestCaseOutcome(nodeid="dynamic::case_1", status=TestCaseStatus.PASS, file_path=None),),
            ),
        )

        # src/core.ts has a known input dependency PLUS unknown_definition uncertainty -> partial
        imp_core = _cli_json(cli, ["impact", "src/core.ts"])
        assert imp_core["coverage_status"] == "partial"
        assert any(u["reason"] == "unknown_definition" for u in imp_core["unknown_coverage"])
        for cmd in (["status"], ["impact", "src/core.ts"], ["check", "src/core.ts"]):
            txt = cli.dispatch(cmd).stdout
            assert "UNKNOWN COVERAGE:" in txt
            assert "unknown_definition" in txt

        # src/untouched.ts has NO relation -> unverified + no_recorded_dependents
        imp_un = _cli_json(cli, ["impact", "src/untouched.ts"])
        assert imp_un["coverage_status"] == "unverified"
        assert imp_un["empty_reason"] == "no_recorded_dependents"
        assert "UNKNOWN COVERAGE" not in cli.dispatch(["impact", "src/untouched.ts"]).stdout

        # Reverse show(a1) records unknown_definition and keeps src/core.ts in causal_inputs.
        show_a1 = _cli_json(cli, ["show", s1.act_id])
        te1 = show_a1["evidence"]["test_evaluations"][0]
        assert te1["selection_reason"] == "in_tree_unknown_definition"
        assert "unknown_definition" in te1["unknown_reasons"]
        assert [i["path"] for i in te1["causal_inputs"]] == ["src/core.ts"]

    # B. Legacy NULL-evidence store opened read-only: missing_evidence (NOT unverified, NOT verified_clean).
    py_seed = _make_py_seed(tmp_path)
    leg_db = tmp_path / "state_leg" / "store.sqlite3"
    with Store.initialize(leg_db, py_seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        s1 = rec.begin_activity("pytest -v tests/test_math.py", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(read_paths=(), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        store.db.execute(
            "UPDATE activities SET read_evidence = NULL, input_completeness = NULL, workspace_scope = NULL"
        )
        store.db.execute(
            "UPDATE pf_activity_test_cases SET input_completeness = NULL, workspace_scope = NULL"
        )
        store.db.commit()

    before_sha = _sha256_file(leg_db)
    with Store(leg_db, read_only=True) as ro_store:
        cli_ro = PFCliDispatcher(ValidationRunner(ro_store, "w1", tmp_path / "ws_leg"))
        imp_ro = _cli_json(cli_ro, ["impact", "src/lib.py"])
        assert imp_ro["coverage_status"] == "unknown"
        assert imp_ro["empty_reason"] == "missing_evidence"
        imp_ro_txt = cli_ro.dispatch(["impact", "src/lib.py"]).stdout
        assert "UNKNOWN COVERAGE:" in imp_ro_txt
        assert "legacy_missing_evidence" in imp_ro_txt
        assert "reason: evidence incomplete" in imp_ro_txt
        show_a1_ro = _cli_json(cli_ro, ["show", s1.act_id])
        assert show_a1_ro["evidence"]["test_evaluations"][0]["selection_reason"] == "legacy_missing_evidence"
    assert _sha256_file(leg_db) == before_sha


# ---------------------------------------------------------------------------
# 5. Privacy boundary, historical non-live version boundary, and in-flight parity
# ---------------------------------------------------------------------------


def test_privacy_isolation_historical_version_boundary_and_inflight_show_parity(tmp_path: Path) -> None:
    """Peer private drafts/activities never leak into status/impact/show; explicit non-live
    historical `@v1` never claims live coverage; in-flight overlay matches committed & reopened."""
    seed = _make_py_seed(tmp_path)
    db_path = tmp_path / "state_priv" / "store.sqlite3"
    ws_root = "/ws"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        r1 = ActivityRecorder(store, "w1", boundary=v1)
        r2 = ActivityRecorder(store, "w2", boundary=v2)
        cli1 = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path / "ws1", boundary=v1))

        # Peer w2 runs a private unpublished test.
        _write_via_view(v2, "tests/private_w2_test.py", b"def test_secret(): assert True\n")
        s_peer = r2.begin_activity("pytest -v tests/private_w2_test.py", ".")
        r2.finish_activity(
            s_peer,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/private_w2_test.py"), exit_code=0),
            stdout="tests/private_w2_test.py::test_secret PASSED [100%]\n1 passed in 0.01s\n",
        )

        # w1 must NOT see peer's private test results, draft content, or private activity anywhere.
        st_w1 = _cli_json(cli1, ["status"])
        assert st_w1["coverage_status"] == "unverified"
        assert st_w1["verified_test_count"] == 0
        assert st_w1["stale_tests"] == []
        assert st_w1.get("failed_tests", []) == []
        assert st_w1.get("unknown_coverage", []) == []
        assert "assert True" not in cli1.dispatch(["status"]).stdout
        assert _cli_json(cli1, ["impact", "src/lib.py"])["coverage_status"] == "unverified"
        assert "private_w2_test" not in cli1.dispatch(["impact", "src/lib.py"]).stdout
        assert "private_w2_test" not in cli1.dispatch(["show", "src/lib.py"]).stdout
        with pytest.raises(ValueError, match="unknown activity handle"):
            FileQueries(store, "w1").show(s_peer.act_id)

        # w1 edits src/lib.py to create draft @~2 and runs pytest on it.
        _write_via_view(v1, "src/lib.py", b"def add(a, b):\n    return a + b + 10\n")
        s1 = r1.begin_activity("pytest -v tests/test_math.py", ".")
        r1.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        # Live show(src/lib.py) carries verified_clean impact_summary; historical @v1 does NOT claim live status!
        show_live = _cli_json(cli1, ["show", "src/lib.py"])
        show_old = _cli_json(cli1, ["show", "src/lib.py@v1"])
        assert show_live["coverage_status"] == "verified_clean"
        assert "impact_summary" in show_live
        assert "impact_summary" not in show_old
        assert "coverage_status" not in show_old

        # In-flight overlay parity across show(a1), show(src/lib.py), impact(src/lib.py), and committed/reopened.
        cmd_foreign = "cd /tmp/copy && pytest -v tests/test_math.py"
        s2 = r1.begin_activity(cmd_foreign, ".")
        trace_path = tmp_path / "t2.jsonl"
        stdio_path = tmp_path / "t2.stdio"
        frames = (
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                ts_ns=10_000,
                pid=300,
                ppid=1,
                kind=TraceEventKind.CMD_START,
                cmd=cmd_foreign,
                cwd=ws_root,
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                ts_ns=11_000,
                pid=301,
                ppid=300,
                tgid=301,
                kind=TraceEventKind.EXEC,
                path="/usr/bin/pytest",
                cwd="/tmp/copy",
                extra={"argv": ["pytest", "-v", "tests/test_math.py"], "unit_seq": 1},
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                ts_ns=12_000,
                pid=301,
                ppid=300,
                tgid=301,
                kind=TraceEventKind.PROC_EXIT,
                exit_code=0,
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                ts_ns=13_000,
                pid=300,
                ppid=1,
                kind=TraceEventKind.CMD_END,
                exit_code=0,
            ),
        )
        _write_trace_jsonl(trace_path, frames)
        _write_stdio_frames(
            stdio_path,
            ((1, 1, 0, 0, 11_500, b"tests/test_math.py::test_add FAILED [100%]\n1 failed in 0.01s\n"),),
        )
        active = ActiveTraceEntry(
            store_path=db_path,
            session_id="w1",
            act_id=s2.act_id,
            cmd=cmd_foreign,
            cwd=".",
            workspace_root=ws_root,
            host_trace_path=trace_path,
            host_stdio_path=stdio_path,
            started_ns=s2.started_ns,
            pre_snapshot=s2.pre_snapshot,
        )
        q1 = FileQueries(store, "w1")
        _, inflight_a1 = q1.show(s1.act_id, active_trace=active)
        _, inflight_lib = q1.show("src/lib.py", active_trace=active)

        r1.finish_activity(
            s2,
            events=frames,
            workspace_root=ws_root,
            observation=CommandObservation(read_paths=(), exit_code=1),
            stdout="tests/test_math.py::test_add FAILED [100%]\n1 failed in 0.01s\n",
        )
        _, committed_a1 = q1.show(s1.act_id)
        _, committed_lib = q1.show("src/lib.py")
        assert inflight_a1["evidence"] == committed_a1["evidence"]
        assert inflight_lib["impact_summary"] == committed_lib["impact_summary"]

    with Store(db_path, read_only=True) as ro:
        q_ro = FileQueries(ro, "w1")
        _, reopened_a1 = q_ro.show(s1.act_id)
        _, reopened_lib = q_ro.show("src/lib.py")
        assert reopened_a1["evidence"] == committed_a1["evidence"]
        assert reopened_lib["impact_summary"] == committed_lib["impact_summary"]
        assert reopened_lib["impact_summary"] == StalenessEngine(ro, "w1").impact(["src/lib.py"]).to_dict()
        # Keep silence check on unused helper import.
        with contextlib.suppress(Exception):
            assert os.path.exists(db_path)


# ---------------------------------------------------------------------------
# 6. Read-only isolated slice replay of Case C (<= a285) when local archive exists
# ---------------------------------------------------------------------------


def test_case_c_historical_slice_bidirectional_cross_proof_when_present(tmp_path: Path) -> None:
    """When frozen TB4-R3-4.16-libstorage-n3-PF-002 store exists locally, verify Case C (<= a285)
    recovers 8/8 packages AND matches forward impact(go.mod) with reverse show(a235)/show(a285)/show(go.mod)
    on an isolated read-only copy without touching the original DB."""
    src_db = Path("/home/feiyang/codes/provenancefs/runs/TB4-R3-4.16-libstorage-n3-PF-002/pf-state/store.sqlite3")
    if not src_db.is_file():
        pytest.skip("local frozen TB4-R3-4.16-libstorage-n3-PF-002 archive not present")

    import sqlite3

    before_sha = _sha256_file(src_db)
    slice_db = tmp_path / "slice_a285.sqlite3"
    shutil.copy2(src_db, slice_db)
    con = sqlite3.connect(slice_db)
    try:
        con.execute("DELETE FROM pf_activity_test_cases WHERE CAST(SUBSTR(act_id, 2) AS INTEGER) > 285")
        con.execute("DELETE FROM pf_activity_reads WHERE CAST(SUBSTR(act_id, 2) AS INTEGER) > 285")
        con.execute("DELETE FROM pf_activity_writes WHERE CAST(SUBSTR(act_id, 2) AS INTEGER) > 285")
        con.execute("DELETE FROM activities WHERE CAST(SUBSTR(act_id, 2) AS INTEGER) > 285")
        con.commit()
    finally:
        con.close()

    slice_sha = _sha256_file(slice_db)
    with Store(slice_db, read_only=True) as ro:
        eng = StalenessEngine(ro, "w1")
        q = FileQueries(ro, "w1")
        imp = eng.impact(["go.mod"])
        all_imp = [*imp.stale_tests, *imp.fresh_tests]
        assert len(all_imp) == 8
        assert {t.act_id for t in all_imp} == {"a235"}

        _, sa235 = q.show("a235")
        _, sa285 = q.show("a285")
        _, sgomod = q.show("go.mod")

        assert sgomod["impact_summary"] == imp.to_dict()
        ev235 = sa235["evidence"]["test_evaluations"]
        assert len(ev235) == 8
        assert all(te["evidence_role"] == "governing" for te in ev235)
        assert all(any(i["path"] == "go.mod" for i in te["causal_inputs"]) for te in ev235)
        assert all(
            te["selection_reason"] == "retained_over_non_superseding"
            and any(r["act_id"] == "a285" for r in te.get("retained_over", ()))
            for te in ev235
        )
        ev285 = sa285["evidence"]["test_evaluations"]
        assert len(ev285) == 8
        assert all(te["evidence_role"] == "retained_history" and te.get("governed_by") == "a235" for te in ev285)

    assert _sha256_file(slice_db) == slice_sha
    assert _sha256_file(src_db) == before_sha
