"""TB4-R4-2.2 unit and integration tests for evidence-backed test definition resolution,
workspace scope binding, subtests, build constraints, same-name packages, foreign copies,
cross-language parser parity, and legacy read-only compatibility.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import stat
import struct
from pathlib import Path

from pf_core.active_trace import ActiveTraceEntry
from pf_core.activity import ActivityRecorder, get_activity
from pf_core.contracts import (
    PF_TRACE_SCHEMA_VERSION,
    AccessMode,
    DefinitionResolution,
    TraceEventFrame,
    TraceEventKind,
    WorkspaceScope,
)
from pf_core.observer import PF_STDIO_MAGIC, CommandObservation
from pf_core.plugin_api import TestCaseOutcome, TestCaseStatus, TestParseContext, TestParseResult
from pf_core.staleness import StalenessEngine
from pf_core.store import Store
from pf_core.view import View
from pf_plugins.test_parsers import (
    CargoTestParserPlugin,
    GoTestParserPlugin,
    JestParserPlugin,
    PytestParserPlugin,
    StandaloneTestScriptPlugin,
    UnittestParserPlugin,
    VitestParserPlugin,
)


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
        'package calc\n\nimport "testing"\n\n'
        'func TestProbe(t *testing.T) { t.Run("sub_a", func(t *testing.T) {}) }\n',
        encoding="utf-8",
    )
    return seed


def _make_rust_seed(tmp_path: Path) -> Path:
    seed = tmp_path / "seed_rs"
    (seed / "src").mkdir(parents=True)
    (seed / "tests").mkdir(parents=True)
    (seed / "Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (seed / "src" / "lib.rs").write_text(
        "pub mod keep;\npub mod extra;\npub fn base() -> i32 { 1 }\n",
        encoding="utf-8",
    )
    (seed / "src" / "keep.rs").write_text(
        "#[cfg(test)]\nmod tests {\n    #[test]\n    fn test_keep() { assert_eq!(crate::base(), 1); }\n}\n",
        encoding="utf-8",
    )
    (seed / "src" / "extra.rs").write_text(
        "#[cfg(test)]\nmod tests {\n    #[test]\n    fn test_extra() { assert_eq!(crate::base(), 1); }\n}\n",
        encoding="utf-8",
    )
    (seed / "tests" / "integ_keep.rs").write_text("#[test]\nfn test_integ_keep() {}\n", encoding="utf-8")
    (seed / "tests" / "integ_drop.rs").write_text("#[test]\nfn test_integ_drop() {}\n", encoding="utf-8")
    return seed


# ---------------------------------------------------------------------------
# 1. Go: deleting one definition does not affect live sibling; subtests & JSON
# ---------------------------------------------------------------------------


def test_go_delete_one_definition_preserves_live_sibling_and_handles_subtests_and_json(
    tmp_path: Path,
) -> None:
    """Deleting one Go test file retires its test + subtests while keeping sibling tests unaffected."""
    seed = _make_go_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        # Run both keep_test.go and probe_test.go (with subtest) in a single `go test -json` run.
        go_json = "\n".join(
            [
                json.dumps({"Action": "run", "Package": "example.com/demo/pkg/calc", "Test": "TestKeep"}),
                json.dumps(
                    {"Action": "pass", "Package": "example.com/demo/pkg/calc", "Test": "TestKeep", "Elapsed": 0.01}
                ),
                json.dumps({"Action": "run", "Package": "example.com/demo/pkg/calc", "Test": "TestProbe"}),
                json.dumps({"Action": "run", "Package": "example.com/demo/pkg/calc", "Test": "TestProbe/sub_a"}),
                json.dumps(
                    {
                        "Action": "pass",
                        "Package": "example.com/demo/pkg/calc",
                        "Test": "TestProbe/sub_a",
                        "Elapsed": 0.005,
                    }
                ),
                json.dumps(
                    {"Action": "pass", "Package": "example.com/demo/pkg/calc", "Test": "TestProbe", "Elapsed": 0.01}
                ),
            ]
        )
        s1 = rec.begin_activity("go test -json ./pkg/calc", ".")
        a1 = rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("go.mod", "pkg/calc/calc.go", "pkg/calc/keep_test.go", "pkg/calc/probe_test.go"),
                exit_code=0,
            ),
            stdout=go_json,
        )
        assert a1.test_result is not None
        by_id = {c.nodeid: c for c in a1.test_result.cases}
        assert by_id["example.com/demo/pkg/calc::TestKeep"].file_path == "pkg/calc/keep_test.go"
        assert (
            by_id["example.com/demo/pkg/calc::TestKeep"].definition_resolution
            == DefinitionResolution.UNIQUE_BUILD_RESOLVED
        )
        assert by_id["example.com/demo/pkg/calc::TestProbe"].file_path == "pkg/calc/probe_test.go"
        assert by_id["example.com/demo/pkg/calc::TestProbe/sub_a"].file_path == "pkg/calc/probe_test.go"
        assert (
            by_id["example.com/demo/pkg/calc::TestProbe/sub_a"].definition_resolution
            == DefinitionResolution.UNIQUE_BUILD_RESOLVED
        )
        assert by_id["example.com/demo/pkg/calc::TestKeep"].workspace_scope == WorkspaceScope.IN_TREE

        # Delete ONLY probe_test.go: TestProbe & TestProbe/sub_a exit; TestKeep stays completely clean!
        view.unlink("pkg/calc/probe_test.go", pid=100)
        rep_after_delete = eng.analyze()
        assert rep_after_delete.stale_tests == ()
        assert rep_after_delete.unknown_coverage == ()
        imp_calc_clean = eng.impact(["pkg/calc/calc.go"])
        assert [t.nodeid for t in imp_calc_clean.fresh_tests] == ["example.com/demo/pkg/calc::TestKeep"]
        assert imp_calc_clean.stale_tests == ()

        # Now mutate calc.go: ONLY live sibling TestKeep becomes stale (citing calc.go, NOT probe_test.go).
        _write_via_view(view, "pkg/calc/calc.go", b"package calc\n\nfunc Add(a, b int) int { return a + b + 1 }\n")
        rep_after_edit = eng.analyze()
        assert [t.nodeid for t in rep_after_edit.stale_tests] == ["example.com/demo/pkg/calc::TestKeep"]
        assert {d.input_path for d in rep_after_edit.stale_tests[0].direct_drifts} == {"pkg/calc/calc.go"}
        assert (
            rep_after_edit.stale_tests[0].definition_resolution
            == DefinitionResolution.UNIQUE_BUILD_RESOLVED
        )

        # Historical activity a1 preserves all three original case outcomes intact.
        hist = get_activity(store, a1.act_id)
        assert hist is not None and hist.test_result is not None
        assert {c.nodeid for c in hist.test_result.cases} == {
            "example.com/demo/pkg/calc::TestKeep",
            "example.com/demo/pkg/calc::TestProbe",
            "example.com/demo/pkg/calc::TestProbe/sub_a",
        }


# ---------------------------------------------------------------------------
# 2. Go: multi-file ambiguity, build constraints, same-name packages, dynamic
# ---------------------------------------------------------------------------


def test_go_multifile_ambiguity_and_dynamic_or_commented_names_stay_unknown(tmp_path: Path) -> None:
    """Multi-file Go ambiguity, receiver methods, comments/strings, and dynamic names stay unknown."""
    seed = tmp_path / "seed_go_ambig"
    (seed / "pkg" / "dup").mkdir(parents=True)
    (seed / "go.mod").write_text("module example.com/demo\n\ngo 1.22\n", encoding="utf-8")
    (seed / "pkg" / "dup" / "code.go").write_text("package dup\n", encoding="utf-8")
    (seed / "pkg" / "dup" / "a_test.go").write_text(
        'package dup\n\nimport "testing"\n\n'
        "func TestDup(t *testing.T) {}\n"
        "// func TestCommented(t *testing.T) {}\n"
        'var s = "func TestInString(t *testing.T) {}"\n'
        "type Suite struct{}\n"
        "func (s *Suite) TestReceiver(t *testing.T) {}\n",
        encoding="utf-8",
    )
    (seed / "pkg" / "dup" / "b_test.go").write_text(
        'package dup\n\nimport "testing"\n\nfunc TestDup(t *testing.T) {}\n',
        encoding="utf-8",
    )

    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        s1 = rec.begin_activity("go test -v ./pkg/dup", ".")
        a1 = rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("go.mod", "pkg/dup/code.go", "pkg/dup/a_test.go", "pkg/dup/b_test.go"),
                exit_code=0,
            ),
            stdout=(
                "=== RUN   TestDup\n"
                "--- PASS: TestDup (0.01s)\n"
                "=== RUN   TestCommented\n"
                "--- PASS: TestCommented (0.01s)\n"
                "=== RUN   TestInString\n"
                "--- PASS: TestInString (0.01s)\n"
                "=== RUN   TestReceiver\n"
                "--- PASS: TestReceiver (0.01s)\n"
                "=== RUN   TestGeneratedDynamic\n"
                "--- PASS: TestGeneratedDynamic (0.01s)\n"
                "PASS\n"
                "ok  \texample.com/demo/pkg/dup\t0.02s\n"
            ),
        )
        assert a1.test_result is not None
        for case in a1.test_result.cases:
            assert case.file_path is None, f"Should not guess file_path for {case.nodeid}"
            assert case.definition_resolution == DefinitionResolution.UNKNOWN

        rep = eng.analyze()
        assert len(rep.unknown_coverage) == 5
        assert all(u.reason == "unknown_definition" for u in rep.unknown_coverage)
        assert all(u.definition_resolution == DefinitionResolution.UNKNOWN for u in rep.unknown_coverage)

        # Impact on code.go surfaces unknown_coverage while preserving known upstream dependency.
        _write_via_view(view, "pkg/dup/code.go", b"package dup // changed\n")
        imp = eng.impact(["pkg/dup/code.go"])
        assert len(imp.unknown_coverage) == 5
        assert all(u.reason == "unknown_definition" for u in imp.unknown_coverage)
        assert len(imp.stale_tests) == 5


def test_go_build_tag_selection_and_uncertain_build_conditions() -> None:
    """Go `//go:build`, legacy `// +build`, GOOS suffixes, license headers, and uncertain tags."""
    plugin = GoTestParserPlugin()
    files = {
        "go.mod": "module example.com/demo\n\ngo 1.22\n",
        "pkg/mode/default_test.go": (
            "/*\n * Multi-line license header\n */\n"
            "//go:build !fast\n\n"
            'package mode\nimport "testing"\nfunc TestMode(t *testing.T) {}\n'
        ),
        "pkg/mode/fast_test.go": (
            "//go:build fast\n\n"
            'package mode\nimport "testing"\nfunc TestMode(t *testing.T) {}\n'
        ),
        "pkg/mode/plat_linux_test.go": (
            'package mode\nimport "testing"\nfunc TestPlat(t *testing.T) {}\n'
        ),
        "pkg/mode/plat_darwin_test.go": (
            'package mode\nimport "testing"\nfunc TestPlat(t *testing.T) {}\n'
        ),
        "pkg/mode/legacy_test.go": (
            "// +build custom\n\n"
            'package mode\nimport "testing"\nfunc TestLegacy(t *testing.T) {}\n'
        ),
        "pkg/mode/cgo_test.go": (
            "//go:build cgo\n\n"
            'package mode\nimport "testing"\nfunc TestCgo(t *testing.T) {}\n'
        ),
        "pkg/mode/ver_test.go": (
            "//go:build go1.23\n\n"
            'package mode\nimport "testing"\nfunc TestVer(t *testing.T) {}\n'
        ),
    }
    read_paths = tuple(files.keys())
    stdout_mode = (
        "=== RUN   TestMode\n--- PASS: TestMode (0.01s)\n"
        "=== RUN   TestPlat\n--- PASS: TestPlat (0.01s)\n"
        "=== RUN   TestCgo\n--- PASS: TestCgo (0.01s)\n"
        "=== RUN   TestVer\n--- PASS: TestVer (0.01s)\n"
        "PASS\nok  \texample.com/demo/pkg/mode\t0.02s\n"
    )

    # 1) Default run (no -tags fast, GOOS=linux): default_test.go and plat_linux_test.go resolve uniquely;
    #    cgo (without CGO_ENABLED) and go1.23 stay unknown!
    res_default = plugin.parse(
        TestParseContext(
            act_id="a1",
            cmd="GOOS=linux go test -v ./pkg/mode",
            read_paths=read_paths,
            stdout=stdout_mode,
            extra={"read_observed_file": files.get},
        )
    )
    assert res_default is not None
    by_def = {c.nodeid: c for c in res_default.cases}
    assert by_def["example.com/demo/pkg/mode::TestMode"].file_path == "pkg/mode/default_test.go"
    assert (
        by_def["example.com/demo/pkg/mode::TestMode"].definition_resolution
        == DefinitionResolution.UNIQUE_BUILD_RESOLVED
    )
    assert by_def["example.com/demo/pkg/mode::TestPlat"].file_path == "pkg/mode/plat_linux_test.go"
    assert by_def["example.com/demo/pkg/mode::TestCgo"].file_path is None
    assert by_def["example.com/demo/pkg/mode::TestCgo"].definition_resolution == DefinitionResolution.UNKNOWN
    assert by_def["example.com/demo/pkg/mode::TestVer"].file_path is None
    assert by_def["example.com/demo/pkg/mode::TestVer"].definition_resolution == DefinitionResolution.UNKNOWN

    # 2) With `-tags fast,custom` and `GOOS=darwin` and `CGO_ENABLED=1`:
    res_fast = plugin.parse(
        TestParseContext(
            act_id="a2",
            cmd="GOOS=darwin CGO_ENABLED=1 go test -v -tags=fast,custom ./pkg/mode",
            read_paths=read_paths,
            stdout=(
                "=== RUN   TestMode\n--- PASS: TestMode (0.01s)\n"
                "=== RUN   TestPlat\n--- PASS: TestPlat (0.01s)\n"
                "=== RUN   TestLegacy\n--- PASS: TestLegacy (0.01s)\n"
                "=== RUN   TestCgo\n--- PASS: TestCgo (0.01s)\n"
                "PASS\nok  \texample.com/demo/pkg/mode\t0.02s\n"
            ),
            extra={"read_observed_file": files.get},
        )
    )
    assert res_fast is not None
    by_fast = {c.nodeid: c for c in res_fast.cases}
    assert by_fast["example.com/demo/pkg/mode::TestMode"].file_path == "pkg/mode/fast_test.go"
    assert by_fast["example.com/demo/pkg/mode::TestPlat"].file_path == "pkg/mode/plat_darwin_test.go"
    assert by_fast["example.com/demo/pkg/mode::TestLegacy"].file_path == "pkg/mode/legacy_test.go"
    assert by_fast["example.com/demo/pkg/mode::TestCgo"].file_path == "pkg/mode/cgo_test.go"


def test_go_same_name_packages_multimodule_and_ambiguous_module_tie() -> None:
    """Multi-module same-name packages resolve uniquely; identical duplicate module names stay unknown."""
    plugin = GoTestParserPlugin()

    # Case A: Two distinct modules in subdirs, both have `pkg/calc/calc_test.go` defining `TestAdd`.
    files_multi = {
        "svc_a/go.mod": "module example.com/svc_a\n\ngo 1.22\n",
        "svc_b/go.mod": "module example.com/svc_b\n\ngo 1.22\n",
        "svc_a/pkg/calc/calc_test.go": 'package calc\nimport "testing"\nfunc TestAdd(t *testing.T) {}\n',
        "svc_b/pkg/calc/calc_test.go": 'package calc\nimport "testing"\nfunc TestAdd(t *testing.T) {}\n',
    }
    res_multi = plugin.parse(
        TestParseContext(
            act_id="a1",
            cmd="go test -v ./...",
            read_paths=tuple(files_multi.keys()),
            stdout=(
                "=== RUN   TestAdd\n--- PASS: TestAdd (0.01s)\nPASS\n"
                "ok  \texample.com/svc_a/pkg/calc\t0.01s\n"
                "=== RUN   TestAdd\n--- PASS: TestAdd (0.01s)\nPASS\n"
                "ok  \texample.com/svc_b/pkg/calc\t0.01s\n"
            ),
            extra={"read_observed_file": files_multi.get},
        )
    )
    assert res_multi is not None
    by_m = {c.nodeid: c for c in res_multi.cases}
    assert by_m["example.com/svc_a/pkg/calc::TestAdd"].file_path == "svc_a/pkg/calc/calc_test.go"
    assert by_m["example.com/svc_b/pkg/calc::TestAdd"].file_path == "svc_b/pkg/calc/calc_test.go"

    # Case B: Two subdirs declare the SAME module path -> ambiguous tie MUST remain unknown!
    files_tie = {
        "copy_a/go.mod": "module example.com/shared\n\ngo 1.22\n",
        "copy_b/go.mod": "module example.com/shared\n\ngo 1.22\n",
        "copy_a/pkg/calc/calc_test.go": 'package calc\nimport "testing"\nfunc TestAdd(t *testing.T) {}\n',
        "copy_b/pkg/calc/calc_test.go": 'package calc\nimport "testing"\nfunc TestAdd(t *testing.T) {}\n',
    }
    res_tie = plugin.parse(
        TestParseContext(
            act_id="a2",
            cmd="go test -v ./pkg/calc",
            read_paths=tuple(files_tie.keys()),
            stdout="=== RUN   TestAdd\n--- PASS: TestAdd (0.01s)\nPASS\nok  \texample.com/shared/pkg/calc\t0.01s\n",
            extra={"read_observed_file": files_tie.get},
        )
    )
    assert res_tie is not None
    assert res_tie.cases[0].file_path is None
    assert res_tie.cases[0].definition_resolution == DefinitionResolution.UNKNOWN


# ---------------------------------------------------------------------------
# 3. Cross-language parity: Rust (cargo_test), Python (pytest/unittest), JS (jest/vitest), Script
# ---------------------------------------------------------------------------


def test_cargo_test_submodule_and_integration_delete_preserves_live_sibling(tmp_path: Path) -> None:
    """Second framework (Rust/cargo): deleting one submodule or integration file leaves siblings intact."""
    seed = _make_rust_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        cargo_out = (
            "     Running unittests src/lib.rs (target/debug/deps/demo-abc)\n"
            "running 2 tests\n"
            "test keep::tests::test_keep ... ok\n"
            "test extra::tests::test_extra ... ok\n"
            "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\n"
            "     Running tests/integ_keep.rs (target/debug/deps/integ_keep-abc)\n"
            "running 1 test\n"
            "test test_integ_keep ... ok\n"
            "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\n"
            "     Running tests/integ_drop.rs (target/debug/deps/integ_drop-abc)\n"
            "running 1 test\n"
            "test test_integ_drop ... ok\n"
            "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\n"
        )
        s1 = rec.begin_activity("cargo test", ".")
        a1 = rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=(
                    "Cargo.toml",
                    "src/lib.rs",
                    "src/keep.rs",
                    "src/extra.rs",
                    "tests/integ_keep.rs",
                    "tests/integ_drop.rs",
                ),
                exit_code=0,
            ),
            stdout=cargo_out,
        )
        assert a1.test_result is not None
        by_id = {c.nodeid: c for c in a1.test_result.cases}
        assert by_id["src/lib.rs::keep::tests::test_keep"].file_path == "src/keep.rs"
        assert (
            by_id["src/lib.rs::keep::tests::test_keep"].definition_resolution
            == DefinitionResolution.UNIQUE_BUILD_RESOLVED
        )
        assert by_id["src/lib.rs::extra::tests::test_extra"].file_path == "src/extra.rs"
        assert by_id["tests/integ_keep.rs::test_integ_keep"].file_path == "tests/integ_keep.rs"
        assert (
            by_id["tests/integ_keep.rs::test_integ_keep"].definition_resolution
            == DefinitionResolution.FRAMEWORK_DIRECT
        )
        assert by_id["tests/integ_drop.rs::test_integ_drop"].file_path == "tests/integ_drop.rs"

        # Delete submodule src/extra.rs and integration test tests/integ_drop.rs.
        view.unlink("src/extra.rs", pid=100)
        view.unlink("tests/integ_drop.rs", pid=100)
        assert eng.analyze().stale_tests == ()

        # Edit Cargo.toml: ONLY surviving keep tests warn; deleted extra & integ_drop stay retired!
        _write_via_view(view, "Cargo.toml", b'[package]\nname = "demo"\nversion = "0.2.0"\n')
        stale_ids = {t.nodeid for t in eng.analyze().stale_tests}
        assert stale_ids == {
            "src/lib.rs::keep::tests::test_keep",
            "tests/integ_keep.rs::test_integ_keep",
        }


def test_unittest_same_name_module_ambiguity_does_not_guess() -> None:
    """Unittest must NOT guess `sorted(matches)[0]` when two observed modules share a basename."""
    plugin = UnittestParserPlugin()
    stderr = "test_add (test_calc.TestCalc.test_add) ... ok\n\nRan 1 test in 0.001s\nOK\n"

    # Ambiguous: both pkg_a/test_calc.py and pkg_b/test_calc.py were observed.
    res_ambig = plugin.parse(
        TestParseContext(
            act_id="u1",
            cmd="python3 -m unittest -v discover",
            stderr=stderr,
            read_paths=("pkg_a/test_calc.py", "pkg_b/test_calc.py"),
        )
    )
    assert res_ambig is not None
    assert res_ambig.cases[0].file_path is None
    assert res_ambig.cases[0].definition_resolution == DefinitionResolution.UNKNOWN

    # Unique: only pkg_a/test_calc.py was observed -> unique_build_resolved.
    res_uniq = plugin.parse(
        TestParseContext(
            act_id="u2",
            cmd="python3 -m unittest -v discover",
            stderr=stderr,
            read_paths=("pkg_a/test_calc.py",),
        )
    )
    assert res_uniq is not None
    assert res_uniq.cases[0].file_path == "pkg_a/test_calc.py"
    assert res_uniq.cases[0].definition_resolution == DefinitionResolution.UNIQUE_BUILD_RESOLVED


def test_all_parsers_respect_workspace_root_and_reject_foreign_tree_paths() -> None:
    """Every parser resolves in-workspace absolute paths cleanly and refuses foreign-tree bindings."""
    ws = "/workspace"

    # 1. Jest JSON absolute path inside vs outside workspace_root
    jest = JestParserPlugin()
    jest_in = json.dumps(
        {
            "numTotalTestSuites": 1,
            "testResults": [
                {
                    "name": "/workspace/src/a.test.ts",
                    "status": "passed",
                    "assertionResults": [{"ancestorTitles": ["A"], "title": "ok", "status": "passed"}],
                }
            ],
        }
    )
    res_jin = jest.parse(
        TestParseContext(act_id="j1", cmd="jest --json", stdout=jest_in, extra={"workspace_root": ws})
    )
    assert res_jin is not None
    assert res_jin.cases[0].file_path == "src/a.test.ts"
    assert res_jin.cases[0].definition_resolution == DefinitionResolution.FRAMEWORK_DIRECT

    jest_out = jest_in.replace("/workspace/", "/tmp/other_checkout/")
    res_jout = jest.parse(
        TestParseContext(act_id="j2", cmd="jest --json", stdout=jest_out, extra={"workspace_root": ws})
    )
    assert res_jout is not None
    assert res_jout.cases[0].file_path is None
    assert res_jout.cases[0].definition_resolution == DefinitionResolution.UNKNOWN

    # 2. Pytest with foreign cwd or explicit foreign_tree scope never binds to in-tree file
    pytest_p = PytestParserPlugin()
    res_py_foreign = pytest_p.parse(
        TestParseContext(
            act_id="p1",
            cmd="cd /tmp/copy && pytest -v tests/test_math.py",
            cwd="/tmp/copy",
            stdout="tests/test_math.py::test_add PASSED [100%]\n",
            extra={"workspace_root": ws, "workspace_scope": str(WorkspaceScope.FOREIGN_TREE)},
        )
    )
    assert res_py_foreign is not None
    assert res_py_foreign.cases[0].file_path is None
    assert res_py_foreign.cases[0].definition_resolution == DefinitionResolution.UNKNOWN

    # 3. Vitest foreign_tree scope never binds to in-tree file
    vitest_p = VitestParserPlugin()
    res_v_foreign = vitest_p.parse(
        TestParseContext(
            act_id="v1",
            cmd="cd /tmp/copy && npx vitest run",
            stdout=" ✓ tests/keep.test.ts  (1 test) 5ms\n Test Files  1 passed (1)\n   Duration  0.10s\n",
            extra={"workspace_root": ws, "workspace_scope": str(WorkspaceScope.FOREIGN_TREE)},
        )
    )
    assert res_v_foreign is not None
    assert res_v_foreign.cases[0].file_path is None
    assert res_v_foreign.cases[0].definition_resolution == DefinitionResolution.UNKNOWN

    # 4. Cargo foreign_tree scope never binds to in-tree file
    cargo_p = CargoTestParserPlugin()
    res_c_foreign = cargo_p.parse(
        TestParseContext(
            act_id="c1",
            cmd="cd /tmp/copy && cargo test",
            stdout="     Running tests/integ.rs (target/debug/deps/integ)\ntest test_x ... ok\n",
            extra={"workspace_root": ws, "workspace_scope": str(WorkspaceScope.FOREIGN_TREE)},
        )
    )
    assert res_c_foreign is not None
    assert res_c_foreign.cases[0].file_path is None
    assert res_c_foreign.cases[0].definition_resolution == DefinitionResolution.UNKNOWN

    # 5. Standalone script: explicit workspace script is framework_direct; inline check is unknown
    script_p = StandaloneTestScriptPlugin()
    res_s_file = script_p.parse(
        TestParseContext(
            act_id="s1",
            cmd="python3 scripts/verify.py",
            exit_code=0,
            extra={"explicit_check": True, "workspace_root": ws},
        )
    )
    assert res_s_file is not None
    assert res_s_file.cases[0].file_path == "scripts/verify.py"
    assert res_s_file.cases[0].definition_resolution == DefinitionResolution.FRAMEWORK_DIRECT

    res_s_inline = script_p.parse(
        TestParseContext(
            act_id="s2",
            cmd="sh -c 'echo ok'",
            exit_code=0,
            extra={"explicit_check": True, "workspace_root": ws},
        )
    )
    assert res_s_inline is not None
    assert res_s_inline.cases[0].file_path is None
    assert res_s_inline.cases[0].definition_resolution == DefinitionResolution.UNKNOWN


# ---------------------------------------------------------------------------
# 4. Go draft test isolation, in-flight overlay parity, and legacy DB safety
# ---------------------------------------------------------------------------


def test_go_unpublished_draft_test_tracked_for_author_and_hidden_from_peer(tmp_path: Path) -> None:
    """Unpublished Go draft test (even with `tmp` in filename) warns author and never leaks to peer."""
    seed = _make_go_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        r1 = ActivityRecorder(store, "w1", boundary=v1)

        _write_via_view(
            v1,
            "pkg/calc/tmp_scratch_draft_test.go",
            b'package calc\n\nimport "testing"\n\nfunc TestTmpDraft(t *testing.T) {}\n',
        )
        s1 = r1.begin_activity("go test -v ./pkg/calc -run TestTmpDraft", ".")
        a1 = r1.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("go.mod", "pkg/calc/calc.go", "pkg/calc/tmp_scratch_draft_test.go"),
                exit_code=0,
            ),
            stdout=(
                "=== RUN   TestTmpDraft\n"
                "--- PASS: TestTmpDraft (0.01s)\n"
                "PASS\n"
                "ok  \texample.com/demo/pkg/calc\t0.02s\n"
            ),
        )
        assert a1.test_result is not None
        assert a1.test_result.cases[0].file_path == "pkg/calc/tmp_scratch_draft_test.go"
        assert (
            a1.test_result.cases[0].definition_resolution
            == DefinitionResolution.UNIQUE_BUILD_RESOLVED
        )

        _write_via_view(v1, "pkg/calc/calc.go", b"package calc\n\nfunc Add(a, b int) int { return a + b + 42 }\n")
        rep_w1 = StalenessEngine(store, "w1").analyze()
        assert [t.nodeid for t in rep_w1.stale_tests] == ["example.com/demo/pkg/calc::TestTmpDraft"]
        assert StalenessEngine(store, "w2").analyze().stale_tests == ()


def test_go_in_flight_overlay_committed_and_reopened_consistency(tmp_path: Path) -> None:
    """In-flight overlay, committed store, and reopened store resolve identical Go test definitions."""
    seed = _make_go_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    trace_path = tmp_path / "trace.jsonl"
    stdio_path = tmp_path / "stdio.bin"

    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        cmd = "go test -v ./pkg/calc -run TestProbe"
        scope = rec.begin_activity(cmd, ".")
        t0 = scope.started_ns + 100
        stdout_text = (
            "=== RUN   TestProbe\n"
            "--- PASS: TestProbe (0.01s)\n"
            "PASS\n"
            "ok  \texample.com/demo/pkg/calc\t0.02s\n"
        )
        in_flight_frames = (
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.CMD_START,
                ts_ns=t0,
                pid=900,
                ppid=1,
                tgid=900,
                cmd=cmd,
                cwd="/ws",
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.EXEC,
                ts_ns=t0 + 10,
                pid=901,
                ppid=900,
                tgid=901,
                path="/usr/bin/go",
                cwd="/ws",
                extra={"unit_seq": 1, "argv": ["go", "test", "-v", "./pkg/calc", "-run", "TestProbe"]},
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.OPEN,
                ts_ns=t0 + 15,
                pid=901,
                ppid=900,
                tgid=901,
                path="/ws/go.mod",
                mode=AccessMode.READ,
                extra={"open_id": 1},
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.READ,
                ts_ns=t0 + 16,
                pid=901,
                ppid=900,
                tgid=901,
                path="/ws/go.mod",
                extra={"open_id": 1, "result": "data", "bytes": 32},
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.OPEN,
                ts_ns=t0 + 20,
                pid=901,
                ppid=900,
                tgid=901,
                path="/ws/pkg/calc/calc.go",
                mode=AccessMode.READ,
                extra={"open_id": 2},
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.READ,
                ts_ns=t0 + 21,
                pid=901,
                ppid=900,
                tgid=901,
                path="/ws/pkg/calc/calc.go",
                extra={"open_id": 2, "result": "data", "bytes": 60},
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.OPEN,
                ts_ns=t0 + 25,
                pid=901,
                ppid=900,
                tgid=901,
                path="/ws/pkg/calc/probe_test.go",
                mode=AccessMode.READ,
                extra={"open_id": 3},
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.READ,
                ts_ns=t0 + 26,
                pid=901,
                ppid=900,
                tgid=901,
                path="/ws/pkg/calc/probe_test.go",
                extra={"open_id": 3, "result": "data", "bytes": 90},
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.PROC_EXIT,
                ts_ns=t0 + 40,
                pid=901,
                ppid=900,
                tgid=901,
                exit_code=0,
            ),
        )
        _write_trace_jsonl(trace_path, in_flight_frames)
        _write_stdio_frames(stdio_path, ((1, 1, 1, 1001, t0 + 35, stdout_text.encode("utf-8")),))

        # Delete probe_test.go and edit calc.go while command is still in flight -> must retire in overlay too!
        view.unlink("pkg/calc/probe_test.go", pid=100)
        _write_via_view(view, "pkg/calc/calc.go", b"package calc\n\nfunc Add(a, b int) int { return a + b + 9 }\n")
        active = ActiveTraceEntry(
            store_path=db_path,
            act_id=scope.act_id,
            session_id="w1",
            cmd=cmd,
            cwd=".",
            workspace_root="/ws",
            host_trace_path=trace_path,
            host_stdio_path=stdio_path,
            started_ns=scope.started_ns,
            pre_snapshot=scope.pre_snapshot,
        )
        in_flight_rep = eng.analyze(active_trace=active, attempt_id=scope.act_id)
        assert in_flight_rep.stale_tests == ()
        assert in_flight_rep.unknown_coverage == ()

        full_frames = (
            *in_flight_frames,
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.CMD_END,
                ts_ns=t0 + 60,
                pid=900,
                ppid=1,
                tgid=900,
                exit_code=0,
            ),
        )
        a_done = rec.finish_activity(scope, events=full_frames, workspace_root="/ws", stdout=stdout_text)
        assert a_done.test_result is not None
        assert a_done.test_result.cases[0].file_path == "pkg/calc/probe_test.go"
        assert (
            a_done.test_result.cases[0].definition_resolution
            == DefinitionResolution.UNIQUE_BUILD_RESOLVED
        )
        committed_dict = eng.analyze().to_dict()
        assert committed_dict["stale_tests"] == []

    with Store(db_path) as reopened:
        assert StalenessEngine(reopened, "w1").analyze().to_dict() == committed_dict
        reloaded = reopened.get_activity_test_cases("a1")
        assert reloaded is not None
        assert reloaded.cases[0].file_path == "pkg/calc/probe_test.go"
        assert reloaded.cases[0].definition_resolution == DefinitionResolution.UNIQUE_BUILD_RESOLVED
        assert reloaded.cases[0].workspace_scope == WorkspaceScope.IN_TREE


def test_legacy_db_without_definition_resolution_columns_read_only_and_migration(tmp_path: Path) -> None:
    """Pre-R4-2.2 DBs open read-only with zero writes, surface unknown_definition for NULL file_path,
    and migrate additively without backfilling legacy NULLs.
    """
    seed = _make_go_seed(tmp_path)
    orig_dir = tmp_path / "orig_state"
    orig_db = orig_dir / "store.sqlite3"
    with Store.initialize(orig_db, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        s1 = rec.begin_activity("custom-runner", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("pkg/calc/calc.go",), exit_code=0),
        )
        store.record_activity_test_cases(
            s1.act_id,
            TestParseResult(
                act_id=s1.act_id,
                framework="go_test",
                cases=(
                    TestCaseOutcome(
                        nodeid="example.com/demo/pkg/calc::TestLegacy",
                        status=TestCaseStatus.PASS,
                        file_path=None,
                    ),
                ),
            ),
        )
        store.sync(truncate=True)

    # Downgrade pf_activity_test_cases to pre-2.2 schema (no definition_resolution / workspace_scope).
    conn = sqlite3.connect(orig_db)
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute(
        """
        CREATE TABLE pf_activity_test_cases_old(
            act_id TEXT NOT NULL REFERENCES activities(act_id),
            framework TEXT NOT NULL,
            nodeid TEXT NOT NULL,
            status TEXT NOT NULL,
            duration_ms INTEGER,
            message_head TEXT,
            file_path TEXT,
            test_group TEXT,
            test_ended_ns INTEGER,
            file_complete INTEGER NOT NULL DEFAULT 0,
            scope TEXT NOT NULL DEFAULT 'case',
            suite_key TEXT,
            input_completeness TEXT,
            PRIMARY KEY(act_id, nodeid)
        )
        """
    )
    conn.execute(
        """
        INSERT INTO pf_activity_test_cases_old(
            act_id, framework, nodeid, status, duration_ms, message_head, file_path,
            test_group, test_ended_ns, file_complete, scope, suite_key, input_completeness
        )
        SELECT act_id, framework, nodeid, status, duration_ms, message_head, file_path,
               test_group, test_ended_ns, file_complete, scope, suite_key, input_completeness
        FROM pf_activity_test_cases
        """
    )
    conn.execute("DROP TABLE pf_activity_test_cases")
    conn.execute("ALTER TABLE pf_activity_test_cases_old RENAME TO pf_activity_test_cases")
    conn.commit()
    conn.close()

    orig_hash = _sha256_file(orig_db)

    # 1. Read-only open on isolated copy: zero writes, surfaces unknown_definition cleanly.
    ro_dir = tmp_path / "ro_copy"
    shutil.copytree(orig_dir, ro_dir)
    ro_db = ro_dir / "store.sqlite3"
    ro_hash_before = _sha256_file(ro_db)
    with Store(ro_db, read_only=True) as ro_store:
        tc = ro_store.get_activity_test_cases("a1")
        assert tc is not None
        assert tc.cases[0].file_path is None
        assert tc.cases[0].definition_resolution is None
        assert tc.cases[0].workspace_scope is None
        rep = StalenessEngine(ro_store, "w1").analyze()
        assert len(rep.unknown_coverage) == 1
        assert rep.unknown_coverage[0].reason == "unknown_definition"
        assert rep.unknown_coverage[0].definition_resolution == DefinitionResolution.UNKNOWN
    assert _sha256_file(ro_db) == ro_hash_before
    assert _sha256_file(orig_db) == orig_hash

    # 2. Writable open migrates additively (user_version == 2) without backfilling legacy NULLs.
    rw_dir = tmp_path / "rw_copy"
    shutil.copytree(orig_dir, rw_dir)
    rw_db = rw_dir / "store.sqlite3"
    for _ in range(2):
        with Store(rw_db) as rw_store:
            assert rw_store.db.execute("PRAGMA user_version").fetchone()[0] == 2
            cols = {
                str(r["name"])
                for r in rw_store.db.execute("PRAGMA table_info(pf_activity_test_cases)").fetchall()
            }
            assert {"definition_resolution", "workspace_scope"}.issubset(cols)
            raw_row = rw_store.db.execute(
                "SELECT definition_resolution, workspace_scope FROM pf_activity_test_cases WHERE act_id = 'a1'"
            ).fetchone()
            assert raw_row["definition_resolution"] is None
            assert raw_row["workspace_scope"] is None
