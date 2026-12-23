"""TB4-R4-2.1 unit and integration tests for 4-state input completeness,
workspace scope, compound-command sub-operation isolation, in-flight vs
persisted/reopened consistency, and additive-only legacy DB compatibility.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sqlite3
import stat
import struct
from pathlib import Path

from pf_core.active_trace import ActiveTraceEntry
from pf_core.activity import ActivityRecorder, get_activity, list_activities
from pf_core.contracts import (
    PF_TRACE_LEGACY_SCHEMA_VERSION,
    PF_TRACE_SCHEMA_VERSION,
    AccessMode,
    InputCompleteness,
    TraceEventFrame,
    TraceEventKind,
    WorkspaceScope,
)
from pf_core.observer import PF_STDIO_MAGIC, CommandObservation, summarize_trace
from pf_core.shell_syntax import is_unseparated_compound_command
from pf_core.staleness import StalenessEngine
from pf_core.store import Store
from pf_core.view import View


def _write_via_view(view: View, relpath: str, payload: bytes, *, mode: int = 0o644) -> None:
    try:
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, pid=100)
    except OSError:
        fh = view.create(relpath, stat.S_IFREG | mode, pid=100)
    view.write(fh, payload, 0, pid=100)
    view.flush(fh, pid=100)
    view.release(fh, pid=100)


def _make_py_seed(tmp_path: Path) -> Path:
    seed = tmp_path / "seed_py"
    (seed / "src").mkdir(parents=True)
    (seed / "tests").mkdir(parents=True)
    (seed / "docs").mkdir(parents=True)
    (seed / "src" / "lib.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (seed / "tests" / "test_math.py").write_text(
        "from src.lib import add\n\ndef test_add():\n    assert add(1, 2) == 3\n",
        encoding="utf-8",
    )
    (seed / "docs" / "notes.txt").write_text("notes v1\n", encoding="utf-8")
    return seed


def _make_go_seed(tmp_path: Path) -> Path:
    seed = tmp_path / "seed_go"
    (seed / "pkg" / "calc").mkdir(parents=True)
    (seed / "docs").mkdir(parents=True)
    (seed / "go.mod").write_text("module example.com/demo\n\ngo 1.22\n", encoding="utf-8")
    (seed / "pkg" / "calc" / "calc.go").write_text(
        "package calc\n\nfunc Add(a, b int) int { return a + b }\n", encoding="utf-8"
    )
    (seed / "pkg" / "calc" / "calc_test.go").write_text(
        'package calc\n\nimport "testing"\n\nfunc TestAdd(t *testing.T) {}\n', encoding="utf-8"
    )
    (seed / "docs" / "readme.md").write_text("v1\n", encoding="utf-8")
    return seed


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


# ---------------------------------------------------------------------------
# 1. Shell syntax compound-command detection (pure POSIX, language-agnostic)
# ---------------------------------------------------------------------------


def test_posix_compound_command_detection_distinguishes_suboperations_from_wrappers() -> None:
    assert is_unseparated_compound_command("cat docs/notes.txt >/dev/null && pytest -v tests/test_math.py")
    assert is_unseparated_compound_command("sh -c 'head -n 1 docs/readme.md && go test ./...'")
    assert is_unseparated_compound_command("wc -l docs/notes.txt; npx vitest run")
    assert is_unseparated_compound_command("grep foo docs/notes.txt\ncargo test")

    # Single commands, shell-state prefixes, control-plane chains, and single pipelines are NOT
    # unseparated multi-suboperation commands.
    assert not is_unseparated_compound_command("pytest -v tests/test_math.py")
    assert not is_unseparated_compound_command("cd /app && timeout 900 npm test 2>&1 | tail -30")
    assert not is_unseparated_compound_command("export FOO=1 && pytest tests/test_math.py -q | head -10")
    assert not is_unseparated_compound_command("pytest tests/test_math.py && pf sync && pf status")
    assert not is_unseparated_compound_command("board post 'running tests' && pytest tests/test_math.py")


# ---------------------------------------------------------------------------
# 2. Four-state input completeness across observer, activity, and reopen
# ---------------------------------------------------------------------------


def test_four_state_completeness_all_states_and_persistence(tmp_path: Path) -> None:
    seed = _make_py_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)

        # (1) unobserved: synthetic 0-read without trace stream
        s_unobs = rec.begin_activity("true", ".")
        a_unobs = rec.finish_activity(s_unobs, observation=CommandObservation(read_paths=(), exit_code=0))
        assert a_unobs.input_completeness == InputCompleteness.UNOBSERVED
        assert a_unobs.read_evidence is None

        # (2) confirmed_empty: clean v4 trace lifecycle with open-only (0 positive-byte reads)
        s_empty = rec.begin_activity("stat src/lib.py", ".")
        ev_empty = (
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.CMD_START,
                ts_ns=1_000,
                pid=200,
                ppid=1,
                cmd="stat src/lib.py",
                cwd="/ws",
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.OPEN,
                ts_ns=1_100,
                pid=201,
                ppid=200,
                path="/ws/src/lib.py",
                mode=AccessMode.READ,
                extra={"open_id": 1},
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.CMD_END,
                ts_ns=1_200,
                pid=200,
                ppid=1,
                exit_code=0,
            ),
        )
        a_empty = rec.finish_activity(s_empty, events=ev_empty, workspace_root="/ws")
        assert a_empty.input_completeness == InputCompleteness.CONFIRMED_EMPTY
        assert a_empty.reads == ()

        # (3) observed: clean v4 trace with positive-byte read
        s_obs = rec.begin_activity("cat src/lib.py", ".")
        ev_obs = (
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.CMD_START,
                ts_ns=2_000,
                pid=300,
                ppid=1,
                cmd="cat src/lib.py",
                cwd="/ws",
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.OPEN,
                ts_ns=2_100,
                pid=301,
                ppid=300,
                path="/ws/src/lib.py",
                mode=AccessMode.READ,
                extra={"open_id": 10},
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.READ,
                ts_ns=2_150,
                pid=301,
                ppid=300,
                path="/ws/src/lib.py",
                extra={"open_id": 10, "result": "data", "bytes": 32},
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.CMD_END,
                ts_ns=2_200,
                pid=300,
                ppid=1,
                exit_code=0,
            ),
        )
        a_obs = rec.finish_activity(s_obs, events=ev_obs, workspace_root="/ws")
        assert a_obs.input_completeness == InputCompleteness.OBSERVED
        assert [r.path for r in a_obs.reads] == ["src/lib.py"]

        # (4a) partial: MAP read observation (mmap without proven read bytes)
        s_map = rec.begin_activity("mmap_reader src/lib.py", ".")
        ev_map = (
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.CMD_START,
                ts_ns=3_000,
                pid=400,
                ppid=1,
                cmd="mmap_reader src/lib.py",
                cwd="/ws",
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.OPEN,
                ts_ns=3_100,
                pid=401,
                ppid=400,
                path="/ws/src/lib.py",
                mode=AccessMode.READ,
                extra={"open_id": 20},
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.MAP,
                ts_ns=3_150,
                pid=401,
                ppid=400,
                path="/ws/src/lib.py",
                extra={"open_id": 20},
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.CMD_END,
                ts_ns=3_200,
                pid=400,
                ppid=1,
                exit_code=0,
            ),
        )
        a_map = rec.finish_activity(s_map, events=ev_map, workspace_root="/ws")
        assert a_map.input_completeness == InputCompleteness.PARTIAL

        # (4b) partial: TRUNCATED trace stream
        s_trunc = rec.begin_activity("cat src/lib.py", ".")
        ev_trunc = (
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.CMD_START,
                ts_ns=4_000,
                pid=500,
                ppid=1,
                cmd="cat src/lib.py",
                cwd="/ws",
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.TRUNCATED,
                ts_ns=4_100,
                pid=500,
                ppid=1,
                extra={"reason": "timeout"},
            ),
        )
        a_trunc = rec.finish_activity(s_trunc, events=ev_trunc, workspace_root="/ws")
        assert a_trunc.input_completeness == InputCompleteness.PARTIAL

        # (4c) partial: malformed trace lines
        s_mal = rec.begin_activity("true", ".")
        a_mal = rec.finish_activity(
            s_mal,
            observation=CommandObservation(
                read_paths=(),
                exit_code=0,
                malformed_lines=2,
                has_trace_stream=True,
                has_cmd_start=True,
                has_cmd_end=True,
            ),
        )
        assert a_mal.input_completeness == InputCompleteness.PARTIAL

        # (4d) legacy v2 0-read trace is NOT confirmed_empty (lacks syscall read proof)
        obs_v2_empty = summarize_trace(
            (
                TraceEventFrame(
                    schema_version=PF_TRACE_LEGACY_SCHEMA_VERSION,
                    kind=TraceEventKind.CMD_START,
                    ts_ns=5_000,
                    pid=600,
                    ppid=1,
                    cmd="true",
                ),
                TraceEventFrame(
                    schema_version=PF_TRACE_LEGACY_SCHEMA_VERSION,
                    kind=TraceEventKind.CMD_END,
                    ts_ns=5_100,
                    pid=600,
                    ppid=1,
                    exit_code=0,
                ),
            )
        )
        assert obs_v2_empty.input_completeness == InputCompleteness.UNOBSERVED

    # Reopen store and verify identical persisted completeness values across get_activity & list_activities.
    with Store(db_path) as reopened:
        expected = {
            a_unobs.act_id: InputCompleteness.UNOBSERVED,
            a_empty.act_id: InputCompleteness.CONFIRMED_EMPTY,
            a_obs.act_id: InputCompleteness.OBSERVED,
            a_map.act_id: InputCompleteness.PARTIAL,
            a_trunc.act_id: InputCompleteness.PARTIAL,
            a_mal.act_id: InputCompleteness.PARTIAL,
        }
        for aid, want in expected.items():
            loaded = get_activity(reopened, aid)
            assert loaded is not None
            assert loaded.input_completeness == want
            assert loaded.to_dict()["input_completeness"] == str(want)
        by_id = {a.act_id: a.input_completeness for a in list_activities(reopened, "w1", limit=20)}
        for aid, want in expected.items():
            assert by_id[aid] == want


# ---------------------------------------------------------------------------
# 3. Compound command isolation: unseparated vs traced exec_units (cross-language)
# ---------------------------------------------------------------------------


def test_unseparated_compound_go_command_does_not_pollute_test_and_flags_gap(tmp_path: Path) -> None:
    """Cross-language verification (Go): unrelated read in compound command stays at activity layer."""
    seed = _make_go_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        s1 = rec.begin_activity("head -n 1 docs/readme.md && go test -v ./pkg/calc", ".")
        a1 = rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("docs/readme.md", "go.mod", "pkg/calc/calc.go", "pkg/calc/calc_test.go"),
                exit_code=0,
            ),
            stdout=(
                "=== RUN   TestAdd\n"
                "--- PASS: TestAdd (0.00s)\n"
                "PASS\n"
                "ok  \texample.com/demo/pkg/calc\t0.01s\n"
            ),
        )
        assert a1.input_completeness == InputCompleteness.PARTIAL
        assert a1.test_result is not None
        assert all(c.input_completeness == InputCompleteness.PARTIAL for c in a1.test_result.cases)

        _write_via_view(view, "docs/readme.md", b"v2\n")
        rep = eng.analyze()
        assert rep.stale_tests == ()
        assert len(rep.unknown_coverage) == 1
        assert rep.unknown_coverage[0].reason == "unseparated_compound"
        assert rep.unknown_coverage[0].input_completeness == InputCompleteness.PARTIAL


def test_traced_compound_command_isolates_confirmed_empty_unit_across_inflight_commit_and_reopen(
    tmp_path: Path,
) -> None:
    """Unified semantics: a traced compound command whose test unit has 0 workspace reads
    (`confirmed_empty`) MUST NOT inherit sibling unit reads in-flight, after commit, or after reopen.
    """
    seed = _make_py_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    trace_path = tmp_path / "live.jsonl"
    stdio_path = tmp_path / "live.stdio"

    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        cmd = "cat docs/notes.txt && pytest -v /tmp/external_copy/tests/test_math.py"
        scope = rec.begin_activity(cmd, ".")
        t0 = scope.started_ns + 100

        # Unit 1 (`cat docs/notes.txt`) reads workspace file `docs/notes.txt`.
        # Unit 2 (`pytest` in `/tmp/external_copy`) reads ONLY external files (0 workspace reads)
        # and has already exited, while the outer shell is still running.
        in_flight_frames = (
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.CMD_START,
                ts_ns=t0,
                pid=700,
                ppid=1,
                tgid=700,
                cmd=cmd,
                cwd="/ws",
                extra={"stdout_dev": 1, "stdout_ino": 1001, "stderr_dev": 1, "stderr_ino": 1002},
            ),
            # u1: cat docs/notes.txt
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.EXEC,
                ts_ns=t0 + 10,
                pid=701,
                ppid=700,
                tgid=701,
                path="/bin/cat",
                cwd="/ws",
                extra={"unit_seq": 1, "argv": ["cat", "docs/notes.txt"]},
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.OPEN,
                ts_ns=t0 + 15,
                pid=701,
                ppid=700,
                tgid=701,
                path="/ws/docs/notes.txt",
                mode=AccessMode.READ,
                extra={"open_id": 1},
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.READ,
                ts_ns=t0 + 20,
                pid=701,
                ppid=700,
                tgid=701,
                path="/ws/docs/notes.txt",
                extra={"open_id": 1, "result": "data", "bytes": 9},
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.PROC_EXIT,
                ts_ns=t0 + 30,
                pid=701,
                ppid=700,
                tgid=701,
                exit_code=0,
            ),
            # u2: pytest running against external tree (0 workspace reads)
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.EXEC,
                ts_ns=t0 + 40,
                pid=702,
                ppid=700,
                tgid=702,
                path="/usr/bin/pytest",
                cwd="/tmp/external_copy",
                extra={"unit_seq": 2, "argv": ["pytest", "-v", "/tmp/external_copy/tests/test_math.py"]},
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.OPEN,
                ts_ns=t0 + 45,
                pid=702,
                ppid=700,
                tgid=702,
                path="/tmp/external_copy/tests/test_math.py",
                mode=AccessMode.READ,
                extra={"open_id": 2},
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.READ,
                ts_ns=t0 + 50,
                pid=702,
                ppid=700,
                tgid=702,
                path="/tmp/external_copy/tests/test_math.py",
                extra={"open_id": 2, "result": "data", "bytes": 64},
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.PROC_EXIT,
                ts_ns=t0 + 60,
                pid=702,
                ppid=700,
                tgid=702,
                exit_code=0,
            ),
        )
        _write_trace_jsonl(trace_path, in_flight_frames)
        _write_stdio_frames(
            stdio_path,
            (
                (2, 1, 1, 1001, t0 + 55, b"tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n"),
            ),
        )

        # Mutate docs/notes.txt BEFORE finish_activity to test live in-flight overlay.
        _write_via_view(view, "docs/notes.txt", b"notes v2\n")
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

        # Now finish the command cleanly with CMD_END and pytest stdout.
        full_frames = (
            *in_flight_frames,
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.CMD_END,
                ts_ns=t0 + 80,
                pid=700,
                ppid=1,
                tgid=700,
                exit_code=0,
            ),
        )
        a_done = rec.finish_activity(
            scope,
            events=full_frames,
            workspace_root="/ws",
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        assert a_done.test_result is not None
        assert len(a_done.test_result.cases) == 1
        assert a_done.test_result.cases[0].input_completeness == InputCompleteness.CONFIRMED_EMPTY

        # Committed state: docs/notes.txt drift MUST NOT pollute u2's confirmed_empty test!
        committed_rep = eng.analyze()
        assert committed_rep.stale_tests == ()
        committed_dict = committed_rep.to_dict()

    # Reopened writable & read-only stores MUST produce the exact same conclusion.
    with Store(db_path) as reopened:
        assert StalenessEngine(reopened, "w1").analyze().to_dict() == committed_dict
        reloaded_tc = reopened.get_activity_test_cases("a1")
        assert reloaded_tc is not None
        assert reloaded_tc.cases[0].input_completeness == InputCompleteness.CONFIRMED_EMPTY

    with Store(db_path, read_only=True) as ro:
        assert StalenessEngine(ro, "w1").analyze().to_dict() == committed_dict


def test_traced_compound_command_keeps_true_unit_dependency_without_sibling_pollution(
    tmp_path: Path,
) -> None:
    """Positive control: with `exec_units` isolation, unrelated sibling `cat docs/notes.txt`
    does NOT trigger staleness, while mutating `pytest`'s real input `src/lib.py` DOES.
    """
    seed = _make_py_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        cmd = "cat docs/notes.txt >/dev/null && pytest -v tests/test_math.py"
        scope = rec.begin_activity(cmd, ".")
        t0 = scope.started_ns + 100
        frames = (
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.CMD_START,
                ts_ns=t0,
                pid=800,
                ppid=1,
                tgid=800,
                cmd=cmd,
                cwd="/ws",
            ),
            # u1: cat docs/notes.txt
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.EXEC,
                ts_ns=t0 + 10,
                pid=801,
                ppid=800,
                tgid=801,
                path="/bin/cat",
                cwd="/ws",
                extra={"unit_seq": 1, "argv": ["cat", "docs/notes.txt"]},
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.OPEN,
                ts_ns=t0 + 15,
                pid=801,
                ppid=800,
                tgid=801,
                path="/ws/docs/notes.txt",
                mode=AccessMode.READ,
                extra={"open_id": 1},
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.READ,
                ts_ns=t0 + 20,
                pid=801,
                ppid=800,
                tgid=801,
                path="/ws/docs/notes.txt",
                extra={"open_id": 1, "result": "data", "bytes": 9},
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.PROC_EXIT,
                ts_ns=t0 + 30,
                pid=801,
                ppid=800,
                tgid=801,
                exit_code=0,
            ),
            # u2: pytest reads src/lib.py and tests/test_math.py
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.EXEC,
                ts_ns=t0 + 40,
                pid=802,
                ppid=800,
                tgid=802,
                path="/usr/bin/pytest",
                cwd="/ws",
                extra={"unit_seq": 2, "argv": ["pytest", "-v", "tests/test_math.py"]},
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.OPEN,
                ts_ns=t0 + 45,
                pid=802,
                ppid=800,
                tgid=802,
                path="/ws/src/lib.py",
                mode=AccessMode.READ,
                extra={"open_id": 2},
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.READ,
                ts_ns=t0 + 50,
                pid=802,
                ppid=800,
                tgid=802,
                path="/ws/src/lib.py",
                extra={"open_id": 2, "result": "data", "bytes": 32},
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.OPEN,
                ts_ns=t0 + 52,
                pid=802,
                ppid=800,
                tgid=802,
                path="/ws/tests/test_math.py",
                mode=AccessMode.READ,
                extra={"open_id": 3},
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.READ,
                ts_ns=t0 + 55,
                pid=802,
                ppid=800,
                tgid=802,
                path="/ws/tests/test_math.py",
                extra={"open_id": 3, "result": "data", "bytes": 60},
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.PROC_EXIT,
                ts_ns=t0 + 60,
                pid=802,
                ppid=800,
                tgid=802,
                exit_code=0,
            ),
            TraceEventFrame(
                schema_version=PF_TRACE_SCHEMA_VERSION,
                kind=TraceEventKind.CMD_END,
                ts_ns=t0 + 80,
                pid=800,
                ppid=1,
                tgid=800,
                exit_code=0,
            ),
        )
        a_done = rec.finish_activity(
            scope,
            events=frames,
            workspace_root="/ws",
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        assert a_done.input_completeness == InputCompleteness.OBSERVED
        assert a_done.test_result is not None
        assert a_done.test_result.cases[0].input_completeness == InputCompleteness.OBSERVED

        # Editing docs/notes.txt must NOT mark test_add stale.
        _write_via_view(view, "docs/notes.txt", b"notes v2\n")
        rep1 = eng.analyze()
        assert rep1.stale_tests == ()
        assert rep1.unknown_coverage == ()

        # Editing src/lib.py MUST mark test_add stale.
        _write_via_view(view, "src/lib.py", b"def add(a, b):\n    return a + b + 1\n")
        rep2 = eng.analyze()
        assert [t.nodeid for t in rep2.stale_tests] == ["tests/test_math.py::test_add"]


# ---------------------------------------------------------------------------
# 4. Workspace scope classification (`in_tree` / `foreign_tree` / `snapshot_isolated`)
# ---------------------------------------------------------------------------


def test_workspace_scope_classification_and_persistence(tmp_path: Path) -> None:
    seed = _make_py_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)

        s_in = rec.begin_activity("pytest -v tests/test_math.py", ".")
        a_in = rec.finish_activity(
            s_in,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_math.py"), exit_code=0),
        )
        assert a_in.workspace_scope == WorkspaceScope.IN_TREE

        s_foreign = rec.begin_activity("cd /tmp/external_copy && pytest -v tests/test_math.py", ".")
        a_foreign = rec.finish_activity(
            s_foreign,
            observation=CommandObservation(read_paths=(), exit_code=0),
        )
        assert a_foreign.workspace_scope == WorkspaceScope.FOREIGN_TREE

        s_snap = rec.begin_activity("pf run --at-base -- pytest -v tests/test_math.py", ".")
        a_snap = rec.finish_activity(
            s_snap,
            observation=CommandObservation(read_paths=(), exit_code=0),
        )
        assert a_snap.workspace_scope == WorkspaceScope.SNAPSHOT_ISOLATED

    with Store(db_path) as reopened:
        assert get_activity(reopened, a_in.act_id).workspace_scope == WorkspaceScope.IN_TREE  # type: ignore[union-attr]
        assert get_activity(reopened, a_foreign.act_id).workspace_scope == WorkspaceScope.FOREIGN_TREE  # type: ignore[union-attr]
        assert get_activity(reopened, a_snap.act_id).workspace_scope == WorkspaceScope.SNAPSHOT_ISOLATED  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# 5. Legacy DB read-only zero-write, interrupted migration, repeated open, rollback
# ---------------------------------------------------------------------------


def _downgrade_to_pre_r4_schema(db_path: Path) -> None:
    """Recreate `activities` and `pf_activity_test_cases` without TB4-R4-2.1 columns."""
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        PRAGMA foreign_keys=OFF;
        CREATE TABLE activities_old(
            act_id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL REFERENCES sessions(id),
            cmd TEXT NOT NULL,
            cwd TEXT NOT NULL,
            exit_code INTEGER,
            duration_ms INTEGER,
            trace_overhead_ms INTEGER,
            started_ns INTEGER NOT NULL,
            ended_ns INTEGER
        );
        INSERT INTO activities_old(act_id, session_id, cmd, cwd, exit_code, duration_ms, trace_overhead_ms, started_ns, ended_ns)
        SELECT act_id, session_id, cmd, cwd, exit_code, duration_ms, trace_overhead_ms, started_ns, ended_ns FROM activities;
        DROP TABLE activities;
        ALTER TABLE activities_old RENAME TO activities;
        CREATE INDEX activities_session ON activities(session_id, started_ns);

        CREATE TABLE pf_activity_test_cases_old(
            act_id TEXT NOT NULL REFERENCES activities(act_id),
            framework TEXT NOT NULL,
            nodeid TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('pass', 'fail', 'skip', 'error', 'xfail', 'xpass')),
            duration_ms INTEGER,
            message_head TEXT,
            file_path TEXT,
            test_group TEXT,
            test_ended_ns INTEGER,
            file_complete INTEGER NOT NULL DEFAULT 0,
            scope TEXT NOT NULL DEFAULT 'case',
            suite_key TEXT,
            PRIMARY KEY(act_id, nodeid)
        );
        INSERT INTO pf_activity_test_cases_old(act_id, framework, nodeid, status, duration_ms, message_head, file_path, test_group, test_ended_ns, file_complete, scope, suite_key)
        SELECT act_id, framework, nodeid, status, duration_ms, message_head, file_path, test_group, test_ended_ns, file_complete, scope, suite_key FROM pf_activity_test_cases;
        DROP TABLE pf_activity_test_cases;
        ALTER TABLE pf_activity_test_cases_old RENAME TO pf_activity_test_cases;
        CREATE INDEX pf_activity_test_cases_nodeid ON pf_activity_test_cases(nodeid, act_id);
        PRAGMA user_version = 2;
        PRAGMA foreign_keys=ON;
        """
    )
    conn.close()


def test_legacy_db_read_only_zero_write_interrupted_migration_and_rollback(tmp_path: Path) -> None:
    seed = _make_py_seed(tmp_path)
    orig_dir = tmp_path / "orig_state"
    orig_db = orig_dir / "store.sqlite3"
    with Store.initialize(orig_db, seed, origin="unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)

        # a1: legacy 0-read test activity (no evidence)
        s1 = rec.begin_activity("pytest -v tests/test_math.py", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(read_paths=(), exit_code=0),
            stdout="tests/test_math.py::test_add PASSED [100%]\n1 passed in 0.01s\n",
        )
        store.sync(truncate=True)

    _downgrade_to_pre_r4_schema(orig_db)
    orig_hash = _sha256_file(orig_db)

    # 1. Read-only open on isolated copy: ZERO writes, reports unobserved/unknown cleanly.
    ro_dir = tmp_path / "ro_copy"
    shutil.copytree(orig_dir, ro_dir)
    ro_db = ro_dir / "store.sqlite3"
    ro_hash_before = _sha256_file(ro_db)
    with Store(ro_db, read_only=True) as ro_store:
        act = get_activity(ro_store, "a1")
        assert act is not None
        assert act.input_completeness == InputCompleteness.UNOBSERVED
        assert act.workspace_scope == WorkspaceScope.UNKNOWN
        rep = StalenessEngine(ro_store, "w1").analyze()
        assert len(rep.unknown_coverage) == 1
        assert rep.unknown_coverage[0].reason == "legacy_missing_evidence"
    assert _sha256_file(ro_db) == ro_hash_before
    assert _sha256_file(orig_db) == orig_hash

    # 2. Interrupted migration simulation: only `activities.input_completeness` added before crash.
    mid_dir = tmp_path / "interrupted_copy"
    shutil.copytree(orig_dir, mid_dir)
    mid_db = mid_dir / "store.sqlite3"
    raw = sqlite3.connect(mid_db)
    raw.execute("ALTER TABLE activities ADD COLUMN input_completeness TEXT")
    raw.commit()
    raw.close()

    # Repeated writable open must idempotently complete migration, keep legacy NULLs un-backfilled,
    # and keep PRAGMA user_version = 2.
    for _ in range(2):
        with Store(mid_db) as rw_store:
            assert rw_store.db.execute("PRAGMA user_version").fetchone()[0] == 2
            act_cols = {str(r["name"]) for r in rw_store.db.execute("PRAGMA table_info(activities)").fetchall()}
            tc_cols = {
                str(r["name"])
                for r in rw_store.db.execute("PRAGMA table_info(pf_activity_test_cases)").fetchall()
            }
            assert {"read_evidence", "input_completeness", "workspace_scope"}.issubset(act_cols)
            assert "input_completeness" in tc_cols

            # Legacy row MUST remain NULL in SQLite (never guessed/backfilled).
            raw_row = rw_store.db.execute(
                "SELECT read_evidence, input_completeness, workspace_scope FROM activities WHERE act_id = 'a1'"
            ).fetchone()
            assert raw_row["read_evidence"] is None
            assert raw_row["input_completeness"] is None
            assert raw_row["workspace_scope"] is None

            # Reader still interprets legacy NULL as unobserved/unknown.
            act = get_activity(rw_store, "a1")
            assert act is not None
            assert act.input_completeness == InputCompleteness.UNOBSERVED
            assert act.workspace_scope == WorkspaceScope.UNKNOWN
            rep = StalenessEngine(rw_store, "w1").analyze()
            assert len(rep.unknown_coverage) == 1

            # New activity written after migration coexists cleanly with legacy NULL rows.
            view = View(rw_store, "w1")
            rec = ActivityRecorder(rw_store, "w1", boundary=view)
            s_new = rec.begin_activity("true", ".")
            a_new = rec.finish_activity(
                s_new,
                events=(
                    TraceEventFrame(
                        schema_version=PF_TRACE_SCHEMA_VERSION,
                        kind=TraceEventKind.CMD_START,
                        ts_ns=9_000,
                        pid=900,
                        ppid=1,
                        cmd="true",
                    ),
                    TraceEventFrame(
                        schema_version=PF_TRACE_SCHEMA_VERSION,
                        kind=TraceEventKind.CMD_END,
                        ts_ns=9_100,
                        pid=900,
                        ppid=1,
                        exit_code=0,
                    ),
                ),
            )
            assert a_new.input_completeness == InputCompleteness.CONFIRMED_EMPTY

    # 3. Rollback compatibility: pre-R4 SQL queries selecting only legacy columns still succeed.
    legacy_conn = sqlite3.connect(mid_db)
    legacy_rows = legacy_conn.execute(
        "SELECT act_id, session_id, cmd, cwd, exit_code, duration_ms FROM activities ORDER BY act_id"
    ).fetchall()
    legacy_conn.close()
    assert [r[0] for r in legacy_rows] == ["a1", "a2", "a3"]
    assert _sha256_file(orig_db) == orig_hash
