"""Unit tests for TB4-R3-7.7 read-evidence lineage semantics (non-real-stack).

Covers:
1. Separation of OPEN, positive-byte READ, EXEC, MAP, EOF, and ERROR frames.
2. Identity/ordering proof across rename, target replacement, parent dir rename, unlink,
   inherited fds, and missing open_id anchors (unproven -> partial observation, exact_causal=0).
3. Legacy `pf.trace.v2` and pre-7.7 SQLite NULL `read_evidence` preservation without silent upgrade.
4. `pf show` CLI text/JSON, `Reconciliation.producer_provenance`, and `StalenessEngine` tagging.
5. In-flight active-trace overlay applying v3 read evidence consistently.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

from pf_core.active_trace import ActiveTraceEntry
from pf_core.activity import ActivityRecorder, get_activity, list_activities
from pf_core.cli import PFCliDispatcher
from pf_core.contracts import (
    PF_TRACE_LEGACY_SCHEMA_VERSION,
    PF_TRACE_SCHEMA_VERSION,
    AccessMode,
    ReadEvidence,
    ReadObservationKind,
    TraceEventFrame,
    TraceEventKind,
)
from pf_core.observer import parse_trace_lines, summarize_trace
from pf_core.read_evidence import normalize_read_evidence
from pf_core.reconcile import Reconciliation
from pf_core.staleness import StalenessEngine
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_core.view import View


def _make_store(tmp_path: Path, files: dict[str, bytes | str]) -> Store:
    seed = tmp_path / "seed"
    seed.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        dst = seed / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            dst.write_bytes(content)
        else:
            dst.write_text(content, encoding="utf-8")
    return Store.initialize(tmp_path / "pf-state" / "store.sqlite3", seed, origin="test:tb4-r3-7.7")


def _write_via_view(view: View, relpath: str, payload: bytes | str) -> None:
    raw = payload.encode("utf-8") if isinstance(payload, str) else payload
    pid = os.getpid()
    try:
        view.node(relpath)
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, pid)
    except OSError:
        parts = relpath.split("/")[:-1]
        cur = ""
        for part in parts:
            cur = f"{cur}/{part}" if cur else part
            try:
                view.node(cur)
            except OSError:
                view.create(cur, stat.S_IFDIR | 0o755, pid)
        fh = view.create(relpath, stat.S_IFREG | 0o644, pid)
    view.write(fh, raw, 0, pid)
    view.flush(fh, pid)
    view.release(fh, pid)


def _v3(
    kind: TraceEventKind,
    ts_ns: int,
    pid: int,
    *,
    ppid: int | None = None,
    path: str | None = None,
    dst_path: str | None = None,
    syscall: str | None = None,
    mode: AccessMode | None = None,
    flags: int | None = None,
    exit_code: int | None = None,
    cmd: str | None = None,
    extra: dict[str, object] | None = None,
) -> TraceEventFrame:
    return TraceEventFrame(
        kind=kind,
        ts_ns=ts_ns,
        pid=pid,
        ppid=ppid,
        tgid=pid,
        syscall=syscall,
        path=path,
        dst_path=dst_path,
        mode=mode,
        flags=flags,
        exit_code=exit_code,
        cmd=("cmd" if cmd is None and kind == TraceEventKind.CMD_START else cmd),
        extra=extra or {},
        schema_version=PF_TRACE_SCHEMA_VERSION,
    )


def _v2(
    kind: TraceEventKind,
    ts_ns: int,
    pid: int,
    *,
    ppid: int | None = None,
    path: str | None = None,
    mode: AccessMode | None = None,
    exit_code: int | None = None,
) -> TraceEventFrame:
    return TraceEventFrame(
        kind=kind,
        ts_ns=ts_ns,
        pid=pid,
        ppid=ppid,
        tgid=pid,
        path=path,
        mode=mode,
        exit_code=exit_code,
        cmd=("cmd" if kind == TraceEventKind.CMD_START else None),
        schema_version=PF_TRACE_LEGACY_SCHEMA_VERSION,
    )


def test_normalize_v3_distinguishes_open_eof_error_map_read_exec_and_is_idempotent() -> None:
    events = (
        _v3(TraceEventKind.CMD_START, 10, 10, ppid=1),
        _v3(TraceEventKind.EXEC, 15, 10, ppid=1, path="/app/run.sh", syscall="execve"),
        _v3(TraceEventKind.OPEN, 20, 10, ppid=1, path="/app/open_only.cfg", mode=AccessMode.READ, extra={"open_id": 1, "fd": 3}),
        _v3(TraceEventKind.OPEN, 25, 10, ppid=1, path="/app/empty.cfg", mode=AccessMode.READ, extra={"open_id": 2, "fd": 4}),
        _v3(TraceEventKind.READ, 26, 10, ppid=1, path="/app/empty.cfg", syscall="read", extra={"open_id": 2, "fd": 4, "result": "eof", "bytes": 0}),
        _v3(TraceEventKind.OPEN, 30, 10, ppid=1, path="/app/err.cfg", mode=AccessMode.READ, extra={"open_id": 3, "fd": 5}),
        _v3(TraceEventKind.READ, 31, 10, ppid=1, path="/app/err.cfg", syscall="read", extra={"open_id": 3, "fd": 5, "result": "error", "bytes": 0, "errno": 9}),
        _v3(TraceEventKind.OPEN, 35, 10, ppid=1, path="/app/zero_data.cfg", mode=AccessMode.READ, extra={"open_id": 4, "fd": 6}),
        _v3(TraceEventKind.READ, 36, 10, ppid=1, path="/app/zero_data.cfg", syscall="read", extra={"open_id": 4, "fd": 6, "result": "data", "bytes": 0}),
        _v3(TraceEventKind.OPEN, 40, 10, ppid=1, path="/app/mapped.bin", mode=AccessMode.READ, extra={"open_id": 5, "fd": 7}),
        _v3(TraceEventKind.MAP, 41, 10, ppid=1, path="/app/mapped.bin", syscall="mmap", extra={"open_id": 5, "fd": 7, "prot": 1, "map_flags": 2}),
        _v3(TraceEventKind.OPEN, 45, 10, ppid=1, path="/app/rw_probe.cfg", mode=AccessMode.READ_WRITE, extra={"open_id": 6, "fd": 8}),
        _v3(TraceEventKind.OPEN, 50, 10, ppid=1, path="/app/real.txt", mode=AccessMode.READ, extra={"open_id": 7, "fd": 9}),
        _v3(TraceEventKind.READ, 51, 10, ppid=1, path="/app/real.txt", syscall="preadv2", extra={"open_id": 7, "fd": 9, "result": "data", "bytes": 17}),
        _v3(TraceEventKind.MAP, 52, 10, ppid=1, path="/app/real.txt", syscall="mmap", extra={"open_id": 7, "fd": 9, "prot": 1, "map_flags": 2}),
        _v3(TraceEventKind.PROC_EXIT, 90, 10, ppid=1, exit_code=0),
        _v3(TraceEventKind.CMD_END, 95, 10, ppid=1, exit_code=0),
    )

    norm1 = normalize_read_evidence(events)
    assert norm1.read_evidence == ReadEvidence.SYSCALL
    # Idempotency check.
    norm2 = normalize_read_evidence(norm1.events)
    assert norm2.events == norm1.events
    assert norm2.read_evidence == ReadEvidence.SYSCALL

    obs = summarize_trace(events, workspace_root="/app")
    assert obs.read_evidence == ReadEvidence.SYSCALL
    assert obs.read_paths == ("real.txt",)
    assert obs.exec_paths == ("run.sh",)
    assert obs.write_paths == ("rw_probe.cfg",)
    obs_kinds = {(p, k) for p, k, _ in obs.read_observations}
    assert ("open_only.cfg", "open") in obs_kinds
    assert ("empty.cfg", "eof") in obs_kinds
    assert ("err.cfg", "error") in obs_kinds
    assert ("mapped.bin", "map") in obs_kinds
    # `real.txt` was truly read, so its open/map observations are superseded.
    assert not any(p == "real.txt" for p, _ in obs_kinds)


def test_identity_detach_marks_unproven_and_excludes_from_exact_edges(tmp_path: Path) -> None:
    """Rename, target replacement, parent-dir rename, unlink, deleted flag, and post-first-read
    detach on an inherited fd all turn positive-byte reads into `unproven` partial evidence."""
    store = _make_store(
        tmp_path,
        {
            "pf.toml": '[derived]\ninclude = ["out/*.dat"]\n',
            "a.cfg": "a\n",
            "b.cfg": "b\n",
            "other.cfg": "other\n",
            "dir/sub.cfg": "sub\n",
            "del.cfg": "del\n",
            "inh.cfg": "inh\n",
            "good.txt": "good\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)

        scope = rec.begin_activity("identity-edge-cases", ".")
        _write_via_view(view, "out/a.dat", "v1\n")

        events = (
            _v3(TraceEventKind.CMD_START, 10, 10, ppid=1),
            _v3(TraceEventKind.EXEC, 11, 10, ppid=1, path="/usr/bin/prog"),
            # 1) Opened then renamed away before read -> unproven
            _v3(TraceEventKind.OPEN, 20, 10, ppid=1, path="/app/a.cfg", mode=AccessMode.READ, extra={"open_id": 1, "fd": 3}),
            _v3(TraceEventKind.RENAME, 25, 10, ppid=1, path="/app/a.cfg", dst_path="/app/a_moved.cfg"),
            _v3(TraceEventKind.READ, 30, 10, ppid=1, path="/app/a.cfg", syscall="read", extra={"open_id": 1, "fd": 3, "result": "data", "bytes": 2}),
            # 2) Opened then replaced by rename target before read -> unproven
            _v3(TraceEventKind.OPEN, 35, 10, ppid=1, path="/app/b.cfg", mode=AccessMode.READ, extra={"open_id": 2, "fd": 4}),
            _v3(TraceEventKind.RENAME, 40, 10, ppid=1, path="/app/other.cfg", dst_path="/app/b.cfg"),
            _v3(TraceEventKind.READ, 45, 10, ppid=1, path="/app/b.cfg", syscall="read", extra={"open_id": 2, "fd": 4, "result": "data", "bytes": 2}),
            # 3) Parent directory renamed between open and read -> unproven
            _v3(TraceEventKind.OPEN, 50, 10, ppid=1, path="/app/dir/sub.cfg", mode=AccessMode.READ, extra={"open_id": 3, "fd": 5}),
            _v3(TraceEventKind.RENAME, 55, 10, ppid=1, path="/app/dir", dst_path="/app/dir2"),
            _v3(TraceEventKind.READ, 60, 10, ppid=1, path="/app/dir/sub.cfg", syscall="read", extra={"open_id": 3, "fd": 5, "result": "data", "bytes": 4}),
            # 4) Opened then unlinked before read -> unproven
            _v3(TraceEventKind.OPEN, 65, 10, ppid=1, path="/app/del.cfg", mode=AccessMode.READ, extra={"open_id": 4, "fd": 6}),
            _v3(TraceEventKind.UNLINK, 70, 10, ppid=1, path="/app/del.cfg"),
            _v3(TraceEventKind.READ, 75, 10, ppid=1, path="/app/del.cfg", syscall="read", extra={"open_id": 4, "fd": 6, "result": "data", "bytes": 4}),
            # 5) Inherited fd with deleted=True -> unproven
            _v3(TraceEventKind.READ, 78, 10, ppid=1, path="/app/inh.cfg", syscall="read", extra={"open_id": 5, "fd": 7, "result": "data", "bytes": 4, "inherited": True, "deleted": True}),
            # 6) Truly proven read of good.txt
            _v3(TraceEventKind.OPEN, 80, 10, ppid=1, path="/app/good.txt", mode=AccessMode.READ, extra={"open_id": 6, "fd": 8}),
            _v3(TraceEventKind.READ, 82, 10, ppid=1, path="/app/good.txt", syscall="read", extra={"open_id": 6, "fd": 8, "result": "data", "bytes": 5}),
            _v3(TraceEventKind.OPEN, 85, 10, ppid=1, path="/app/out/a.dat", mode=AccessMode.TRUNCATE, extra={"open_id": 7, "fd": 9}),
            _v3(TraceEventKind.PROC_EXIT, 90, 10, ppid=1, exit_code=0),
            _v3(TraceEventKind.CMD_END, 95, 10, ppid=1, exit_code=0),
        )
        act = rec.finish_activity(scope, events=events, workspace_root="/app", exit_code=0)

        assert act.read_evidence == ReadEvidence.SYSCALL
        assert [r.path for r in act.reads] == ["good.txt"]
        unproven_paths = {o.path for o in act.read_observations if o.kind == ReadObservationKind.UNPROVEN}
        assert unproven_paths == {"a.cfg", "b.cfg", "dir/sub.cfg", "del.cfg", "inh.cfg"}

        # Partial evidence must mark artifact incomplete (`exact_causal=0`) while preserving `good.txt`.
        wrow = store.db.execute(
            "SELECT exact_causal, input_group FROM pf_activity_writes WHERE act_id=? AND path='out/a.dat'",
            (act.act_id,),
        ).fetchone()
        assert wrow is not None
        assert int(wrow["exact_causal"]) == 0
        assert wrow["input_group"]

        # Editing unproven `a.cfg` must NOT trigger a staleness alert; editing `good.txt` MUST.
        _write_via_view(view, "a.cfg", "a-edited\n")
        assert StalenessEngine(store, "w1").analyze().stale_artifacts == ()

        _write_via_view(view, "good.txt", "good-edited\n")
        stale = StalenessEngine(store, "w1").analyze().stale_artifacts
        assert len(stale) == 1
        assert stale[0].artifact_path == "out/a.dat"
        assert stale[0].producer_read_evidence == "syscall"
        assert stale[0].direct_drifts[0].input_path == "good.txt"

        with store.read_transaction():
            head = int(store.db.execute("SELECT MAX(id) FROM publications").fetchone()[0])
            reconciler = Reconciliation(store, "w1", head)
            prov = reconciler.producer_provenance(reconciler.local("out/a.dat"), session_hint="w1")
        assert prov["freshness"]["read_evidence"] == "syscall"
        assert prov["freshness"]["complete"] is False
    finally:
        store.close()


def test_legacy_v2_and_pre_7_7_null_rows_preserved_without_silent_upgrade(tmp_path: Path) -> None:
    """Legacy `pf.trace.v2` traces and pre-7.7 NULL `read_evidence` rows retain open-implies-read
    edges and are explicitly tagged `legacy_open` across DB, CLI, reconciliation, and staleness."""
    store = _make_store(
        tmp_path,
        {
            "pf.toml": '[derived]\ninclude = ["out/*.dat"]\n',
            "unused.cfg": "k=1\n",
            "real.txt": "r=1\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        runner = ValidationRunner(store, "w1", tmp_path / "ws", boundary=view)
        cli = PFCliDispatcher(runner)

        # 1) Legacy pf.trace.v2 JSONL stream (open-only on unused.cfg)
        v2_jsonl = [
            json.dumps({"schema_version": "pf.trace.v2", "kind": "cmd_start", "ts_ns": 10, "pid": 10, "cmd": "old"}),
            json.dumps({"schema_version": "pf.trace.v2", "kind": "exec", "ts_ns": 12, "pid": 10, "path": "/bin/sh"}),
            json.dumps({"schema_version": "pf.trace.v2", "kind": "open", "ts_ns": 15, "pid": 10, "path": "/app/unused.cfg", "mode": "r"}),
            json.dumps({"schema_version": "pf.trace.v2", "kind": "open", "ts_ns": 20, "pid": 10, "path": "/app/out/old.dat", "mode": "w_trunc"}),
            json.dumps({"schema_version": "pf.trace.v2", "kind": "proc_exit", "ts_ns": 25, "pid": 10, "exit_code": 0}),
            json.dumps({"schema_version": "pf.trace.v2", "kind": "cmd_end", "ts_ns": 30, "pid": 10, "exit_code": 0}),
        ]
        parsed_v2 = parse_trace_lines(v2_jsonl)
        assert parsed_v2.warnings == ()  # v2 is explicitly supported without schema warnings

        s1 = runner.recorder.begin_activity("legacy-v2", ".")
        _write_via_view(view, "out/old.dat", "old\n")
        a1 = runner.recorder.finish_activity(s1, events=parsed_v2.events, workspace_root="/app", exit_code=0)
        assert a1.read_evidence == "legacy_open"
        assert [r.path for r in a1.reads] == ["unused.cfg"]

        # Simulate a pre-7.7 store row where `activities.read_evidence` is NULL.
        with store.transaction():
            store.db.execute("UPDATE activities SET read_evidence = NULL WHERE act_id = ?", (a1.act_id,))
        reloaded = get_activity(store, a1.act_id)
        assert reloaded is not None
        assert reloaded.read_evidence == "legacy_open"
        assert list_activities(store, "w1")[0].read_evidence == "legacy_open"

        # Verify `pf show a1` surfaces legacy_open explicitly.
        show_txt = cli.dispatch(["show", a1.act_id]).stdout
        assert "read_evidence: legacy_open" in show_txt
        show_json = json.loads(cli.dispatch(["show", a1.act_id, "--json"]).stdout)
        assert show_json["activity"]["read_evidence"] == "legacy_open"

        # 2) New pf.trace.v3 activity in the same store: open-only unused.cfg -> 0 reads, syscall tag.
        s2 = runner.recorder.begin_activity("new-v3", ".")
        _write_via_view(view, "out/new.dat", "new\n")
        v3_events = (
            _v3(TraceEventKind.CMD_START, 100, 20, ppid=1),
            _v3(TraceEventKind.EXEC, 102, 20, ppid=1, path="/usr/bin/prog"),
            _v3(TraceEventKind.OPEN, 105, 20, ppid=1, path="/app/unused.cfg", mode=AccessMode.READ, extra={"open_id": 1, "fd": 3}),
            _v3(TraceEventKind.OPEN, 108, 20, ppid=1, path="/app/real.txt", mode=AccessMode.READ, extra={"open_id": 2, "fd": 4}),
            _v3(TraceEventKind.READ, 110, 20, ppid=1, path="/app/real.txt", syscall="read", extra={"open_id": 2, "fd": 4, "result": "data", "bytes": 4}),
            _v3(TraceEventKind.OPEN, 115, 20, ppid=1, path="/app/out/new.dat", mode=AccessMode.TRUNCATE, extra={"open_id": 3, "fd": 5}),
            _v3(TraceEventKind.PROC_EXIT, 120, 20, ppid=1, exit_code=0),
            _v3(TraceEventKind.CMD_END, 125, 20, ppid=1, exit_code=0),
        )
        a2 = runner.recorder.finish_activity(s2, events=v3_events, workspace_root="/app", exit_code=0)
        assert a2.read_evidence == "syscall"
        assert [r.path for r in a2.reads] == ["real.txt"]
        assert [(o.path, o.kind) for o in a2.read_observations] == [("unused.cfg", "open")]

        show_a2 = cli.dispatch(["show", a2.act_id]).stdout
        assert "NO READ EDGE: unused.cfg@v1 (open)" in show_a2
        assert "read_evidence: legacy_open" not in show_a2

        # Edit unused.cfg: legacy out/old.dat stays stale (tagged legacy_open), v3 out/new.dat stays fresh!
        _write_via_view(view, "unused.cfg", "k=2\n")
        stale = StalenessEngine(store, "w1").analyze().stale_artifacts
        assert [s.artifact_path for s in stale] == ["out/old.dat"]
        assert stale[0].producer_read_evidence == "legacy_open"

        with store.read_transaction():
            head = int(store.db.execute("SELECT MAX(id) FROM publications").fetchone()[0])
            reconciler = Reconciliation(store, "w1", head)
            prov_old = reconciler.producer_provenance(reconciler.local("out/old.dat"), session_hint="w1")
            prov_new = reconciler.producer_provenance(reconciler.local("out/new.dat"), session_hint="w1")
        assert prov_old["freshness"]["read_evidence"] == "legacy_open"
        assert prov_new["freshness"]["read_evidence"] == "syscall"
        assert prov_new["freshness"]["complete"] is True
    finally:
        store.close()


def test_inflight_staleness_overlay_respects_v3_read_evidence(tmp_path: Path) -> None:
    """In-flight test overlay ignores v3 open-only frames and records positive-byte reads."""
    store = _make_store(
        tmp_path,
        {
            "unused.cfg": "a=1\n",
            "real.py": "VAL = 1\n",
            "tests/test_ok.py": "def test_one(): assert True\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        trace_path = tmp_path / "live.jsonl"
        import struct
        import time

        from pf_core.plugin_api import PluginRegistry
        from pf_plugins import register_default_plugins

        plugins = PluginRegistry()
        register_default_plugins(plugins)

        base_ns = time.time_ns()
        live_events = (
            _v3(TraceEventKind.CMD_START, base_ns, 10, ppid=1, cmd="pytest"),
            _v3(
                TraceEventKind.EXEC,
                base_ns + 1000,
                11,
                ppid=10,
                path="/usr/bin/pytest",
                extra={"unit_seq": 1, "argv": ["pytest", "tests/test_ok.py"]},
            ),
            _v3(TraceEventKind.OPEN, base_ns + 2000, 11, ppid=10, path="/app/unused.cfg", mode=AccessMode.READ, extra={"open_id": 1, "fd": 3}),
            _v3(TraceEventKind.OPEN, base_ns + 2500, 11, ppid=10, path="/app/real.py", mode=AccessMode.READ, extra={"open_id": 2, "fd": 4}),
            _v3(TraceEventKind.READ, base_ns + 2600, 11, ppid=10, path="/app/real.py", syscall="read", extra={"open_id": 2, "fd": 4, "result": "data", "bytes": 8}),
            _v3(TraceEventKind.OPEN, base_ns + 2700, 11, ppid=10, path="/app/tests/test_ok.py", mode=AccessMode.READ, extra={"open_id": 3, "fd": 5}),
            _v3(TraceEventKind.READ, base_ns + 2800, 11, ppid=10, path="/app/tests/test_ok.py", syscall="read", extra={"open_id": 3, "fd": 5, "result": "data", "bytes": 26}),
            _v3(TraceEventKind.PROC_EXIT, base_ns + 5000, 11, ppid=10, exit_code=0),
        )
        trace_path.write_text("".join(ev.to_jsonl() for ev in live_events), encoding="utf-8")

        stdio_path = tmp_path / "live.stdio"
        payload = b"tests/test_ok.py::test_one PASSED\n1 passed in 0.01s\n"
        hdr = struct.pack("<IB3xQQqI", 1, 1, 1, 10, base_ns + 4000, len(payload))
        stdio_path.write_bytes(b"PFSTDIO1" + hdr + payload)

        pre_snap = {r["path"]: dict(r) for r in store.snapshot("w1")}
        entry = ActiveTraceEntry(
            store_path=tmp_path / "pf-state" / "store.sqlite3",
            session_id="w1",
            act_id="a_live",
            cmd="pytest",
            cwd=".",
            host_trace_path=trace_path,
            host_stdio_path=stdio_path,
            workspace_root="/app",
            pre_snapshot=pre_snap,
            started_ns=base_ns - 1000,
        )
        eng = StalenessEngine(store, "w1", plugins=plugins)
        # Edit unused.cfg -> must NOT make any in-flight overlay test stale!
        _write_via_view(view, "unused.cfg", "a=2\n")
        res1 = eng.analyze(active_trace=entry, attempt_id="a_live")
        assert res1.stale_tests == ()

        # Edit truly-read real.py -> MUST surface the in-flight overlay stale test!
        _write_via_view(view, "real.py", "VAL = 2\n")
        res2 = eng.analyze(active_trace=entry, attempt_id="a_live")
        assert len(res2.stale_tests) == 1
        assert res2.stale_tests[0].nodeid == "tests/test_ok.py::test_one"
        assert res2.stale_tests[0].direct_drifts[0].input_path == "real.py"

        # Ensure _extract_overlay_read_ts on normalized stream excludes unused.cfg.
        norm = normalize_read_evidence(live_events)
        ts_map = StalenessEngine._extract_overlay_read_ts(norm.events, "/app")
        assert "unused.cfg" not in ts_map
        assert "real.py" in ts_map
    finally:
        store.close()
