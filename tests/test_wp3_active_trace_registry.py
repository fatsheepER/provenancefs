"""Unit & integration tests for WP-3 Part 1: ActiveTraceRegistry and attempt_id plumbing."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pf_core.active_trace import (
    ACTIVE_TRACE_REGISTRY,
    ActiveTraceEntry,
    ActiveTraceRegistry,
    active_trace_scope,
    get_active_trace,
    is_concrete_store_path,
    list_active_traces_for_session,
    register_active_trace,
    unregister_active_trace,
)
from pf_core.cli import PFCliDispatcher
from pf_core.contracts import RpcRequestFrame
from pf_core.observer import CommandObservation, ObservedCommandResult, derive_stdio_path
from pf_core.store import Store
from pf_core.validation import DEFAULT_PF_TRACE_HOST_BIN, ValidationRunner
from pf_runner import host_loop
from pf_runner.host_loop import ToolCancelled, _run_traced_shell


def _make_entry(
    store_path: str | Path,
    *,
    session_id: str = "w1",
    act_id: str = "a1",
    cmd: str = "pytest tests/",
    cwd: str = ".",
    host_trace_path: Path | None = None,
    host_stdio_path: Path | None = None,
    workspace_root: str | None = "/workspace",
    pre_snapshot: dict[str, dict[str, Any]] | None = None,
    started_ns: int = 1_000_000,
) -> ActiveTraceEntry:
    base_dir = Path(store_path).parent if str(store_path) != ":memory:" else Path("/tmp")
    trace_path = host_trace_path or (base_dir / f"{act_id}.jsonl")
    stdio_path = host_stdio_path if host_stdio_path is not None else Path(derive_stdio_path(trace_path))
    return ActiveTraceEntry(
        store_path=Path(store_path),
        session_id=session_id,
        act_id=act_id,
        cmd=cmd,
        cwd=cwd,
        host_trace_path=trace_path,
        host_stdio_path=stdio_path,
        workspace_root=workspace_root,
        pre_snapshot=pre_snapshot if pre_snapshot is not None else {"app.py": {"version_id": 1, "version": 1}},
        started_ns=started_ns,
    )


def _fake_observed(
    *,
    returncode: int = 0,
    stdout: bytes = b"ok\n",
    stderr: bytes = b"",
    attempt_id: str | None = None,
    cmd_label: str | None = None,
    cancelled: bool = False,
) -> ObservedCommandResult:
    return ObservedCommandResult(
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
        observation=CommandObservation(
            attempt_id=attempt_id,
            cmd=cmd_label,
            exit_code=returncode,
            duration_ms=5,
        ),
        events=(),
        host_timed_out=False,
        cancelled=cancelled,
    )


# ---------------------------------------------------------------------------
# 1. ActiveTraceEntry & ActiveTraceRegistry core semantics
# ---------------------------------------------------------------------------


def test_active_trace_entry_immutability_and_path_normalization(tmp_path: Path) -> None:
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    link_dir = tmp_path / "link"
    link_dir.symlink_to(real_dir)

    db_real = real_dir / "store.sqlite3"
    db_link = link_dir / "store.sqlite3"
    db_dotdot = real_dir / "sub" / ".." / "store.sqlite3"

    raw_snap = {"src/app.py": {"version_id": 7, "version": 2, "sha256": "abc"}}
    entry = _make_entry(db_link, pre_snapshot=raw_snap)

    # Resolved canonical store_path matches across symlink / `..` / str / Path
    assert entry.store_path == db_real.resolve()
    assert entry.key == (db_real.resolve(), "w1", "a1")

    reg = ActiveTraceRegistry()
    reg.register(entry)
    assert reg.get(str(db_real), "w1", "a1") is entry
    assert reg.get(db_link, "w1", "a1") is entry
    assert reg.get(db_dotdot, "w1", "a1") is entry

    # Frozen dataclass & immutable pre_snapshot proxy
    with pytest.raises(FrozenInstanceError):
        entry.cmd = "mutated"  # type: ignore[misc]
    with pytest.raises(TypeError):
        entry.pre_snapshot["new.py"] = {}  # type: ignore[index]
    # Mutating original input dict does not affect entry.pre_snapshot
    raw_snap["extra.py"] = {"version_id": 9}
    assert "extra.py" not in entry.pre_snapshot


def test_active_trace_registry_rejects_invalid_and_memory_paths(tmp_path: Path) -> None:
    assert is_concrete_store_path(None) is False
    assert is_concrete_store_path("") is False
    assert is_concrete_store_path(":memory:") is False
    assert is_concrete_store_path(Path(":memory:")) is False
    assert is_concrete_store_path("file::memory:?cache=shared") is False
    assert is_concrete_store_path("file:memdb1?mode=memory&cache=shared") is False
    assert is_concrete_store_path(tmp_path / "store.sqlite3") is True

    with pytest.raises(ValueError, match="concrete filesystem path"):
        ActiveTraceEntry(
            store_path=Path(":memory:"),
            session_id="w1",
            act_id="a1",
            cmd="echo hi",
            cwd=".",
            host_trace_path=tmp_path / "a1.jsonl",
            host_stdio_path=None,
            workspace_root=None,
            pre_snapshot={},
            started_ns=1,
        )

    with pytest.raises(ValueError, match="session_id"):
        _make_entry(tmp_path / "store.sqlite3", session_id="   ")

    with pytest.raises(ValueError, match="act_id"):
        _make_entry(tmp_path / "store.sqlite3", act_id="")

    reg = ActiveTraceRegistry()
    assert reg.get(":memory:", "w1", "a1") is None
    assert reg.get(None, "w1", "a1") is None
    assert reg.get(tmp_path / "store.sqlite3", "w1", None) is None
    assert reg.get(tmp_path / "store.sqlite3", "w1", "") is None
    assert reg.unregister(":memory:", "w1", "a1") is None
    assert reg.list_for_session(":memory:", "w1") == ()
    assert reg.list_for_session(tmp_path / "store.sqlite3", "") == ()


def test_active_trace_registry_list_scope_and_module_wrappers(tmp_path: Path) -> None:
    db1 = tmp_path / "s1" / "store.sqlite3"
    db2 = tmp_path / "s2" / "store.sqlite3"
    reg = ActiveTraceRegistry()

    e_late = _make_entry(db1, session_id="w1", act_id="a2", started_ns=200)
    e_early = _make_entry(db1, session_id="w1", act_id="a1", started_ns=100)
    e_other_sess = _make_entry(db1, session_id="w2", act_id="a1", started_ns=50)
    e_other_db = _make_entry(db2, session_id="w1", act_id="a1", started_ns=50)

    for e in (e_late, e_early, e_other_sess, e_other_db):
        reg.register(e)

    # Ordered by (started_ns, act_id) and strictly isolated by (store_path, session_id)
    assert reg.list_for_session(db1, "w1") == (e_early, e_late)
    assert reg.list_for_session(db1, "w2") == (e_other_sess,)
    assert reg.list_for_session(db2, "w1") == (e_other_db,)

    # Context manager cleans up on exception and never clobbers a replaced entry
    e_scope = _make_entry(db1, session_id="w1", act_id="a3", started_ns=300)
    with pytest.raises(RuntimeError, match="boom"), reg.active_trace_scope(e_scope) as yielded:
        assert yielded is e_scope
        assert reg.get(db1, "w1", "a3") is e_scope
        raise RuntimeError("boom")
    assert reg.get(db1, "w1", "a3") is None

    e_old = _make_entry(db1, session_id="w1", act_id="a4", cmd="old", started_ns=400)
    e_new = _make_entry(db1, session_id="w1", act_id="a4", cmd="new", started_ns=401)
    with reg.active_trace_scope(e_old):
        reg.register(e_new)
    assert reg.get(db1, "w1", "a4") is e_new

    # Module-level singleton convenience wrappers
    g_entry = _make_entry(db1, session_id="w_global", act_id="a99")
    try:
        register_active_trace(g_entry)
        assert get_active_trace(db1, "w_global", "a99") is g_entry
        assert list_active_traces_for_session(db1, "w_global") == (g_entry,)
        removed = unregister_active_trace(db1, "w_global", "a99")
        assert removed is g_entry
        assert get_active_trace(db1, "w_global", "a99") is None
    finally:
        unregister_active_trace(db1, "w_global", "a99")

    with active_trace_scope(g_entry):
        assert ACTIVE_TRACE_REGISTRY.get(db1, "w_global", "a99") is g_entry
    assert ACTIVE_TRACE_REGISTRY.get(db1, "w_global", "a99") is None


def test_active_trace_registry_thread_safety(tmp_path: Path) -> None:
    reg = ActiveTraceRegistry()
    db_a = tmp_path / "a.sqlite3"
    db_b = tmp_path / "b.sqlite3"
    errors: list[BaseException] = []

    def _worker(tid: int) -> None:
        try:
            db = db_a if (tid % 2 == 0) else db_b
            sess = f"w{tid % 4}"
            for i in range(40):
                act = f"a{tid}_{i}"
                entry = _make_entry(db, session_id=sess, act_id=act, started_ns=tid * 1000 + i)
                with reg.active_trace_scope(entry):
                    assert reg.get(db, sess, act) is entry
                    listed = reg.list_for_session(db, sess)
                    assert entry in listed
                assert reg.get(db, sess, act) is None
        except BaseException as exc:  # pragma: no cover - assertion path
            errors.append(exc)

    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = [pool.submit(_worker, tid) for tid in range(16)]
        for fut in futures:
            fut.result()

    assert errors == []
    assert len(reg) == 0


# ---------------------------------------------------------------------------
# 2. Cross-instance resolution & ordering guarantees (ValidationRunner + host_loop)
# ---------------------------------------------------------------------------


def _init_two_runner_store(tmp_path: Path) -> tuple[Path, Path, Store, Store, ValidationRunner, ValidationRunner]:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "app.py").write_text("x = 1\n", encoding="utf-8")
    db_path = tmp_path / "pf.sqlite3"

    init_store = Store.initialize(db_path, ws)
    try:
        init_store.dispatch("w1", worker_id="w1")
        init_store.dispatch("w2", worker_id="w2")
    finally:
        init_store.close()

    tool_store = Store(db_path)
    rpc_store = Store(db_path)
    tool_runner = ValidationRunner(tool_store, "w1", ws, trace_dir=tmp_path / "traces")
    rpc_runner = ValidationRunner(rpc_store, "w1", ws, trace_dir=tmp_path / "traces")
    return ws, db_path, tool_store, rpc_store, tool_runner, rpc_runner


def test_validation_runner_cross_instance_resolution_and_commit_ordering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, db_path, tool_store, rpc_store, tool_runner, rpc_runner = _init_two_runner_store(tmp_path)
    other_session_runner = ValidationRunner(rpc_store, "w2", ws, trace_dir=tmp_path / "traces")
    try:
        events_log: list[str] = []
        seen_during_run: list[ActiveTraceEntry | None] = []
        seen_during_finish: list[ActiveTraceEntry | None] = []
        seen_other_session: list[ActiveTraceEntry | None] = []
        captured_act_id: list[str] = []

        def _fake_run_observed(*args: Any, **kwargs: Any) -> ObservedCommandResult:
            attempt_id = kwargs["attempt_id"]
            captured_act_id.append(attempt_id)
            events_log.append("run_observed")
            seen_during_run.append(rpc_runner.resolve_active_trace(attempt_id))
            seen_other_session.append(other_session_runner.resolve_active_trace(attempt_id))
            return _fake_observed(attempt_id=attempt_id, cmd_label=kwargs.get("cmd_label"))

        orig_finish = tool_runner.recorder.finish_activity

        def _spy_finish(scope: Any, *args: Any, **kwargs: Any) -> Any:
            # Must STILL be registered before AND right after finish_activity commits to SQLite
            assert rpc_runner.resolve_active_trace(scope.act_id) is not None
            result = orig_finish(scope, *args, **kwargs)
            events_log.append("finish_committed")
            seen_during_finish.append(rpc_runner.resolve_active_trace(scope.act_id))
            # Verify SQLite row is already visible to rpc_store while still registered (zero visibility gap!)
            row = rpc_store.db.execute(
                "SELECT act_id, exit_code FROM activities WHERE act_id = ?",
                (scope.act_id,),
            ).fetchone()
            assert row is not None and row["exit_code"] == kwargs.get("exit_code")
            return result

        monkeypatch.setattr("pf_core.validation.run_observed_command", _fake_run_observed)
        monkeypatch.setattr(tool_runner.recorder, "finish_activity", _spy_finish)

        res = tool_runner.run(["echo", "hello"])
        act_id = captured_act_id[0]
        assert res.act_id == act_id
        assert events_log == ["run_observed", "finish_committed"]

        # Visible to the OTHER ValidationRunner instance (`rpc_runner`) during execution & commit
        entry = seen_during_run[0]
        assert entry is not None
        assert seen_during_finish[0] is entry
        assert seen_other_session[0] is None
        assert entry.store_path == db_path.resolve()
        assert entry.session_id == "w1"
        assert entry.act_id == act_id
        assert entry.cmd == "echo hello"
        assert entry.cwd == "."
        assert entry.host_stdio_path == Path(derive_stdio_path(entry.host_trace_path)).resolve()
        assert entry.workspace_root == str(ws.resolve())
        assert "app.py" in entry.pre_snapshot
        assert entry.started_ns > 0

        # Unregistered immediately once run() returns
        assert rpc_runner.resolve_active_trace(act_id) is None
        assert ACTIVE_TRACE_REGISTRY.list_for_session(db_path, "w1") == ()
    finally:
        tool_store.close()
        rpc_store.close()


def test_validation_runner_cleanup_on_command_error_finish_error_and_cancel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, db_path, tool_store, rpc_store, tool_runner, rpc_runner = _init_two_runner_store(tmp_path)
    try:
        # Case 1: run_observed_command raises -> finish_activity runs while registered, then unregistered
        seen_in_finish: list[bool] = []
        orig_finish = tool_runner.recorder.finish_activity

        def _spy_finish(scope: Any, *args: Any, **kwargs: Any) -> Any:
            seen_in_finish.append(rpc_runner.resolve_active_trace(scope.act_id) is not None)
            return orig_finish(scope, *args, **kwargs)

        def _boom_run(*_args: Any, **_kwargs: Any) -> ObservedCommandResult:
            raise OSError("trace exec failed")

        monkeypatch.setattr("pf_core.validation.run_observed_command", _boom_run)
        monkeypatch.setattr(tool_runner.recorder, "finish_activity", _spy_finish)

        with pytest.raises(OSError, match="trace exec failed"):
            tool_runner.run(["echo", "fail"])

        assert seen_in_finish == [True]
        assert ACTIVE_TRACE_REGISTRY.list_for_session(db_path, "w1") == ()

        # Case 2: finish_activity itself raises -> registry STILL unregisters (zero leak)
        def _ok_run(*_args: Any, **kwargs: Any) -> ObservedCommandResult:
            assert rpc_runner.resolve_active_trace(kwargs["attempt_id"]) is not None
            return _fake_observed(attempt_id=kwargs["attempt_id"])

        def _boom_finish(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("sqlite commit failed")

        monkeypatch.setattr("pf_core.validation.run_observed_command", _ok_run)
        monkeypatch.setattr(tool_runner.recorder, "finish_activity", _boom_finish)

        with pytest.raises(RuntimeError, match="sqlite commit failed"):
            tool_runner.run(["echo", "finish-boom"])

        assert ACTIVE_TRACE_REGISTRY.list_for_session(db_path, "w1") == ()

        # Case 3: cancelled run still cleans up cleanly
        monkeypatch.setattr(tool_runner.recorder, "finish_activity", orig_finish)
        cancel_ev = threading.Event()
        cancel_ev.set()

        def _cancelled_run(*_args: Any, **kwargs: Any) -> ObservedCommandResult:
            assert rpc_runner.resolve_active_trace(kwargs["attempt_id"]) is not None
            return _fake_observed(returncode=143, attempt_id=kwargs["attempt_id"], cancelled=True)

        monkeypatch.setattr("pf_core.validation.run_observed_command", _cancelled_run)
        res = tool_runner.run(["sleep", "5"], cancel_event=cancel_ev)
        assert res.cancelled is True
        assert ACTIVE_TRACE_REGISTRY.list_for_session(db_path, "w1") == ()
    finally:
        tool_store.close()
        rpc_store.close()


def test_host_loop_run_traced_shell_registration_ordering_and_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, db_path, tool_store, rpc_store, tool_runner, rpc_runner = _init_two_runner_store(tmp_path)
    trace_dir = tmp_path / "shell_traces"
    try:
        # 1. Normal exit: registered during run_observed_command AND during finish_activity commit, unregistered after
        observed_entries: list[ActiveTraceEntry | None] = []
        finish_still_registered: list[bool] = []
        orig_finish = tool_runner.recorder.finish_activity

        def _fake_run_observed(*_args: Any, **kwargs: Any) -> ObservedCommandResult:
            attempt_id = kwargs["attempt_id"]
            observed_entries.append(rpc_runner.resolve_active_trace(attempt_id))
            return _fake_observed(attempt_id=attempt_id, cmd_label=kwargs.get("cmd_label"))

        def _spy_finish(scope: Any, *args: Any, **kwargs: Any) -> Any:
            res = orig_finish(scope, *args, **kwargs)
            finish_still_registered.append(rpc_runner.resolve_active_trace(scope.act_id) is not None)
            row = rpc_store.db.execute(
                "SELECT act_id, exit_code FROM activities WHERE act_id = ?",
                (scope.act_id,),
            ).fetchone()
            assert row is not None and row["exit_code"] == kwargs.get("exit_code")
            return res

        monkeypatch.setattr(host_loop, "run_observed_command", _fake_run_observed)
        monkeypatch.setattr(tool_runner.recorder, "finish_activity", _spy_finish)

        out = _run_traced_shell(
            (),
            "/bin/sh",
            "pytest -q && pf status",
            trace_bin="/bin/true",
            host_trace_dir=trace_dir,
            container_trace_dir=None,
            workspace_root=str(ws),
            cwd=ws,
            activity_recorder=tool_runner.recorder,
            expose_act_id=True,
        )
        act_id = out["act_id"]
        entry = observed_entries[0]
        assert entry is not None
        assert entry.store_path == db_path.resolve()
        assert entry.session_id == "w1"
        assert entry.act_id == act_id
        assert entry.cmd == "pytest -q && pf status"
        assert entry.cwd == "."
        assert entry.host_stdio_path == Path(derive_stdio_path(entry.host_trace_path)).resolve()
        assert entry.workspace_root == str(ws)
        assert "app.py" in entry.pre_snapshot
        assert finish_still_registered == [True]
        assert rpc_runner.resolve_active_trace(act_id) is None
        assert ACTIVE_TRACE_REGISTRY.list_for_session(db_path, "w1") == ()

        # 2. Exception during run_observed_command -> finish runs + registry cleaned up
        def _boom_observed(*_args: Any, **kwargs: Any) -> ObservedCommandResult:
            assert rpc_runner.resolve_active_trace(kwargs["attempt_id"]) is not None
            raise RuntimeError("subprocess crash")

        monkeypatch.setattr(host_loop, "run_observed_command", _boom_observed)
        with pytest.raises(RuntimeError, match="subprocess crash"):
            _run_traced_shell(
                (),
                "/bin/sh",
                "bad cmd",
                trace_bin="/bin/true",
                host_trace_dir=trace_dir,
                container_trace_dir=None,
                workspace_root=str(ws),
                cwd=ws,
                activity_recorder=tool_runner.recorder,
            )
        assert ACTIVE_TRACE_REGISTRY.list_for_session(db_path, "w1") == ()

        # 3. Exception during finish_activity -> registry STILL cleaned up
        def _ok_observed(*_args: Any, **kwargs: Any) -> ObservedCommandResult:
            assert rpc_runner.resolve_active_trace(kwargs["attempt_id"]) is not None
            return _fake_observed(attempt_id=kwargs["attempt_id"])

        def _boom_finish(*_args: Any, **_kwargs: Any) -> Any:
            raise OSError("disk full during finish")

        monkeypatch.setattr(host_loop, "run_observed_command", _ok_observed)
        monkeypatch.setattr(tool_runner.recorder, "finish_activity", _boom_finish)
        with pytest.raises(OSError, match="disk full during finish"):
            _run_traced_shell(
                (),
                "/bin/sh",
                "cmd finish fails",
                trace_bin="/bin/true",
                host_trace_dir=trace_dir,
                container_trace_dir=None,
                workspace_root=str(ws),
                cwd=ws,
                activity_recorder=tool_runner.recorder,
            )
        assert ACTIVE_TRACE_REGISTRY.list_for_session(db_path, "w1") == ()

        # 4. Cancellation mid-command -> raises ToolCancelled and cleans up registry
        cancel_ev = threading.Event()

        def _cancel_observed(*_args: Any, **kwargs: Any) -> ObservedCommandResult:
            assert rpc_runner.resolve_active_trace(kwargs["attempt_id"]) is not None
            cancel_ev.set()
            return _fake_observed(returncode=143, attempt_id=kwargs["attempt_id"], cancelled=True)

        monkeypatch.setattr(host_loop, "run_observed_command", _cancel_observed)
        monkeypatch.setattr(tool_runner.recorder, "finish_activity", orig_finish)
        with pytest.raises(ToolCancelled):
            _run_traced_shell(
                (),
                "/bin/sh",
                "sleep 30",
                trace_bin="/bin/true",
                host_trace_dir=trace_dir,
                container_trace_dir=None,
                workspace_root=str(ws),
                cwd=ws,
                activity_recorder=tool_runner.recorder,
                cancel_event=cancel_ev,
            )
        assert ACTIVE_TRACE_REGISTRY.list_for_session(db_path, "w1") == ()
    finally:
        tool_store.close()
        rpc_store.close()


# ---------------------------------------------------------------------------
# 3. ValidationRunner.resolve_active_trace edge cases & CLI attempt_id plumbing
# ---------------------------------------------------------------------------


def test_resolve_active_trace_edge_cases(tmp_path: Path) -> None:
    ws, db_path, tool_store, rpc_store, _tool_runner, rpc_runner = _init_two_runner_store(tmp_path)
    try:
        assert rpc_runner.resolve_active_trace(None) is None
        assert rpc_runner.resolve_active_trace("") is None
        assert rpc_runner.resolve_active_trace("   ") is None
        assert rpc_runner.resolve_active_trace("a999") is None

        # Simulate a `:memory:` store on a runner-like object
        fake_mem_runner = SimpleNamespace(store=SimpleNamespace(path=":memory:"), session="w1")
        assert ValidationRunner.resolve_active_trace(fake_mem_runner, "a1") is None  # type: ignore[arg-type]

        # Simulate missing `path` attribute on a mock store
        fake_nopath_runner = SimpleNamespace(store=SimpleNamespace(), session="w1")
        assert ValidationRunner.resolve_active_trace(fake_nopath_runner, "a1") is None  # type: ignore[arg-type]

        # When registered under shared store_path, resolves cleanly
        entry = _make_entry(db_path, session_id="w1", act_id="a77")
        with active_trace_scope(entry):
            assert rpc_runner.resolve_active_trace("a77") is entry
        assert rpc_runner.resolve_active_trace("a77") is None
    finally:
        tool_store.close()
        rpc_store.close()


def test_cli_dispatcher_forwards_attempt_id_to_validation_runner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, db_path, tool_store, rpc_store, _tool_runner, rpc_runner = _init_two_runner_store(tmp_path)
    try:
        cli = PFCliDispatcher(rpc_runner)
        resolved_calls: list[tuple[str | None, ActiveTraceEntry | None]] = []
        orig_resolve = rpc_runner.resolve_active_trace

        def _spy_resolve(attempt_id: str | None) -> ActiveTraceEntry | None:
            found = orig_resolve(attempt_id)
            resolved_calls.append((attempt_id, found))
            return found

        monkeypatch.setattr(rpc_runner, "resolve_active_trace", _spy_resolve)

        # Backward compatibility: direct ValidationRunner calls without attempt_id still work
        assert rpc_runner.status().session_id == "w1"
        assert rpc_runner.check().session_id == "w1"
        assert rpc_runner.impact().session_id == "w1"
        assert [c[0] for c in resolved_calls] == [None, None, None]
        resolved_calls.clear()

        # Forward attempt_id through status (explicit & bare `pf`), check, and impact
        live_entry = _make_entry(db_path, session_id="w1", act_id="a42")
        with active_trace_scope(live_entry):
            r_bare = cli.dispatch([], attempt_id="a42")
            r_status = cli.dispatch(["status"], attempt_id="a42")
            r_check = cli.dispatch(["check"], attempt_id="a42")
            r_check_path = cli.dispatch(["check", "app.py"], attempt_id="a42")
            r_impact = cli.dispatch(["impact"], attempt_id="a42")
            r_impact_path = cli.dispatch(["impact", "app.py"], attempt_id="a42")
            r_rpc = cli.dispatch_request(
                RpcRequestFrame(
                    argv=("status", "--json"),
                    cwd=".",
                    attempt_id="a42",
                    session_id="w1",
                )
            )

        for resp in (r_bare, r_status, r_check, r_check_path, r_impact, r_impact_path, r_rpc):
            assert resp.exit_code == 0

        assert len(resolved_calls) == 7
        assert all(aid == "a42" and ent is live_entry for aid, ent in resolved_calls)
    finally:
        tool_store.close()
        rpc_store.close()


@pytest.mark.skipif(not DEFAULT_PF_TRACE_HOST_BIN.is_file(), reason="native/build/pf-trace not built")
@pytest.mark.real_stack
def test_real_pf_trace_live_registry_visibility_and_cleanup(tmp_path: Path) -> None:
    """Real `pf-trace` integration: `rpc_runner` observes live entry while `_run_traced_shell` runs."""
    ws, db_path, tool_store, rpc_store, tool_runner, rpc_runner = _init_two_runner_store(tmp_path)
    trace_dir = tmp_path / "real_traces"
    try:
        observed_live: list[ActiveTraceEntry] = []
        stop_poll = threading.Event()

        def _poller() -> None:
            while not stop_poll.is_set():
                entries = ACTIVE_TRACE_REGISTRY.list_for_session(db_path, "w1")
                if entries:
                    entry = rpc_runner.resolve_active_trace(entries[0].act_id)
                    if entry is not None:
                        observed_live.append(entry)
                        return
                time.sleep(0.01)

        poller = threading.Thread(target=_poller, daemon=True)
        poller.start()
        try:
            res = _run_traced_shell(
                (),
                "/bin/sh",
                "echo live-out; sleep 0.25",
                trace_bin=str(DEFAULT_PF_TRACE_HOST_BIN),
                host_trace_dir=trace_dir,
                container_trace_dir=None,
                workspace_root=str(ws),
                cwd=ws,
                activity_recorder=tool_runner.recorder,
                expose_act_id=True,
            )
        finally:
            stop_poll.set()
            poller.join(timeout=2.0)

        assert res["exit_code"] == 0
        assert len(observed_live) == 1
        live = observed_live[0]
        assert live.act_id == res["act_id"]
        assert live.host_trace_path.is_file()
        assert live.host_stdio_path is not None
        assert live.host_stdio_path.is_file()
        # Cleaned up after command completes
        assert rpc_runner.resolve_active_trace(live.act_id) is None
        assert ACTIVE_TRACE_REGISTRY.list_for_session(db_path, "w1") == ()

        # Same check via ValidationRunner.run()
        observed_live.clear()
        stop_poll.clear()
        poller2 = threading.Thread(target=_poller, daemon=True)
        poller2.start()
        try:
            run_res = tool_runner.run("echo run-live; sleep 0.25")
        finally:
            stop_poll.set()
            poller2.join(timeout=2.0)

        assert run_res.returncode == 0
        assert len(observed_live) == 1
        live2 = observed_live[0]
        assert live2.act_id == run_res.act_id
        assert live2.host_trace_path.is_file()
        assert live2.host_stdio_path is not None
        assert live2.host_stdio_path.is_file()
        assert rpc_runner.resolve_active_trace(live2.act_id) is None
        assert ACTIVE_TRACE_REGISTRY.list_for_session(db_path, "w1") == ()
    finally:
        tool_store.close()
        rpc_store.close()
