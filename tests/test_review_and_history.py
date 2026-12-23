"""Regressions for review delivery, byte streams, scopes and version evidence."""

import base64
import json

import pytest

from pf_core.cli import PFCliDispatcher
from pf_core.publication import publish
from pf_core.validation import ValidationRunner
from pf_core.view import View
from pf_runner.board import dispatch_board_cli
from pf_runner.free_board import FreeCollabBoardService
from pf_runner.host_loop import LocalToolWorkspace, run_session
from pf_runner.orchestrator import _TeamDelivery
from tests.test_board_turn_delivery import _dummy_provider, answer
from tests.test_w1_cli_axi import _make_store, _write_via_view


@pytest.fixture
def history(tmp_path):
    seed = {
        "doc": "line",
        "a@v1": "literal",
        "b@value": "a",
        "- x": "b",
        "zero": b"",
        "data": b"\x00\xff",
        "art.npz": b"abc\xff",
        "large": b"z" * 18202,
    }
    store = _make_store(tmp_path, seed)
    try:
        store.dispatch("w1", worker_id="w1")
        yield store, PFCliDispatcher(ValidationRunner(store, "w1", tmp_path)), seed
    finally:
        store.close()


def test_raw_bytes_and_opaque_references(history, tmp_path):
    store, cli, files = history
    for path, data in files.items():
        data = data if isinstance(data, bytes) else data.encode()
        ref = path + "@v1"
        assert cli.dispatch(["cat", "--", ref]).stdout_bytes() == data
        obj = json.loads(cli.dispatch(["cat", "--json", "--", ref]).stdout)
        assert (base64.b64decode(obj["content_b64"]) if "content_b64" in obj else obj["content"].encode()) == data
    for ref in [f"@v{i}" for i in range(1, 29)] + ["doc@v0", "doc@~1", "missing"]:
        raw = cli.dispatch(["cat", ref])
        assert raw.exit_code and raw.stderr and not raw.stdout_bytes()
        for args in (["--json", "cat", ref], ["cat", ref, "--json"]):
            error = cli.dispatch(args)
            assert error.exit_code and not json.loads(error.stdout)["complete"]
    assert cli.dispatch(["cat", "literal:a@v1"]).stdout == "literal"
    assert cli.dispatch(["cat", "doc"], cwd="/outside").exit_code
    assert cli.dispatch(["cat", str(tmp_path / "doc")], cwd="/outside").stdout == "line"
    assert cli.dispatch(["--cwd", ".", "cat", "doc"], cwd="/outside").stdout == "line"
    assert cli.dispatch(["diff", "b@value", "literal:a@v1"]).exit_code == 0
    assert cli.dispatch(["cat", "doc@v1", "--at", "1"]).exit_code


def test_publication_diff_directory_scopes(tmp_path):
    paths = ["api/client/http.go", "api/client/sub/a@v1", "api/client2/other", "doc"]
    with _make_store(tmp_path, dict.fromkeys(paths, "before")) as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        cli = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path))
        for path in paths:
            _write_via_view(view, path, "after")
        publish(store, "w1", "update", boundary=view)

        def names(*scopes, cwd=".", reverse=False):
            a, b = ("2", "1") if reverse else ("1", "2")
            result = cli.dispatch(["--cwd", cwd, "diff", "--from", a, "--to", b, "--name-only", *scopes])
            assert result.exit_code == 0, result.stderr
            return result.stdout.splitlines()

        assert names("api/client") == paths[:2]
        assert names("client/", "client/http.go", "client/sub", cwd="api", reverse=True) == paths[:2]
        assert names(".", cwd="api/client") == paths[:2]
        assert names("literal:api/client/sub/a@v1") == [paths[1]]
        for root in (".", "./", "/", "api/.."):
            assert names(root) == paths
        for invalid in ("missing", "../api", "api/client@v1"):
            assert cli.dispatch(["diff", "--from", "1", "--to", "2", ".", invalid]).exit_code


def test_publication_delta_retains_absence_and_uncertainty(history, monkeypatch):
    store, cli, _ = history
    view = View(store, "w1")
    _write_via_view(view, "doc", "after")
    _write_via_view(view, "added", "new")
    publish(store, "w1", "checkpoint", boundary=view)
    _write_via_view(view, "doc", "private")
    assert cli.dispatch(["cat", "--at", "1", "doc"]).stdout == "line"
    assert cli.dispatch(["cat", "--at", "2", "doc"]).stdout == "after"
    assert cli.dispatch(["cat", "--at", "2", "zero"]).exit_code == 0
    args = ["diff", "--from", "1", "--to", "2"]
    assert set(cli.dispatch([*args, "--name-only"]).stdout.splitlines()) == {"doc", "added"}
    result = json.loads(cli.dispatch([*args, "doc", "added", "zero", "--json"]).stdout)
    assert [i["action"] for i in result["items"]] == ["modify", "add", "unchanged"]
    assert result["items"][2]["right"]["publication"] == 1
    old = store.read_version_range
    monkeypatch.setattr(store, "read_version_range", lambda row, a, b: b"" if row["path"] == "doc" else old(row, a, b))
    failure = cli.dispatch([*args, "doc", "added", "--json"])
    result = json.loads(failure.stdout)
    assert failure.exit_code and not result["complete"]
    assert result["items"][0]["action"] == "unknown" and "diff" not in result["items"][0]
    assert result["items"][1]["action"] == "add"
    assert cli.dispatch(["diff", "doc@v1", "doc@v2"]).exit_code
    assert cli.dispatch(["cat", "doc"]).exit_code


@pytest.mark.parametrize("trunk", ["pub:9", "b" * 40])
def test_bound_review_recovery(tmp_path, trunk, monkeypatch):
    with FreeCollabBoardService(
        tmp_path / "board",
        worker_ids=("w1", "w2", "w3"),
        run_id="r",
        require_review_ready=True,
        get_trunk_version_fn=lambda: trunk,
        prepare_review_view_fn=lambda n, t: (f"/review/{n}", "sealed"),
    ) as board:
        for w in ("w1", "w2", "w3"):
            board.declare_ready(w)

        def finalize():
            return dispatch_board_cli(board, ["finalize", "--epoch", "1", "--json"], worker_id="w3")

        assert json.loads(finalize().stdout)["error_code"] == "review_delivery_pending"
        assert board.review_reference("w1", 1, "r") is None
        old = board.review_reference("w3", 1, "r")
        board.set_review_view_ready(1, review_dir="/review/1", manifest_digest="sealed")
        delivery = _TeamDelivery(board, "r", "w3", 1)
        delivery.acknowledge(dict(**delivery.scope, review=old, sources={}, logical_id="old", attempt_id=1))
        assert finalize().exit_code

        def send(p, s, body, obs):
            assert trunk in body and "Read-only review:" in body and "board finalize --epoch 1" in body
            assert finalize().exit_code
            return answer(obs)

        def crash(*args, **kwargs):
            raise InterruptedError

        with monkeypatch.context() as patch:
            patch.setattr(board, "mark_review_prompt_persisted", crash)
            with pytest.raises(InterruptedError):
                run_session(
                    tmp_path,
                    _dummy_provider(),
                    LocalToolWorkspace(tmp_path, trace_enabled=False),
                    "task",
                    transport=send,
                    turn_delivery=delivery,
                )
        assert finalize().exit_code
        for _ in range(2):
            delivery.reconcile_before_wakeup(tmp_path / "session.sqlite3")
        assert finalize().exit_code == 0


@pytest.mark.parametrize(
    "args", [["note"], ["wait", "-m"], ["ready", "-m"], ["wake", "all", "-m"], ["finalize", "--epoch", "1", "-m"]]
)
def test_unicode_limit_is_atomic(tmp_path, args):
    with FreeCollabBoardService(tmp_path, worker_ids=("w1", "w2", "w3"), run_id="r", max_note_chars=3) as board:
        before = board.max_event_id("w1")
        err = dispatch_board_cli(board, [*args, "  中e\u0301x  ", "--json"], worker_id="w1")
        data = json.loads(err.stdout)
        assert (data["max_chars"], data["actual_chars"], data["excess_chars"], data["applied"]) == (3, 4, 1, False)
        assert board.max_event_id("w1") == before
        for msg in (" 中a ", " 中e\u0301 "):
            assert dispatch_board_cli(board, ["note", msg], worker_id="w1").exit_code == 0


def test_previous_discard_is_acknowledged_only_on_success(tmp_path, history):
    import sqlite3

    from pf_core.dead_ends import discard
    from pf_core.queries import FileQueries
    from pf_runner.host_provider import ProviderError
    from tests.test_tb4_r3_2_7_stage2_acceptance import _tool_call_msg

    store, _, _ = history
    view = View(store, "w1")
    _write_via_view(view, "doc", "PRIVATE UNPUBLISHED TEXT")
    discard(store, "w1", note="already covered by peer", boundary=view)
    store.db.execute("UPDATE pf_dead_ends SET last_failed_act_id='a1950',last_exit_code=1")

    def check_recipient(worker):
        store.dispatch(worker, worker_id=worker)
        q = FileQueries(store, worker)
        row = q.show("d1")[1].to_dict()
        assert not row["diff_blob_sha256"] and not row["diff"] and not row["discarded"]
        assert not row["last_failed_act_id"] and not row["last_exit_code"]

        class Workspace(LocalToolWorkspace):
            def bind_notice_delivery(self, pending):
                q.pending_notices = pending
                return q.confirm_notices

            def mark_notices_selected(self, pending, *, logical_id=None, attempt_id=None):
                q.mark_notices_selected(pending, logical_id=logical_id, attempt_id=attempt_id)

            def set_call_context(self, **kwargs):
                self.context = kwargs

            def call(self, name, args):
                ctx = q.on_file_touch("doc", **self.context)
                assert ctx.text
                # Simulate a trimmed receipt. The final payload must still carry the notice.
                return {"output": "cut", "truncated": True}

        sent = []
        seen_eids: list[str] = []

        def delivered():
            return store.db.execute(
                "select count(*) from pf_notice_deliveries "
                "where session=? and kind='dead_end' and delivery_state='delivered'",
                (worker,),
            ).fetchone()[0]

        def send(p, s, body, obs):
            sent.append(body)
            assert not delivered()
            answer(obs)
            if len(sent) == 1:
                return _tool_call_msg("inspect", "ignored")
            row = store.db.execute(
                "select event_id, delivery_state from pf_notice_deliveries where session=? and kind='dead_end'",
                (worker,),
            ).fetchone()
            assert row is not None and row["event_id"] and row["delivery_state"] == "selected_for_request"
            seen_eids.append(str(row["event_id"]))
            assert (
                body.count("already covered by peer") == 1
                and "a1950" not in body
                and "PRIVATE UNPUBLISHED TEXT" not in body
            )
            if len(sent) == 2:
                raise ProviderError("transient", "retry")
            return answer(obs)

        run_session(
            tmp_path / worker,
            _dummy_provider(),
            Workspace(tmp_path, trace_enabled=False),
            "task",
            transport=send,
            wait=lambda _: None,
        )
        assert len(sent) == 3 and delivered() == 1 and not q.on_file_touch("doc").text
        assert len(seen_eids) == 2 and seen_eids[0] == seen_eids[1]
        with sqlite3.connect(tmp_path / worker / "session.sqlite3") as db:
            groups = json.loads(db.execute("select detail from events where kind='pf_context_received'").fetchone()[0])
            q.confirm_notices(groups["groups"])
            assert delivered() == 1 and groups["attempt_id"] == 3

    for worker in ("w2", "w3"):
        check_recipient(worker)


def test_unknown_counts_vacuum_and_numeric_boundaries(tmp_path):
    import sqlite3

    from pf_runner.contracts import PF_STATE_DIRNAME, Arm
    from pf_runner.metrics import _slice_pf_store_step_counts
    from pf_runner.run_lock import capture_step_watermarks

    root = tmp_path / PF_STATE_DIRNAME
    root.mkdir()

    def marks():
        return capture_step_watermarks(tmp_path, arm=Arm.PF)

    def count(start, end):
        return _slice_pf_store_step_counts(tmp_path, watermarks_start=start, watermarks_end=end)

    assert count(None, None) == (None,) * 5
    with sqlite3.connect(root / "store.sqlite3", isolation_level=None) as db:
        db.execute("create table pf_dead_ends(dead_end_id text primary key, note text)")
        db.execute("create table pf_notice_deliveries(k text primary key)")
        db.execute("create table pf_sync_events(wrong_field int)")
        start = marks()
        assert start["pf_sync_events_max_id"] == -2 and start["publications_max_id"] == -1
        for last, high in [(0, 1), (1, 9), (9, 10), (10, 99), (99, 100), (100, 1000)]:
            db.executemany(
                "insert into pf_dead_ends values(?,?)",
                [(f"d{i}", "reason" if i == high else "") for i in range(last + 1, high + 1)],
            )
            db.execute("insert or replace into pf_notice_deliveries(rowid,k) values(?,?)", (high * 5, "k"))
            db.execute("vacuum")
            end = marks()
            assert end["pf_dead_ends_max_id"] == high
            assert "pf_notice_deliveries_max_id" not in end
            for _ in range(2):
                assert count(start, end) == (None, None, None, high - last, 1)
                assert count(end, end)[-2:] == (0, 0)
                assert count(end, start)[-2:] == (None, None)
            start = end


def test_isolated_review_cwd_and_literal_suffix(history):
    _, cli, _ = history
    for args in (["cat", "doc"], ["cat", "/review/doc"], ["diff", "doc"], ["log", "doc"], ["show", "doc"]):
        assert json.loads(cli.dispatch([*args, "--json"], cwd="/review").stdout)["error_code"] == "outside_workspace"
    assert cli.dispatch(["diff", "--from", "1", "--to", "1", "literal:a@v1"]).exit_code == 0
    assert cli.dispatch(["diff", "--from", "1", "--to", "1", "a@v1"]).exit_code != 0


def test_help_flags_belonging_to_a_child_are_not_pf_help():
    from pf_runner.pf_runtime import _detect_pf_subcommand

    assert _detect_pf_subcommand(["run", "--check", "echo", "--help"]) == ("run", False, False)
    assert _detect_pf_subcommand(["run", "--at", "3", "--help"]) == ("run", False, True)


def test_rebuilt_review_replaces_failed_turn(tmp_path):
    from pf_runner.host_provider import ProviderError

    with FreeCollabBoardService(
        tmp_path / "board",
        worker_ids=("w1", "w2", "w3"),
        run_id="r",
        require_review_ready=True,
        get_trunk_version_fn=lambda: "pub:4",
        prepare_review_view_fn=lambda n, t: ("/review/1", "initial"),
    ) as board:
        for worker in ("w1", "w2", "w3"):
            board.declare_ready(worker)
        delivery = _TeamDelivery(board, "r", "w3", 1)
        sent = []

        def send(provider, sid, body, obs):
            sent.append(json.loads(body))
            assert not board.get_acceptance_epoch(1).prompt_persisted
            if len(sent) == 1:
                assert "initial" in body
                board.set_review_view_ready(1, review_dir="/review/1", manifest_digest="replacement")
                raise ProviderError("transient", "retry")
            assert "replacement" in body and "initial" not in body
            return answer(obs)

        run_session(
            tmp_path,
            _dummy_provider(),
            LocalToolWorkspace(tmp_path, trace_enabled=False),
            "task",
            transport=send,
            wait=lambda _: None,
            turn_delivery=delivery,
        )
        assert len(sent) == 2 and board.get_acceptance_epoch(1).prompt_persisted


def test_damaged_and_non_regular_content(history, tmp_path):
    import os

    store, cli, _ = history
    view = View(store, "w1")
    view.create("dir", 0o40755, os.getpid())
    view.create("link", 0o120777, os.getpid(), b"doc")
    for ref in ("dir", "link"):
        result = cli.dispatch(["cat", ref])
        assert result.exit_code and not result.stdout_bytes() and "metadata_only" in result.stderr
    view.unlink("doc", os.getpid())
    publish(store, "w1", "remove", boundary=view)
    assert json.loads(cli.dispatch(["cat", "--at", "2", "doc", "--json"]).stdout)["error_code"] == "deleted"
    _write_via_view(view, "doc", "recreated")
    publish(store, "w1", "recreate", boundary=view)
    for before, after, kind in [(1, 2, "delete"), (2, 3, "add"), (1, 3, "modify")]:
        r = cli.dispatch(["diff", "--from", str(before), "--to", str(after), "doc", "--json"])
        assert json.loads(r.stdout)["items"][0]["action"] == kind
    store.db.execute("UPDATE versions SET sha256=NULL WHERE path='doc' AND trunk_version=1")
    assert "unavailable" in cli.dispatch(["cat", "doc@v1"]).stderr


def test_fifo_writer_outliving_process_is_incomplete(tmp_path):
    import os

    from pf_core.trace_stream import new_trace_channel, receive_stream

    pipe = new_trace_channel(tmp_path)
    archive = tmp_path / "trace.jsonl"
    with pytest.raises(OSError, match="writer still open"), receive_stream(pipe, archive):
        writer = os.open(pipe / archive.name, os.O_WRONLY)
        os.write(writer, b"partial")
    os.close(writer)
    assert archive.read_bytes() == b"partial" and not list(pipe.iterdir())
    assert (tmp_path / "trace.jsonl.incomplete").is_file()


def test_closed_archive_uses_explicit_links_and_nulls(tmp_path):
    import hashlib
    import sqlite3

    from pf_runner.evidence_audit import audit_run
    from pf_runner.host_archive import init_session_db_schema, store_body

    scope = dict(run_id="r", step_index=1, worker_id="w1", segment_id="s", window_id="w")
    (tmp_path / "cli_archive_state.json").write_text(
        json.dumps(
            dict(
                run_id="r",
                windows={"w": dict(**scope, clean_close=True, sqlite_verified=True, state="closed", committed_count=4)},
            )
        )
    )
    worker = tmp_path / "workers/w1"
    worker.mkdir(parents=True)
    body = json.dumps(
        {"messages": [{"role": "tool", "tool_call_id": "c", "content": "secret tool output"}]}, separators=(",", ":")
    )
    digest = hashlib.sha256(body.encode()).hexdigest()
    with sqlite3.connect(worker / "session.sqlite3") as db:
        init_session_db_schema(db)
        store_body(db, digest, body)
        for i, lid in enumerate(("lid", "next"), 1):
            db.execute(
                """insert into attempts(id,logical_id,body_hash,provider,started,status,purpose,step_index,charge_for_fuse)
                values(?,?,?,'{}',0,'ok','turn',1,0)""",
                (i, lid, digest),
            )
        db.execute("""insert into receipts(logical_id,call_id,name,arguments,result,step_index)
            values('lid','c','bash','{}','{"act_id":"a1","exit_code":0}',1)""")
        commands = ["cat", "check:help", "checkpoint", "checkpoints", "checkpoint:help", "checkpoints:help"]
        for i, (cid, cmd) in enumerate([*(("c", cmd) for cmd in commands), (None, "check")]):
            ev = dict(
                **scope, invocation_id=f"i{i}", logical_id="lid", call_id=cid, family="pf", subcommand=cmd, exit_code=1
            )
            db.execute("insert into events(kind,detail,step_index) values('cli_rpc_exec',?,1)", (json.dumps(ev),))
    report = audit_run(tmp_path)
    assert "secret tool output" not in json.dumps(report)
    assert report["incomplete_windows"] == ["w"] and report["usage"]["unknown"] == 2 and report["cost"] is None
    first, second, *checkpoints, last = report["calls"]
    assert [c["kind"] for c in checkpoints] == ["mutation", "query", "help", "help"]
    assert first["receipt"] == second["receipt"] == 1 and first["activity"] == "a1"
    assert first["requests"] == [1] and first["tool_in_input"] and first["next_request"] == 2
    assert first["exit_code"] == 1 and first["shell_exit"] == 0
    assert second["kind"] == "help" and last["kind"] == "unknown" and last["receipt"] is None


def test_activity_expansion_preserves_all_edges(history, monkeypatch):
    from pf_core.queries import FileQueries

    _, cli, _ = history
    edges = [{"handle": f"item{i}@v1"} for i in range(12)]
    activity = dict(
        act_id="a9", session_id="w1", exit_code=0, duration_ms=1, cmd="build", cwd=".", reads=edges, writes=edges
    )
    monkeypatch.setattr(FileQueries, "show", lambda *a, **kw: ("activity", {"activity": activity}))
    preview = cli.dispatch(["show", "a9"]).stdout
    assert preview.count("+2 more; run `pf show a9 --json`") == 2 and "item11@v1" not in preview
    full = json.loads(cli.dispatch(["show", "a9", "--json"]).stdout)
    assert full["activity"]["reads"] == full["activity"]["writes"] == edges


def test_multiline_status_is_lossless_before_ack(tmp_path):
    from pf_runner.free_board import _format_status_text

    note = 'line 1, "quoted"\r\nline 2\\n literal\n\u2028end'
    with FreeCollabBoardService(tmp_path / "board", worker_ids=("w1", "w2", "w3"), run_id="r") as board:
        seq = board.post_note(note, worker_id="w2").event_seq
        delivery = _TeamDelivery(board, "r", "w1", 1)
        status = _format_status_text(board.status_snapshot(worker_id="w1", full=True), rows=delivery.snapshot_rows)
        assert dispatch_board_cli(board, ["status", "--full"], worker_id="w1").stdout == status

        def send(p, s, body, obs):
            items = json.loads(body)["messages"]
            lines = [line for m in items if m["role"] == "user" for line in m["content"].splitlines()]
            rows = [line.split(",", 2)[2] for line in lines if line.strip().startswith(f"{seq},w2,")]
            assert len(rows) == 1 and json.loads(rows[0]) == note
            assert not board.has_acked_event("w1", seq)
            return answer(obs)

        run_session(
            tmp_path,
            _dummy_provider(),
            LocalToolWorkspace(tmp_path, trace_enabled=False),
            status,
            transport=send,
            turn_delivery=delivery,
        )
        assert board.has_acked_event("w1", seq)


def test_fifo_timeout_racing_guard_close_still_drains(tmp_path, monkeypatch):
    import select
    import threading
    from types import SimpleNamespace

    from pf_core import trace_stream

    closing = threading.Event()

    class Reader(threading.Thread):
        def join(self, *args, **kwargs):
            closing.set()
            return super().join(*args, **kwargs)

    polling = threading.Event()

    class DelayedPoll:
        def __init__(self):
            self.real = select.poll()

        def register(self, *args):
            self.real.register(*args)

        def poll(self, timeout):
            if not polling.is_set():
                polling.set()
                # A timeout that started while the guard was alive is delivered
                # after close. It cannot tell us whether a writer is still open.
                closing.wait(3)
                return []
            return self.real.poll(timeout)

    monkeypatch.setattr(trace_stream, "threading", SimpleNamespace(Thread=Reader, Event=threading.Event))
    monkeypatch.setattr(trace_stream, "select", SimpleNamespace(poll=DelayedPoll, POLLIN=select.POLLIN))
    channel = trace_stream.new_trace_channel(tmp_path)
    archive = tmp_path / "trace.jsonl"
    with trace_stream.receive_stream(channel, archive):
        assert polling.wait(3)
        (channel / archive.name).write_bytes(b"complete")
    assert archive.read_bytes() == b"complete"
    assert not list(channel.iterdir()) and not (tmp_path / "trace.jsonl.incomplete").exists()
