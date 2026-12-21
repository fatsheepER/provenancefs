import json
from dataclasses import replace

import pytest

from pf_core.cli import PFCliDispatcher
from pf_core.validation import ValidationRunner
from pf_core.view import View
from pf_runner.host_provider import Provider
from tests.test_w1_cli_axi import _make_store, _write_via_view


@pytest.mark.parametrize(
    "args", [["cat", "x"], ["show", "x", "--json"], ["diff"], ["diff", "x@v1", "x"], ["note", "x", "private"]]
)
def test_pending_draft(tmp_path, args):
    with _make_store(tmp_path, {"x": "before"}) as store:
        for w in ["w1", "w2"]:
            store.dispatch(w, worker_id=w)
        v = View(store, "w1")
        cli = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path, boundary=v))
        other = PFCliDispatcher(ValidationRunner(store, "w2", tmp_path, boundary=View(store, "w2")))
        v.begin_command()
        _write_via_view(v, "x", "after")
        n = store.db.execute("select count(*) from versions").fetchone()[0]
        result = cli.dispatch(args)
        assert result.exit_code == 0, result
        if args[0] == "note":
            assert "private" not in other.dispatch(["show", "x", "--json"]).stdout
            _write_via_view(v, "x", "later")
            assert "private" not in cli.dispatch(["show", "x", "--json"]).stdout
        else:
            assert "after" in result.stdout
            assert cli.dispatch(args).stdout == result.stdout
            assert store.db.execute("select count(*) from versions").fetchone()[0] == n
        assert cli.dispatch(["cat", "--at", "pub:1", "x"]).stdout == "before"
        assert other.dispatch(["cat", "x"]).stdout == "before"
        v.end_command()


def test_cache_clock_rendering():
    p = Provider.openai_gpt_62_sol()
    for provider, supported in [
        (p, True),
        (replace(p, model="older"), False),
        (replace(p, endpoint="https://example.org/v1/responses"), False),
    ]:
        payload = {"instructions": "keep", "input": [{"role": "user", "content": "task"}]}
        refs = {}
        provider.render_clock(payload, refs, 1, 12.345)
        assert ("12.345" in payload["instructions"]) == supported
        assert json.dumps(payload).count("12.345") == 1
        assert payload["instructions"].startswith("keep")


def test_cache_wire_archive_and_retry(monkeypatch):
    import sqlite3

    from pf_runner import cache_observations as cache
    from pf_runner import host_archive as ar

    db = sqlite3.connect(":memory:")
    ar.init_session_db_schema(db)
    p = Provider.openai_gpt_62_sol()
    items = [{"role": "user", "content": "Step 2 budget remaining at dispatch: task text"}]
    for n in range(1, 5):
        payload = {
            "model": p.model,
            "input": items,
            "instructions": "unchanged",
            "prompt_cache_options": {"ttl": "30m"},
        }
        refs = {}
        p.render_clock(payload, refs, 2, 20 - n)
        if n == 3:
            monkeypatch.setenv("PF_CACHE_DIAGNOSTICS", "0")
        fact = cache.prepare(db, payload, refs, p.identity, "same", 2)
        assert fact["reason"] == ("cold" if n == 1 else "retained")
        assert payload["prompt_cache_options"].get("comparison_response_id") == ("r1" if n == 2 else None)
        wire = ar.encode(payload)
        num, key = ar.start_attempt(db, str(n), wire, p.identity, step_index=2)
        cache.record(db, num, fact)
        ar.finish_attempt(db, num, 1, "ok", dict(id=f"r{n}", model=p.model, usage={"input_tokens": 24}))
        assert db.execute("select cached_tokens,cache_write_tokens from attempts where id=?", (num,)).fetchone() == (
            None,
            None,
        )
        assert ar.load_frozen_body(db, key) == wire
        restored = json.loads(wire)
        cache.detach(restored, refs, ar.review_input)
        assert restored["input"] == items and restored["instructions"] == "unchanged"
        assert restored["prompt_cache_options"] == {"ttl": "30m"}
        items = items + [dict(role="user", content=str(n))]
    assert cache.diagnostic(dict(type="miss", reason="expired", read_tokens=27, id="private")) == dict(
        type="miss", reason="expired", read_tokens=27
    )
    clock = {"role": "user", "content": "clock"}
    old = {"messages": [*items, clock]}
    cache.detach(old, {"step_clock": clock}, ar.review_input)
    assert old["messages"] == items
    with pytest.raises(ValueError):
        cache.detach(old, {"step_clock": clock}, ar.review_input)
    assert old["messages"] == items


def test_checkpoint_pending_scope(tmp_path):
    from pf_core.checkpoints import Features

    with _make_store(tmp_path, {"x": "before", "dir/y": "second"}) as store:
        store.dispatch("w1")
        v = View(store, "w1")
        cli = PFCliDispatcher(
            ValidationRunner(store, "w1", tmp_path, boundary=v), checkpoints=Features(True, True, True, True)
        )
        v.begin_command()
        _write_via_view(v, "x", "")
        _write_via_view(v, "added", "new")
        v.unlink("dir/y", 1)
        for cmd in ("status", "impact", "check"):
            assert cli.dispatch([cmd, "--json"]).exit_code == 0
        assert cli.dispatch(["cat", "added"]).stdout == "new"
        assert cli.dispatch(["cat", "x"]).stdout == ""
        assert cli.dispatch(["cat", "dir/y"]).exit_code == 1
        assert cli.dispatch(["diff", "*.bad"]).exit_code == 1
        assert cli.dispatch(["diff", "--from", "1", "--to", "current", "--name-only"]).stdout.splitlines() == [
            "added",
            "dir/y",
            "x",
        ]
        assert not store.drafts("w1")
        v.end_command()


def test_pending_note_rollback(tmp_path, monkeypatch):
    from pf_core.store import Store

    with _make_store(tmp_path, {"x": "old"}) as store:
        store.dispatch("w1")
        view = View(store, "w1")
        cli = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path, boundary=view))
        cid = view.begin_command()
        _write_via_view(view, "x", "new")

        def fail(*a):
            raise ValueError("note fault")

        with monkeypatch.context() as m:
            m.setattr(Store, "set_file_note", fail)
            assert cli.dispatch(["note", "x", "test"]).exit_code
        assert not store.drafts("w1")
        assert cli.dispatch(["cat", "x"]).stdout == "new"
        assert cli.dispatch(["note", "x", "test"]).exit_code == 0
        view.end_command(cid)


def test_pending_open_rename_and_targeted_flush(tmp_path):
    import os

    with _make_store(tmp_path, {"x": "before", "other": "base", "dir/y": "y"}) as store:
        store.dispatch("w1")
        v = View(store, "w1")
        cli = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path, boundary=v))
        cid = v.begin_command()
        _write_via_view(v, "other", "intermediate")
        fd = v.open("x", os.O_RDWR, 1)
        v.write(fd, b"after!", 0, 1)
        assert cli.dispatch(["cat", "x"]).stdout == "after!"
        assert cli.dispatch(["note", "x", "first"]).exit_code == 0
        assert [d["path"] for d in store.drafts("w1")] == ["x"]
        v.write(fd, b"later!", 0, 1)
        v.release(fd)
        assert cli.dispatch(["cat", "x"]).stdout == "later!"
        assert "first" not in cli.dispatch(["show", "x", "--json"]).stdout
        v.rename("other", "dir/new", 1)
        assert cli.dispatch(["cat", "other"]).exit_code
        assert cli.dispatch(["cat", "dir/new"]).stdout == "intermediate"
        _write_via_view(v, "other", "rebuilt")
        assert cli.dispatch(["cat", "other"]).stdout == "rebuilt"
        assert cli.dispatch(["diff", "--name-only", "dir"]).stdout == "dir/new\n"
        v.end_command(cid)


def test_pending_note_publish_and_sync(tmp_path):
    with _make_store(tmp_path, {"x": "original"}) as store:
        views = []
        for worker in ("w1", "w2"):
            store.dispatch(worker, worker_id=worker)
            views.append(View(store, worker))
        first, other = [PFCliDispatcher(ValidationRunner(store, v.session, tmp_path, boundary=v)) for v in views]
        cid = views[0].begin_command()
        _write_via_view(views[0], "x", "changed")
        assert first.dispatch(["note", "x", "specific"]).exit_code == 0
        assert "specific" not in other.dispatch(["show", "x", "--json"]).stdout
        assert first.dispatch(["publish", "-m", "share"]).exit_code == 0
        views[0].end_command(cid)
        assert other.dispatch(["sync"]).exit_code == 0
        assert "specific" in other.dispatch(["show", "x", "--json"]).stdout
        assert "specific" not in other.dispatch(["show", "x@v1", "--json"]).stdout


def test_cache_tool_timeline_all_exits():
    from pf_core.timing import mark, timed

    receipts = []

    @timed(lambda t, *a: receipts.append(t))
    def work(fail):
        mark("subprocess")
        if fail:
            raise RuntimeError
        mark("receipt")
        return 1

    assert work(False) == 1
    with pytest.raises(RuntimeError):
        work(True)
    assert len(receipts) == 2
    for t in receipts:
        assert sum(end - start for _, start, end in t["spans"]) == t["elapsed_ns"]


def test_pending_large_and_literal_refs(tmp_path):
    import hashlib

    from pf_core.checkpoints import Features
    from pf_core.current import current

    with _make_store(tmp_path, {"a@v2": "literal", "x": "small"}) as store:
        store.dispatch("w1")
        view = View(store, "w1")
        cli = PFCliDispatcher(
            ValidationRunner(store, "w1", tmp_path, boundary=view), checkpoints=Features(True, True, True, True)
        )
        cid = view.begin_command()
        data = b"\x00" * (4 * 1024 * 1024)
        _write_via_view(view, "x", data)
        with current(store, "w1", view) as pending:
            assert pending["x"]["sha256"] == hashlib.sha256(data).hexdigest()
            assert pending["x"]["data"] is None
        for args in (["diff", "--json"], ["diff", "--from=pub:1", "--to=current", "--json"]):
            result = cli.dispatch(args)
            assert result.exit_code == 0, result
            item = json.loads(result.stdout)["items"][0]
            assert item["kind"] == "binary" and item["right"]["state"] == "pending"
        assert cli.dispatch(["cat", "--at=pub:1", "literal:a@v2"]).stdout == "literal"
        for ref in ("pub:0", "pub:-1", "pub:9223372036854775808", "pub:cp:1", "pub:pub:1"):
            assert cli.dispatch(["cat", "--at", ref, "x"]).exit_code == 2
        assert not store.drafts("w1")
        view.end_command(cid)


@pytest.mark.parametrize("data", [b"old", b"new"])
def test_pending_note_outside_command(tmp_path, data):
    import os

    with _make_store(tmp_path, {"x": "old"}) as store:
        store.dispatch("w1")
        view = View(store, "w1")
        cli = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path, boundary=view))
        fd = view.open("x", os.O_RDWR, 1)
        view.write(fd, data, 0, 1)
        assert cli.dispatch(["cat", "x"]).stdout == data.decode()
        response = cli.dispatch(["note", "x", "pinned", "--json"])
        assert response.exit_code == 0, response
        assert "pinned" in cli.dispatch(["show", "x", "--json"]).stdout
        view.write(fd, b"end", 0, 1)
        view.release(fd)
        assert "pinned" not in cli.dispatch(["show", "x", "--json"]).stdout


@pytest.mark.parametrize("temporary", ["notice", "review"])
def test_cache_removing_temporary_inputs(temporary):
    from pf_runner import cache_observations as cache
    from pf_runner.host_archive import review_input

    provider = Provider.openai_gpt_62_sol()
    durable = [
        dict(role="developer", content="rules"),
        dict(role="user", content="request"),
        dict(type="reasoning", encrypted_content="opaque"),
        dict(type="function_call", call_id="c"),
        dict(type="function_call_output", call_id="c", output="result"),
    ]
    extra = [dict(role="user", content="notice")]
    refs = dict(notice_inputs=extra)
    if temporary == "review":
        refs["review"] = dict(epoch=3)
    payload = dict(input=durable + extra + ([review_input(refs["review"])] if "review" in refs else []), store=False)
    provider.render_clock(payload, refs, 1, 7.5)
    prev = cache.describe(payload, refs, provider.identity, "worker")
    assert prev["boundary"] == temporary
    cache.detach(payload, refs, review_input)
    assert payload == dict(input=durable, store=False)
    provider.render_clock(payload, refs, None, None)
    assert "instructions" not in payload
    now = cache.describe(payload, refs, provider.identity, "worker")
    cache.compare(now, payload["input"], prev)
    assert now["reason"] == temporary and now["preserved"] is False


@pytest.mark.parametrize("rewrite", ["same", "replace", "revert", "open", "rename"])
@pytest.mark.parametrize("release", ["publish", "discard"])
def test_pending_same_bytes_note_is_private(tmp_path, rewrite, release):
    import os

    with _make_store(tmp_path, {"x": "before", "untouched": "original"}) as store:
        for worker in ("w1", "w2"):
            store.dispatch(worker, worker_id=worker)
        v = View(store, "w1")
        cli = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path, boundary=v))
        peer = PFCliDispatcher(ValidationRunner(store, "w2", tmp_path, boundary=View(store, "w2")))
        if rewrite == "open":
            fd = v.open("x", os.O_RDWR, 1)
            v.write(fd, b"before", 0, 1)
        else:
            cid = v.begin_command()
            if rewrite == "replace":
                v.unlink("x", 1)
            elif rewrite == "revert":
                _write_via_view(v, "x", "temporary")
            if rewrite == "rename":
                _write_via_view(v, "untouched", "original")
                _write_via_view(v, "tmp", "before")
                v.rename("tmp", "x", 1)
            else:
                _write_via_view(v, "x", "before")

        assert not cli.dispatch(["diff", "--name-only"]).stdout
        assert not store.drafts("w1")
        result = cli.dispatch(["note", "x", "private-rewrite", "--json"])
        assert result.exit_code == 0, result
        assert json.loads(result.stdout)["is_draft"]
        assert "private-rewrite" in cli.dispatch(["show", "x", "--json"]).stdout
        assert "private-rewrite" not in peer.dispatch(["show", "x", "--json"]).stdout
        if rewrite == "open":
            v.release(fd)
        else:
            v.end_command(cid)
        assert [d["path"] for d in store.drafts("w1")] == ["x"]
        assert cli.dispatch(["sync"]).exit_code == 0
        assert "private-rewrite" in cli.dispatch(["show", "x", "--json"]).stdout
        assert cli.dispatch([release, "x", "-m", "finish"]).exit_code == 0
        assert peer.dispatch(["sync"]).exit_code == 0
        assert ("private-rewrite" in peer.dispatch(["show", "x", "--json"]).stdout) == (release == "publish")
        assert "private-rewrite" not in peer.dispatch(["show", "x@v1", "--json"]).stdout
        assert cli.dispatch(["note", "x@v1", "explicit-history"]).exit_code == 0
        assert "explicit-history" in peer.dispatch(["show", "x@v1", "--json"]).stdout
