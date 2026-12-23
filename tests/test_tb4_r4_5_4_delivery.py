"""Trace generated risks through the real session loop and an offline transport."""

import json

import pytest

from pf_core.activity import ActivityRecorder
from pf_core.cli import PFCliDispatcher
from pf_core.cli_format import extract_mutation_auto_stale_blocks
from pf_core.notice_receipts import assemble_receipt
from pf_core.observer import CommandObservation
from pf_core.queries import FileQueries
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_core.view import View
from pf_runner.host_loop import LocalToolWorkspace, ProviderError, _ensure_notice_inputs, run_session
from pf_runner.pf_runtime import PFAnnotatedToolWorkspace
from tests.test_tb4_r3_2_7_stage2_acceptance import _tool_call_msg
from tests.test_tb4_r4_4_1_notice_dedupe_and_delivery import (
    _dummy_provider,
    _make_store,
    _ok_answer,
    _write_via_view,
)


def _setup(tmp_path, inputs):
    store, path = _make_store(
        tmp_path, {**dict.fromkeys(inputs, "1\n"), "test_sum.py": "def test_sum(): pass\n", "note": "0\n"}
    )
    store.dispatch("w1", worker_id="w1")
    view = View(store, "w1")
    rec = ActivityRecorder(store, "w1", boundary=view)
    scope = rec.begin_activity("pytest -v test_sum.py", ".")
    rec.finish_activity(
        scope,
        observation=CommandObservation(read_paths=(*inputs, "test_sum.py"), exit_code=0),
        stdout="test_sum.py::test_sum PASSED [100%]\n1 passed in 0.01s\n",
    )
    (tmp_path / "ws").mkdir()
    return store, path, view


def _publish(cli, view, n, attempt):
    _write_via_view(view, "note", f"{n}\n")
    response = cli.dispatch(["publish", "-m", "notes", "note"], attempt_id=attempt)
    assert response.exit_code == 0
    return response.stdout


@pytest.mark.parametrize(
    "mode", ["combined", "split", "redirect", "pipe", "second_only", "tail", "cut", "retry", "query_hidden"]
)
def test_delta_receipt_success_and_restart(tmp_path, mode):
    store, path, view = _setup(tmp_path, ["rate.py", "tax.py"])
    root = tmp_path / "ws"
    cli = PFCliDispatcher(ValidationRunner(store, "w1", root, boundary=view), managed_delivery=True)
    raw = []
    requests = []
    selected = []

    class Shell(LocalToolWorkspace):
        def call(self, name, arguments):
            aid = f"a{10 + len(raw)}"
            for i in [len(raw)] if mode == "split" else [0, 1]:
                _write_via_view(view, ("rate.py", "tax.py")[i], "2\n")
                raw.append(_publish(cli, view, i + 1, aid))
            text = raw[-1] if mode in ("split", "second_only") else "".join(raw)
            if mode == "cut":
                text = raw[0] + "x" * 1000 + raw[1] + "y" * 1000
            if mode == "tail":
                text = "x" * 1000 + raw[0] + "y" * 1000 + raw[1]
            if mode == "redirect":
                text = ""
            if mode == "pipe":
                text = text.splitlines(keepends=True)[0]
            if mode == "query_hidden":
                cli.dispatch(["status"], attempt_id=aid)
            return dict(exit_code=0, output=text, act_id=aid)

    def transport(provider, session, body, obs):
        tools = [json.loads(m["content"]) for m in json.loads(body)["messages"] if m["role"] == "tool"]
        if tools:
            requests.append(tools[-1]["output"])
            selected.append(
                [
                    tuple(r)
                    for r in store.db.execute(
                        "SELECT event_id, delivery_state FROM pf_stale_notice_events WHERE cmd='publish' ORDER BY id"
                    )
                ]
            )
            if mode == "retry" and len(requests) == 1:
                raise ProviderError("transient", "try again")
        answer = _ok_answer(obs)
        if len(tools) < (2 if mode == "split" else 1):
            return _tool_call_msg(str(len(tools)), "publish notes")
        return answer

    with store:
        ws = PFAnnotatedToolWorkspace(Shell(root, trace_enabled=False), store, "w1", str(root), cli_dispatcher=cli)
        run_session(
            tmp_path / "session",
            _dummy_provider(),
            ws,
            "review",
            transport=transport,
            wait=lambda _: None,
            tier1_max_tool_chars=540,
        )
        shown = [any("from " + name in text for text in requests) for name in ("rate.py", "tax.py")]
        assert shown == {
            "cut": [True, False],
            "tail": [False, True],
            "second_only": [False, True],
            "pipe": [False, False],
            "redirect": [False, False],
        }.get(mode, [True, True])
        if mode == "retry":
            assert selected[0] == selected[1] and requests == ["".join(raw)] * 2
        if mode != "split":
            assert [state for _, state in selected[-1]] == [
                "selected_for_request" if visible else "generated" for visible in shown
            ]
        assert [
            r[0]
            for r in store.db.execute(
                "SELECT delivery_state FROM pf_stale_notice_events WHERE cmd='publish' ORDER BY id"
            )
        ] == ["delivered" if visible else "generated" for visible in shown]
    with Store(path) as reopened:
        fresh_view = View(reopened, "w1")
        fresh = PFCliDispatcher(ValidationRunner(reopened, "w1", root, boundary=fresh_view), managed_delivery=True)
        later = _publish(fresh, fresh_view, 3, "a99")
        assert ["from " + name in later for name in ("rate.py", "tax.py")] == [not v for v in shown]
        assert all(name in fresh.dispatch(["status", "--all"]).stdout for name in ("rate.py", "tax.py"))


def test_final_request_proof_and_plain_history(tmp_path):
    store, _, view = _setup(tmp_path, ["rate.py"])
    with store:
        cli = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path / "ws", boundary=view), managed_delivery=True)
        _write_via_view(view, "rate.py", "2\n")
        with cli.capture_notice_frames() as frames:
            original = _publish(cli, view, 1, "a2")
        history = original * 2 + "error: intact\n"
        assert assemble_receipt(history, [], "a3") == (history, [])
        assert assemble_receipt(original, frames, "a3") == (original, [])
        out, events = assemble_receipt(original, frames, "a2")
        assert out == original and len(events) == 1
        event = dict(events[0], channel="stale_notice", call_id="call1", attempt_id="a2")
        for result, expected in [
            (dict(output=out, act_id="a2"), True),
            (dict(output=out.replace("rate.py", "fake.py"), act_id="a2"), False),
            (dict(output=out, act_id="a3"), False),
            (dict(folded_tier1=True, head=out), False),
            (dict(output=out, act_id="a2"), True),
        ]:
            # Round-trip the checkpoint as a restart would. Re-evaluate on every retry.
            event = json.loads(json.dumps(event))
            payload = {"input": [{"type": "function_call_output", "call_id": "call1", "output": json.dumps(result)}]}
            assert not _ensure_notice_inputs(payload, [event], lambda x: x)
            assert event["in_request"] is expected
        legacy = dict(event)
        legacy.pop("sha256")
        _ensure_notice_inputs(payload, [legacy], lambda x: x)
        assert not legacy["in_request"]


def test_standalone_discloses_remaining_causes_without_repeating_first_page(tmp_path):
    inputs = ["a.py", "b.py", "c.py"]
    store, _, view = _setup(tmp_path, inputs)
    with store:
        cli = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path / "ws", boundary=view))
        for name in inputs:
            _write_via_view(view, name, "2\n")
        first, second, third = [_publish(cli, view, i, None) for i in range(1, 4)]
        assert "from a.py" in first and "from b.py" in first and "from c.py" not in first
        assert "from c.py" in second and "from a.py" not in second and "from b.py" not in second
        assert "STALE TESTS" not in third


def test_same_shell_hidden_copy_does_not_consume_visible_copy(tmp_path):
    store, _, view = _setup(tmp_path, ["rate.py"])
    with store:
        cli = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path / "ws", boundary=view), managed_delivery=True)
        _write_via_view(view, "rate.py", "2\n")
        with cli.capture_notice_frames() as frames:
            first, second = [_publish(cli, view, i, "a2") for i in (1, 2)]
        for output in (first, second, first + second):
            result, events = assemble_receipt(output, frames, "a2")
            assert result.count("from rate.py") == len(events) == 1
            assert result.count("published:") == output.count("published:")
        assert store.db.execute("SELECT COUNT(*) FROM pf_stale_notice_events").fetchone()[0] == 1


def test_overflow_is_not_a_delivery_and_error_is_untouched(tmp_path):
    names = [f"input_{n}.py" for n in range(9)]
    store, _, view = _setup(tmp_path, names)
    with store:
        cli = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path / "ws", boundary=view), managed_delivery=True)
        raw = []
        with cli.capture_notice_frames() as frames:
            for i, name in enumerate(names):
                _write_via_view(view, name, "2\n")
                raw.append(_publish(cli, view, i + 1, "a2"))
        error = "error: STALE TESTS (2):\n  history should stay intact\n"
        context = "p" * 270
        output, events = assemble_receipt("".join(raw) + error, frames, "a2", context)
        assert output.endswith(error) and output.count("published:") == len(names)
        visible = [name for name in names if "from " + name in output]
        assert 0 < len(visible) == len(events) < len(names)

        blocks = extract_mutation_auto_stale_blocks(output)
        assert len(context) + 2 + len("\n".join(line for *_, rows in blocks for line in rows)) <= 600
        for group in events:
            group.update(channel="stale_notice", session="w1", attempt_id="a2", call_id="c")
        payload = {
            "messages": [{"role": "tool", "tool_call_id": "c", "content": json.dumps(dict(output=output, act_id="a2"))}]
        }
        _ensure_notice_inputs(payload, events, lambda x: x)
        assert all(g["in_request"] for g in events)

        queries = FileQueries(store, "w1")
        queries.mark_notices_selected(events)
        queries.confirm_notices(events)
        seen = store.load_notified_stale_drifts("w1", managed_delivery=True)
        assert {t.split(":")[1] for tokens in seen.values() for t in tokens} == set(visible)
        later = _publish(cli, view, 100, "a100")
        assert all("from " + name not in later for name in visible)
        assert any("from " + name in later for name in names if name not in visible)
