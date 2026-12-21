"""Turn-boundary delivery, wire replay, and actual Git/PF container sessions."""

import json
import sqlite3
import threading
import time
from dataclasses import replace

import pytest

from pf_runner.contracts import Arm, MemberLogicalState, RunMode, RunStatus
from pf_runner.free_board import FreeCollabBoardService
from pf_runner.host_loop import LocalToolWorkspace, run_session
from pf_runner.host_provider import ProviderError
from pf_runner.ledger import resolve_attempt_model_inputs
from pf_runner.orchestrator import MultiWorkerOrchestrator, RunConfig, _TeamDelivery
from pf_runner.trunk_gate import diff_workspace_manifests
from tests.test_tb4_r3_2_7_stage2_acceptance import (
    _dummy_provider,
    _make_dummy_spec,
    _seed_source_tree,
    _tool_call_msg,
    _ValidatingHarborAdapter,
)

pytestmark = pytest.mark.real_stack


@pytest.fixture
def board(tmp_path):
    with FreeCollabBoardService(tmp_path, worker_ids=("w1", "w2", "w3"), run_id="r") as b:
        yield b


def answer(obs):
    obs.update(http_status=200, done=True, finish="stop", usage={"prompt_tokens": 100, "completion_tokens": 10})
    return {"role": "assistant", "content": "done"}


def session(tmp_path, board, send, task="task", protocol="chat_completions", **kwargs):
    return run_session(
        tmp_path,
        replace(
            _dummy_provider(),
            protocol=protocol,
            replay_family="openai-responses" if protocol == "responses" else "deepseek-chat",
        ),
        LocalToolWorkspace(tmp_path, trace_enabled=False),
        task,
        transport=send,
        wait=lambda _: None,
        turn_delivery=_TeamDelivery(board, "r", "w1", 1),
        **kwargs,
    )


@pytest.mark.parametrize("protocol", ["chat_completions", "responses"])
def test_wire_retry_multi_tool_and_context(tmp_path, board, protocol):
    first = board.post_note("hello", worker_id="w2").event_seq
    raw = []

    def send(p, s, body, obs):
        raw.append(body)
        msg = answer(obs)
        if len(raw) == 1:
            assert not board.has_acked_event("w1", first)
            board.post_note("after freeze", worker_id="w2")
            raise ProviderError("transient", "offline")
        if len(raw) == 2:
            assert raw[0] == body and "after freeze" not in body
            msg = _tool_call_msg("a", "echo one")
            msg["tool_calls"].extend(_tool_call_msg("b", "echo two")["tool_calls"])
        return msg

    state = session(tmp_path, board, send, protocol=protocol)
    assert len(raw) == 3 and state["turns"] == 2
    db = tmp_path / "session.sqlite3"
    for n, body in enumerate(raw, 1):
        assert resolve_attempt_model_inputs(db, n)["request_body"] == json.loads(body)
    data = json.loads(raw[-1])
    items = data.get("messages") or data["input"]
    assert "hello" in items[2]["content"]
    assert "team_updates" not in str(items[-2])
    assert "after freeze" in json.loads(items[-1].get("content") or items[-1]["output"])["team_updates"]
    with sqlite3.connect(db) as conn:
        assert all("team_updates" not in r[0] for r in conn.execute("select result from receipts"))
        assert conn.execute("select count(*) from events where kind='delivery_received'").fetchone()[0] == 2
    assert board.peek_team_updates("w1", 1) is None


@pytest.mark.parametrize("crash", ["selection", "before_send", "network", "before_ack", "after_ack", "next_step"])
def test_checkpoint_boundaries(tmp_path, board, crash, monkeypatch):
    seq = board.post_note("first", worker_id="w2").event_seq
    sent = []

    class Crash(Exception):
        pass

    def send(p, s, body, obs):
        sent.append(body)
        return answer(obs)

    def fail(*args, **kwargs):
        raise Crash()

    with monkeypatch.context() as patch:
        if crash == "selection":
            patch.setattr("pf_runner.host_loop.start_attempt", fail)
        elif crash == "before_send":
            patch.setattr("pf_runner.host_loop._call_transport", fail)
        elif crash == "network":

            def send_failure(*args, **kwargs):
                sent.append(args[2])
                fail()

            patch.setattr("pf_runner.host_loop._call_transport", send_failure)
        else:
            ack = board.acknowledge_events

            def interrupted(*args, **kwargs):
                if crash == "after_ack":
                    ack(*args, **kwargs)
                if crash == "next_step":
                    board.open_next_step(2, advance_cursors=True)
                fail()

            patch.setattr(board, "acknowledge_events", interrupted)
        with pytest.raises(Crash):
            session(tmp_path, board, send)
    board.post_note("later", worker_id="w2")
    before = board.get_member("w1")
    for _ in range(2):
        state = session(tmp_path, board, send, task=None)
        assert state["turns"] == 1 and "last_delivery_event_id" not in state
    assert len(sent) == (2 if crash == "network" else 1)
    assert ("later" in sent[-1]) == (crash == "selection")
    if crash == "next_step":
        assert board.get_member("w1") == before
    else:
        assert board.has_acked_event("w1", seq)
    with sqlite3.connect(tmp_path / "session.sqlite3") as db:
        assert db.execute("select count(*) from attempts where status='ok'").fetchone()[0] == 1


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_live_turns(tmp_path, arm):
    spec = _make_dummy_spec(tmp_path, "delivery")
    seed = _seed_source_tree(tmp_path / "seed", {"module_a.txt": "old\n"})
    adapter = _ValidatingHarborAdapter(spec, seed, {"module_a.txt": "A_V1\n"})
    run = tmp_path / "run"
    sent = {w: [] for w in ("w1", "w2", "w3")}
    running = threading.Event()

    def wait_for(w, state):
        end = time.monotonic() + 12
        while time.monotonic() < end:
            if orch._board.get_member(w).state == state:
                return
            time.sleep(0.02)
        raise AssertionError((w, state))

    def factory(w):
        def send(p, s, body, obs):
            sent[w].append(json.loads(body))
            n = len(sent[w])
            answer(obs)
            if w == "w1":
                if n == 1:
                    wait_for("w3", MemberLogicalState.WAITING)
                    running.set()
                    return _tool_call_msg("long", "sleep 2; echo finished")
                if n == 2:
                    return _tool_call_msg("ready1", "board ready >/dev/null; false" if arm == Arm.PF else "board ready | tail -1")
                if n == 3:
                    assert "Read-only review:" in body
                    return _tool_call_msg("finish", "board finalize --epoch 1 -m reviewed")
            if w == "w2":
                if n == 1:
                    assert running.wait(15)
                    time.sleep(0.25)
                    publish = (
                        "git add module_a.txt && git commit -m edit && git push origin HEAD:main"
                        if arm == Arm.GIT
                        else "pf publish module_a.txt -m edit"
                    )
                    return _tool_call_msg(
                        "publish", "set -e; board note same; board note same; echo A_V1 > module_a.txt; " + publish
                    )
                if n == 2:
                    return _tool_call_msg("ready2", "board ready")
            if w == "w3":
                if n == 1:
                    return _tool_call_msg("wait", "board wait -m waiting")
                if n == 2:
                    return _tool_call_msg("ready3", "board ready")
            raise AssertionError((w, n))

        return send

    orch = MultiWorkerOrchestrator(
        RunConfig(
            task_dir=spec.task_dir,
            run_dir=run,
            arm=arm,
            run_id=f"TB4-R3-4.6-delivery-n3-{arm.value}-001",
            mode=RunMode.FREE_COLLAB,
            provider=_dummy_provider(),
            transport_factory=factory,
            wall_timeout_sec=45,
            watchdog_interval_sec=0.05,
            wait=lambda _: None,
        ),
        adapter=adapter,
    )
    result = orch.run()
    assert result.run_state.status == RunStatus.COMPLETED and result.verification.reward == 1
    assert [len(v) for v in sent.values()] == [3, 2, 2]
    assert json.loads((run / "run_config.json").read_text())["team_delivery_version"] == "team-updates.v1"
    for worker, requests in sent.items():
        for i, body in enumerate(requests, 1):
            resolved = resolve_attempt_model_inputs(run / "workers" / worker / "session.sqlite3", i)
            assert resolved["request_body"] == body
    tool = json.loads(sent["w1"][1]["messages"][-1]["content"])
    assert "finished" in tool["output"]
    lines = tool["team_updates"].splitlines()
    assert len(lines) == 4 and all('w2 note "same"' in line for line in lines[1:3])
    assert "w2 published trunk" in lines[3]
    assert diff_workspace_manifests(run / "runtime/review/epoch-1", run / "verifier/trunk-export") == []


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("board status | head -1", True),
        ("board status >/dev/null", True),
        ("board status --json", False),
        ("board status; board wait", False),
        ("board status; exit 1", True),
        ("board status; yes x | head -1000", True),
    ],
)
def test_cli_visibility(tmp_path, board, command, expected):
    import shlex
    from pathlib import Path

    from pf_core.contracts import BOARD_RPC_DIR, CONTAINER_BIN_DIR
    from pf_runner.board import PerWorkerBoardRpcPool
    from pf_runner.orchestrator import _LivenessGuardedWorkspace

    ws = _LivenessGuardedWorkspace(
        LocalToolWorkspace(tmp_path, trace_enabled=False), lambda: True, board=board, worker_id="w1"
    )
    delivery = _TeamDelivery(board, "r", "w1", 1, ws)
    sent = []

    def recorded(meta, result):
        bundle = ws.pop_pending_free_board_acks()
        if bundle and not result.get("tier1_truncated"):
            board.acknowledge_events("w1", bundle["delivered_event_seqs"], message_id=meta["call_id"])
        if "board wait" in command:
            assert board.get_member("w1").state == MemberLogicalState.WAITING
            board.post_note("wake", worker_id="w2")
            assert board.wait_for_member_wakeup("w1", timeout=1).woken

    with PerWorkerBoardRpcPool(board, tmp_path / "rpc", ("w1",), socket_mode=0o666) as pool:
        cmd = shlex.join(
            [
                "docker",
                "run",
                "--rm",
                "--network=none",
                "-v",
                f"{Path.cwd()}/native/build:{CONTAINER_BIN_DIR}:ro",
                "-v",
                f"{pool.worker_dir('w1')}:{BOARD_RPC_DIR}",
                "-e",
                "PF_BOARD_PROTOCOL=free",
                "-e",
                "PF_WORKER_ID=w1",
                "swe-milestone-preflight/busybox:1.37.0",
                "sh",
                "-c",
                f"PATH={CONTAINER_BIN_DIR}:$PATH; " + command,
            ]
        )

        def send(p, s, body, obs):
            sent.append(json.loads(body))
            msg = answer(obs)
            if len(sent) == 1:
                board.post_note("check-body", worker_id="w2")
                return _tool_call_msg("cli", cmd)
            return msg

        run_session(
            tmp_path,
            _dummy_provider(),
            ws,
            "task",
            transport=send,
            turn_delivery=delivery,
            tier1_max_tool_chars=800 if "yes x" in command else 12000,
            on_tool_recorded=recorded,
        )
    data = resolve_attempt_model_inputs(tmp_path / "session.sqlite3", 2)
    assert data["request_body"] == sent[1]
    payload = json.loads(data["messages"][-1]["content"])
    assert ("check-body" in payload.get("team_updates", "")) == expected
    if not expected:
        assert payload["output"].count("check-body") == 1
    assert board.peek_team_updates("w1", 1) is None


def test_storm_and_oversize(tmp_path, board):
    board.max_note_chars = 12000
    board.post_note("x" * 10000, worker_id="w2")
    for _ in range(17):
        board.post_note("same", worker_id="w2")
    raw = []

    def send(p, s, body, obs):
        raw.append(json.loads(body)["messages"][-1]["content"])
        return answer(obs)

    for _ in range(4):
        session(tmp_path, board, send)
    assert raw[0].count("same") == 7 and raw[1].count("same") == 8 and raw[2].count("same") == 2
    assert raw[3] == "task"
    assert board.peek_team_updates("w1", 1).items[0].truncated
    with sqlite3.connect(tmp_path / "session.sqlite3") as db:
        assert db.execute("select count(*) from events where kind='delivery_oversize'").fetchone()[0] == 1


@pytest.mark.parametrize("cause", ["context_length", "incompatible_history", "provider_conversion", "threshold"])
def test_rebuild_does_not_consume(tmp_path, board, cause):
    for _ in range(3):
        session(tmp_path, board, lambda p, s, b, obs: answer(obs))
    seq = board.post_note("after-rebuild", worker_id="w2").event_seq
    bodies = []

    def send(p, s, body, obs):
        bodies.append(body)
        answer(obs)
        if len(bodies) == 1 and cause in ("context_length", "incompatible_history"):
            raise ProviderError(cause, "context failure")
        if "tools" not in json.loads(body):
            assert "after-rebuild" not in body
            assert not board.has_acked_event("w1", seq)
            return {
                "role": "assistant",
                "content": "## 当前目标与进展\n- one\n\n## 已完成改动与产物\n- two\n\n## 已验证通过与失败项\n- three\n\n## 已排除的死胡同与约束\n- four\n\n## 未决问题与下一步\n- five",
            }
        return answer(obs)

    state = session(
        tmp_path,
        board,
        send,
        protocol="responses" if cause == "provider_conversion" else "chat_completions",
        compact_tail_tokens=0,
        compact_threshold_tokens=1 if cause == "threshold" else 100000,
    )
    assert state["compaction_tier2_count"] >= 1
    assert bodies[-1].count("after-rebuild") == 1
    assert board.has_acked_event("w1", seq)


def test_hold_replays_even_empty_selection(tmp_path, board):
    from pf_runner.host_provider import GoUsageLimitError

    bodies = []

    def send(p, s, body, obs):
        bodies.append(body)
        if len(bodies) == 1:
            board.post_note("during-hold", worker_id="w2")
            raise GoUsageLimitError("paused")
        return answer(obs)

    state = session(tmp_path, board, send)
    assert state["pause"] and state["turns"] == 0
    session(tmp_path, board, send, task=None)
    assert len(bodies) == 2 and bodies[0] == bodies[1]
    session(tmp_path, board, send)
    assert bodies[2].count("during-hold") == 1


@pytest.mark.parametrize("protocol", ["chat_completions", "responses"])
def test_resume_refreshes_system_without_reselecting_updates(tmp_path, board, protocol):
    from pf_runner.host_provider import GoUsageLimitError

    bodies = []
    board.post_note("selected update", worker_id="w2")

    def send(p, s, body, obs):
        bodies.append(json.loads(body))
        if len(bodies) == 1:
            board.post_note("during hold", worker_id="w2")
            raise GoUsageLimitError("paused")
        return answer(obs)

    assert session(tmp_path, board, send, protocol=protocol, system="old guide")["pause"]
    state = session(tmp_path, board, send, task=None, protocol=protocol, system="new guide", refresh_system=True)
    assert state["messages"][0]["content"] == "new guide"
    assert "selected update" in str(bodies[1]) and "during hold" not in str(bodies[1])
    assert "old guide" in str(bodies[0]) and "new guide" in str(bodies[1])
    assert json.loads(json.dumps(bodies[0]).replace("old guide", "new guide")) == bodies[1]
    for attempt, body in enumerate(bodies, 1):
        assert resolve_attempt_model_inputs(tmp_path / "session.sqlite3", attempt)["request_body"] == body


@pytest.mark.parametrize("n", [1, 3])
def test_pf_resume_inherits_flags_and_records_explicit_override(tmp_path, monkeypatch, n):
    from pf_runner.single_agent import SingleAgentConfig, _SingleAgentRunner

    spec = _make_dummy_spec(tmp_path, "resume")
    adapter = _ValidatingHarborAdapter(spec, tmp_path, {})
    config = dict(
        task_dir=spec.task_dir,
        run_dir=tmp_path,
        arm=Arm.PF,
        run_id=f"TB4-R3-4.6-resume-n{n}-PF-001",
        provider=_dummy_provider(),
        resume=True,
    )
    path = tmp_path / "run_config.json"
    flags = dict(capture=True, read=True, manual=False, execute=False)
    for key in flags:
        monkeypatch.delenv("PF_CHECKPOINT_" + key.upper(), raising=False)
    path.write_text(json.dumps({"workspace_checkpoints": flags}))

    def resume():
        if n == 1:
            runner = _SingleAgentRunner(SingleAgentConfig(**config), adapter=adapter)
        else:
            runner = MultiWorkerOrchestrator(RunConfig(**config, mode=RunMode.FREE_COLLAB), adapter=adapter)
        runner._audit_launch_and_resume()
        runner._persist_run_config()
        return json.loads(path.read_text())["workspace_checkpoints"], [w.code for w in runner._warnings]

    inherited, warnings = resume()
    assert inherited == flags and "workspace_checkpoints_drift" not in warnings
    monkeypatch.setenv("PF_CHECKPOINT_READ", "0")
    monkeypatch.setenv("PF_CHECKPOINT_MANUAL", "1")
    overridden, warnings = resume()
    assert overridden == dict(flags, read=False, manual=True)
    assert "workspace_checkpoints_drift" in warnings
    monkeypatch.delenv("PF_CHECKPOINT_MANUAL")
    assert resume()[0] == overridden


def test_legacy_config_is_not_upgraded(tmp_path):
    spec = _make_dummy_spec(tmp_path, "legacy")
    adapter = _ValidatingHarborAdapter(spec, tmp_path, {})
    config = RunConfig(
        task_dir=spec.task_dir,
        run_dir=tmp_path,
        arm=Arm.GIT,
        run_id="TB4-R3-4.6-legacy-n3-Git-001",
        mode=RunMode.FREE_COLLAB,
        provider=_dummy_provider(),
        resume=True,
    )
    path = tmp_path / "run_config.json"
    path.write_text(json.dumps({"board_protocol": "free-collab", "mode": "free-collab"}))
    orch = MultiWorkerOrchestrator(config, adapter=adapter)
    orch._audit_launch_and_resume()
    assert not orch._team_delivery
    assert "team_delivery_legacy" in [w.code for w in orch._warnings]
    orch._persist_run_config()
    assert "team_delivery_version" not in json.loads(path.read_text())


def test_no_updates_identical_wire_and_no_extra_requests(tmp_path, board):
    bodies = []

    def send(p, s, body, obs):
        bodies.append(body)
        return answer(obs)

    run_session(
        tmp_path / "off", _dummy_provider(), LocalToolWorkspace(tmp_path, trace_enabled=False), "task", transport=send
    )
    session(tmp_path, board, send)
    assert len(bodies) == 2 and bodies[0] == bodies[1]


def test_pending_cli_recheck_after_compaction(tmp_path, board):
    from pf_runner.free_board import dispatch_free_collab_cli
    from pf_runner.orchestrator import _LivenessGuardedWorkspace

    class Status:
        def call(self, name, args):
            frame = dispatch_free_collab_cli(board, ["status", "--json"], worker_id="w1")
            return {"output": frame.stdout, "exit_code": 0}

    ws = _LivenessGuardedWorkspace(Status(), lambda: True, board=board, worker_id="w1")
    delivery = _TeamDelivery(board, "r", "w1", 1, ws)
    raw = []

    def recorded(meta, result):
        bundle = ws.pop_pending_free_board_acks()
        board.acknowledge_events("w1", bundle["delivered_event_seqs"], message_id=meta["call_id"])

    def send(p, s, body, obs):
        raw.append(body)
        msg = answer(obs)
        if len(raw) == 1:
            board.post_note("durable", worker_id="w2")
            return _tool_call_msg("status", "board status --json")
        if len(raw) == 2:
            assert "durable" in body and "team_updates" not in body
            raise ProviderError("incompatible_history", "convert")
        if "tools" not in json.loads(body):
            return {
                "role": "assistant",
                "content": "## 当前目标与进展\n- one\n\n## 已完成改动与产物\n- two\n\n## 已验证通过与失败项\n- three\n\n## 已排除的死胡同与约束\n- four\n\n## 未决问题与下一步\n- five",
            }
        return msg

    run_session(
        tmp_path,
        _dummy_provider(),
        ws,
        "task",
        transport=send,
        turn_delivery=delivery,
        compact_tail_tokens=0,
        on_tool_recorded=recorded,
    )
    assert len(raw) == 4 and raw[-1].count("durable") == 1 and "Team updates" in raw[-1]
    assert board._conn.execute("select message_id from event_deliveries where worker_id='w1'").fetchone()[0] == "status"


def test_recovery_pointer_is_not_a_second_ack_flag(tmp_path, board, monkeypatch):
    from pf_runner.host_archive import archive, last_turn_delivery

    seq = board.post_note("once", worker_id="w2").event_seq
    session(tmp_path, board, lambda p, s, body, obs: answer(obs))
    with archive(tmp_path) as db:
        state = json.loads(db.execute("SELECT state FROM checkpoint").fetchone()[0])
        receipt = last_turn_delivery(db, state)
        assert receipt["sources"] == {str(seq): "team_updates"}
        assert db.execute("PRAGMA synchronous").fetchone()[0] == 2
    assert board.has_acked_event("w1", seq)

    def unexpected(*args, **kwargs):
        pytest.fail("an already confirmed key must not trigger a write or a request")

    monkeypatch.setattr(board, "acknowledge_events", unexpected)
    for _ in range(2):
        assert session(tmp_path, board, unexpected, task=None)["turns"] == 1


def test_budget_shrinks_before_compaction(tmp_path, board):
    for _ in range(3):
        session(tmp_path, board, lambda p, s, body, obs: answer(obs))
    for _ in range(6):
        board.post_note("payload" + "X" * 760, worker_id="w2")
    raw = []

    def send(p, s, body, obs):
        raw.append(body)
        return answer(obs)

    state = session(tmp_path, board, send, compact_threshold_tokens=850)
    assert state["compaction_tier2_count"] == 0 and len(raw) == 1
    included = raw[0].count("payloadXXX")
    assert 0 < included < 6 and "More team updates pending." in raw[0]
    assert len(board.peek_team_updates("w1", 1).items) == 6 - included


def test_nudge_before_wait_receipt(tmp_path, monkeypatch):
    """Force a wake between registering the wait and committing its tool result."""
    from pf_runner import host_loop
    from tests import test_tb4_r3_2_2_free_collab_orchestrator as harness

    task = harness._make_fake_task_dir(tmp_path)
    monkeypatch.setattr(
        "pf_runner.orchestrator.GitRuntime",
        harness._make_runtime_factory([], board_bin=harness.BOARD_BIN, initial_trunk="sha:0"),
    )
    requests = []
    record = host_loop._record_tool
    parked = threading.Barrier(3, action=lambda: orch._board.check_and_break_all_waiting(), timeout=5)

    def record_after_nudge(db, state, *args, **kwargs):
        if state["active_tool"]["id"].endswith("-1"):
            parked.wait()
        return record(db, state, *args, **kwargs)

    monkeypatch.setattr(host_loop, "_record_tool", record_after_nudge)

    def factory(worker):
        count = 0

        def send(p, s, body, obs):
            nonlocal count
            count += 1
            requests.append(json.loads(body)["messages"][-1])
            answer(obs)
            return _tool_call_msg(f"{worker}-{count}", 'board wait -m "waiting"')

        return send

    orch = MultiWorkerOrchestrator(
        RunConfig(
            task_dir=task,
            run_dir=tmp_path / "run",
            arm=Arm.GIT,
            run_id="TB4-R3-4.6-nudge-n3-Git-001",
            mode=RunMode.FREE_COLLAB,
            provider=_dummy_provider(),
            transport_factory=factory,
            wall_timeout_sec=15,
            max_all_waiting_nudges=1,
            skip_verifier=True,
            watchdog_interval_sec=0.05,
            wait=lambda _: None,
        ),
        adapter=harness._FakeAdapter(harness._make_fake_spec(task)),
    )
    result = orch.run()
    assert result.run_state.status == RunStatus.HOLD
    assert result.summary.collaboration.all_waiting_breaks == 1
    assert len(requests) == 4
    assert "mutual-wait check 1/1" in requests[-1]["content"]


def test_reconcile_before_resume_wakeup(tmp_path, board, monkeypatch):
    seq = board.post_note("already received", worker_id="w2").event_seq

    def crash(*args, **kwargs):
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(board, "acknowledge_events", crash)
        with pytest.raises(InterruptedError):
            session(tmp_path, board, lambda p, s, body, obs: answer(obs))
    later = board.post_note("not yet received", worker_id="w2").event_seq
    assert board.wait_for_member_wakeup("w1", timeout=0).delivered_event_seqs == (seq, later)
    for _ in range(2):
        _TeamDelivery(board, "r", "w1", 1).reconcile_before_wakeup(tmp_path / "session.sqlite3")
        assert board.wait_for_member_wakeup("w1", timeout=0).delivered_event_seqs == (later,)


@pytest.mark.parametrize("protocol", ["chat_completions", "responses"])
def test_step_clock_refreshes_without_reselecting_board_or_polluting_history(tmp_path, board, protocol):
    raw = []
    clock = iter([50.25, 46.5, 44.0])
    board.post_note("first update", worker_id="w2")

    def send(p, s, body, obs):
        raw.append(json.loads(body))
        if len(raw) == 1:
            board.post_note("later update", worker_id="w2")
            raise ProviderError("transient", "offline")
        msg = answer(obs)
        if len(raw) == 2:
            return _tool_call_msg("a", "echo one")
        return msg

    state = session(tmp_path, board, send, protocol=protocol, step_index=1, step_remaining_sec=clock.__next__)
    assert len(raw) == 3
    assert "budget remaining at dispatch" not in json.dumps(state["messages"])
    for i, (payload, secs) in enumerate(zip(raw, [50.25, 46.5, 44.0], strict=True), 1):
        assert resolve_attempt_model_inputs(tmp_path / "session.sqlite3", i)["request_body"] == payload
        items = payload.get("messages") or payload["input"]
        assert json.dumps(items).count("budget remaining at dispatch") == 1
        assert items.pop()["content"].startswith(f"Step 1 budget remaining at dispatch: {secs:.3f} s.")
    assert raw[0] == raw[1]
    assert "first update" in str(raw[0]) and "later update" not in str(raw[1])
    assert "later update" in str(raw[2])
