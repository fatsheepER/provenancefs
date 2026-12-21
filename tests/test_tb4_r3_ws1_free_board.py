"""Comprehensive WS-1 unit & integration test suite (NOTE-550).

Covers all 6 mandatory verification scenarios for Free Collaboration Board unified event ack
and `board wait` convergence:
1. `w1` publishes trunk + posts >200 char note + `wake` -> `w2` single `board status`
   (text & `--json`) -> `board wait` parks in one shot with 0 bounce and 0 truncation;
   plus all 8 non-`note` relevant event types and `worker_id=None` host snapshot.
2. Reverse pagination / >limit unread notes & events (including interleaved self-notes)
   strictly advances `last_acked_seq` without stalling, and splits `has_more_unread` vs
   `notes_showing` (eliminating misleading `unread: 0 (has_more: true)`).
3. Single bash invocation `board status; board wait` parks cleanly AND simulated crash
   before `_on_tool_recorded` leaves DB unacked so resume automatically wakes the worker.
4. `worker_notices` stays unacked (`delivered_at IS NULL`) until `_on_tool_recorded` on
   normal non-`wait` CLI commands, AND `FreeBoardError` path has zero double-delivery or
   premature consumption.
5. `board note -m "..."` / `--message` alias works (conflict & attachment guards intact),
   `board status --json` never truncates, `--full` is idempotent, `--since` applies
   uniformly to both `notes` & `events`, and dual-arm prompt symmetry is preserved.
6. `native/build/board --help` matches updated copy (offline & live RPC), wait parking
   receipt matches exact text, and `make -C native verify-static` passes with zero dynamic deps.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import pf_runner.free_board as free_board_mod
from pf_runner.board import PerWorkerBoardRpcPool
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    DEFAULT_BOARD_NOTE_MAX_CHARS,
    Arm,
    MemberLogicalState,
)
from pf_runner.free_board import (
    DEFAULT_NOTE_PREVIEW_CHARS,
    FreeCollabBoardService,
    dispatch_free_collab_cli,
    format_free_help_text,
)
from pf_runner.host_loop import run_session
from pf_runner.host_provider import Provider
from pf_runner.level1_prompts import (
    assemble_group_initial_messages,
    build_shared_collaboration_boundary,
)
from pf_runner.orchestrator import _LivenessGuardedWorkspace

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "native"
BOARD_BIN = NATIVE_DIR / "build" / "board"


@pytest.fixture(scope="module")
def built_board_binary() -> Path:
    proc = subprocess.run(
        ["make", "-C", str(NATIVE_DIR), "verify-static"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"make verify-static failed:\n{proc.stdout}\n{proc.stderr}"
    assert BOARD_BIN.is_file()
    return BOARD_BIN


def _mock_provider() -> Provider:
    return Provider(
        provider="mock",
        model="mock-ws1-model",
        endpoint="http://127.0.0.1:9/v1/chat/completions",
        api_key_env="MOCK_KEY",
        protocol="chat_completions",
        allow_insecure_local=True,
    )


def _tool_call_msg(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        ],
    }


def _text_msg(text: str) -> dict[str, Any]:
    return {"role": "assistant", "content": text}


class _RealShellBoardWorkspace:
    """Runs real shell commands (`bash -c ...`) with `board` pointing at the compiled C11 binary."""

    def __init__(self, worker_id: str, board_bin: Path, board_sock: Path, work_dir: Path) -> None:
        self.worker_id = worker_id
        self.board_bin = board_bin
        self.board_sock = board_sock
        self.work_dir = work_dir
        self.bin_dir = work_dir / f"bin-{worker_id}"
        self.bin_dir.mkdir(parents=True, exist_ok=True)
        link = self.bin_dir / "board"
        if not link.exists():
            os.symlink(board_bin, link)
        self.identity = {"kind": "ws1-real-shell", "worker": worker_id}

    def compaction_status(self) -> str:
        return "clean"

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name != "bash":
            return {"ok": True}
        cmd = str(arguments.get("command") or "")
        env = dict(os.environ)
        env["PATH"] = f"{self.bin_dir}:{env.get('PATH', '')}"
        env["PF_BOARD_SOCK"] = str(self.board_sock)
        env["PF_WORKER_ID"] = self.worker_id
        env["PF_BOARD_PROTOCOL"] = "free"
        proc = subprocess.run(
            ["/bin/bash", "-c", cmd],
            cwd=str(self.work_dir),
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=10.0,
        )
        combined = proc.stdout + proc.stderr
        return {
            "exit_code": proc.returncode,
            "output": combined,
            "bytes": len(combined.encode("utf-8", "replace")),
            "truncated": False,
            "duration_ms": 1,
        }


def _make_on_tool_recorded(
    board: FreeCollabBoardService,
    guarded: _LivenessGuardedWorkspace,
    worker_id: str,
) -> Any:
    def _cb(call_meta: dict[str, Any], result: dict[str, Any]) -> None:
        bundle = guarded.pop_pending_free_board_acks()
        if not bundle:
            return
        cid = str(call_meta.get("call_id") or "")
        lid = str(call_meta.get("logical_id") or "")
        stdout_truncated = bool(call_meta.get("tier1_truncated")) or bool(
            isinstance(result, dict) and result.get("truncated")
        )
        ev_seqs = tuple(bundle.get("delivered_event_seqs") or ())
        trunc_seqs = tuple(bundle.get("truncated_seqs") or ())
        stdout_nids = tuple(bundle.get("stdout_notice_ids") or ())
        attached_nids = tuple(bundle.get("attached_notice_ids") or ())
        if stdout_truncated:
            all_trunc = tuple(sorted({*ev_seqs, *trunc_seqs}))
            if all_trunc:
                board.acknowledge_events(
                    worker_id,
                    (),
                    message_id=cid,
                    request_id=lid,
                    truncated_seqs=all_trunc,
                )
        else:
            if ev_seqs or trunc_seqs:
                board.acknowledge_events(
                    worker_id,
                    ev_seqs,
                    message_id=cid,
                    request_id=lid,
                    truncated_seqs=trunc_seqs,
                )
            if stdout_nids:
                board.acknowledge_notices(worker_id, stdout_nids)
        if attached_nids:
            board.acknowledge_notices(worker_id, attached_nids)

    return _cb


def _notice_delivered_states(db_path: Path, worker_id: str) -> list[tuple[int, str | None]]:
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute(
            "SELECT id, delivered_at FROM worker_notices WHERE worker_id = ? ORDER BY id ASC",
            (worker_id,),
        ).fetchall()
        return [(int(r[0]), r[1]) for r in rows]
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 1. Unified event view, 0 truncation, 1-shot status -> wait park, all 8 events
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("status_cmd", ["board status", "board status --json"])
def test_ws1_single_status_acks_trunk_long_note_and_wake_then_wait_parks_in_one_shot(
    tmp_path: Path,
    built_board_binary: Path,
    status_cmd: str,
) -> None:
    """w1 publishes trunk + posts >200 char note + wake -> w2 single `board status` (text & --json)
    -> `board wait` parks in one shot with 0 bounce and 0 truncation.
    """
    db_path = tmp_path / BOARD_DB_FILENAME
    rpc_dir = tmp_path / "board-rpc"
    long_note = "HEAD_MARKER_" + ("A" * 450) + "_TAIL_MARKER"
    assert 200 < len(long_note) <= DEFAULT_BOARD_NOTE_MAX_CHARS
    assert DEFAULT_NOTE_PREVIEW_CHARS == DEFAULT_BOARD_NOTE_MAX_CHARS == 1200

    with (
        FreeCollabBoardService(db_path, worker_ids=("w1", "w2", "w3"), initial_trunk_version="pub:0") as board,
        PerWorkerBoardRpcPool(board, rpc_dir, ("w1", "w2", "w3")) as pool,
    ):
        pub = board.record_trunk_publish("w1", "pub:1", summary="parser v1")
        note = board.post_note(long_note, worker_id="w1")
        wk = board.wake_members("w1", "w2", reason="please review pub:1")

        ws_inner = _RealShellBoardWorkspace("w2", built_board_binary, pool.socket_path_for("w2"), tmp_path)
        guarded = _LivenessGuardedWorkspace(ws_inner, lambda: True, board=board, worker_id="w2")
        on_tool_rec = _make_on_tool_recorded(board, guarded, "w2")

        step = 0
        receipts: list[dict[str, Any]] = []

        def _transport(_p: Provider, _s: str, body: str, obs: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            nonlocal step
            obs["done"] = True
            step += 1
            msgs = json.loads(body)["messages"]
            if msgs[-1].get("role") == "tool":
                receipts.append(json.loads(msgs[-1]["content"]))
            if step == 1:
                return _tool_call_msg("c-status", "bash", {"command": status_cmd})
            if step == 2:
                # All 3 events (trunk_published, >200-char note, wake) and wake notice must now be acked!
                m2 = board.get_member("w2")
                assert m2 is not None and m2.last_acked_seq == wk["event_seq"]
                assert all(dt is not None for _, dt in _notice_delivered_states(db_path, "w2"))
                return _tool_call_msg("c-wait", "bash", {"command": 'board wait -m "waiting for next update"'})
            return _text_msg("done")

        st = run_session(
            tmp_path / "sess-w2",
            _mock_provider(),
            guarded,
            task="test single status to wait",
            transport=_transport,
            wait=lambda _s: None,
            finish_after_tool=lambda _r: (
                (m := board.get_member("w2")) is not None and m.state == MemberLogicalState.WAITING
            ),
            on_tool_recorded=on_tool_rec,
        )
        assert st["phase"] == "complete"
        assert step == 2
        m2_end = board.get_member("w2")
        assert m2_end is not None and m2_end.state == MemberLogicalState.WAITING

        # Check status output had full >200-char note and key events (0 truncation).
        status_out = receipts[0]["output"]
        assert "TAIL_MARKER" in status_out
        assert "truncated," not in status_out
        if status_cmd.endswith("--json"):
            payload = json.loads(status_out)
            assert payload["truncated_seqs"] == []
            assert payload["notes"][0]["body"] == long_note
            assert payload["notes"][0]["truncated"] is False
            ev_actions = {ev["action"] for ev in payload["events"]}
            assert {"trunk_published", "wake"}.issubset(ev_actions)
            assert sorted(payload["delivered_event_seqs"]) == sorted([pub["event_seq"], note.event_seq, wk["event_seq"]])
            assert payload["members"][0]["worker_id"] == "w1"
            assert payload["members"][0]["trunk"] == "pub:1"
            assert "note" in payload["members"][0]
            assert payload["notes"][0]["worker_id"] == "w1"
            assert payload["events"][0]["worker_id"] == "w1"
            assert "summary" in payload["events"][0]
            assert payload["has_more_unread"] is False
        else:
            assert "members[3]{worker_id,state,trunk,note}:" in status_out
            assert "notes[1]{seq,worker_id,body}:" in status_out
            assert "events[2]{seq,action,worker_id,summary}:" in status_out
            assert "trunk_published" in status_out
            assert "wake" in status_out
            assert "[BOARD NOTICE] Woken by w1: please review pub:1" in status_out

        # Wait parked in ONE shot (0 bounce) with updated receipt text!
        wait_receipt = json.loads(st["answer"])
        assert "immediate_wakeup" not in wait_receipt["output"]
        assert "wait: w2 parked (waiting, since_seq " in wait_receipt["output"]
        assert "); session will pause until next event" in wait_receipt["output"]


def test_ws1_status_snapshot_covers_all_8_non_note_events_and_host_view(tmp_path: Path) -> None:
    """Verify all 8 non-`note` relevant event types appear in `status_snapshot()['events']`
    for member views and `worker_id=None` host snapshots.
    """
    db_path = tmp_path / BOARD_DB_FILENAME
    with FreeCollabBoardService(db_path, worker_ids=("w1", "w2", "w3"), initial_trunk_version="pub:0") as board:
        # 1. trunk_published
        board.record_trunk_publish("w1", "pub:1", summary="s1")
        # 2. wake
        board.wake_members("w1", "w2", reason="check s1")
        # 3. all_waiting_break (all members parked waiting -> w1 broken first, then w2)
        for wid in ("w1", "w2", "w3"):
            all_ids = [e.id for e in board.list_events()]
            board.acknowledge_events(wid, all_ids)
            board.consume_worker_notices(wid)
        board.declare_ready("w3")
        board.register_wait("w1", reason="w1 wait")
        board.register_wait("w2", reason="w2 wait")
        b1 = board.check_and_break_all_waiting()
        assert b1["woken_worker"] == "w1"
        board.acknowledge_events("w1", [b1["event_seq"]])
        board.register_wait("w1", reason="w1 wait again")
        b2 = board.check_and_break_all_waiting()
        assert b2["woken_worker"] == "w2"
        # 4. verifier_assigned (w1 ready, w2 ready -> w2 becomes verifier epoch 1)
        board.declare_ready("w1")
        ep1 = board.declare_ready("w2")
        assert ep1["role"] == "verifier"
        # 5. verifier_revoked (w1 publishes trunk while w2 is verifying)
        board.record_trunk_publish("w1", "pub:2", summary="hotfix")
        # 6. member_isolated (w3 isolated)
        board.isolate_member("w3", "oom")
        # Re-ready w1 and w2 -> epoch 2 -> 7. finalized
        board.declare_ready("w1")
        ep2 = board.declare_ready("w2")
        assert ep2["role"] == "verifier"
        board.finalize("w2", expected_epoch=ep2["acceptance_epoch"], summary="step1 done")
        # 8. step_opened
        board.open_next_step(2, step_name="phase-2", trunk_version="pub:2")
        # 2 (unacked in step 2). wake targeting w2 so all 8 event types are unacked for w2!
        board.wake_members("w1", "w2", reason="check step 2")

        # Unacked mode: member w2 snapshot returns all 8 unacked non-note relevant event types!
        snap_w2 = board.status_snapshot(worker_id="w2", notes_limit=50, events_limit=50)
        w2_actions = {ev["action"] for ev in snap_w2["events"]}
        expected_8 = {
            "trunk_published",
            "wake",
            "member_isolated",
            "step_opened",
            "finalized",
            "verifier_assigned",
            "verifier_revoked",
            "all_waiting_break",
        }
        assert expected_8 == w2_actions
        assert set(ev["seq"] for ev in snap_w2["events"]).issubset(set(snap_w2["delivered_event_seqs"]))

        # After acking all 8, history-window fallback still shows all 8 non-note relevant event types!
        board.acknowledge_events("w2", snap_w2["delivered_event_seqs"])
        snap_w2_hist = board.status_snapshot(worker_id="w2", notes_limit=50, events_limit=50)
        assert snap_w2_hist["unread_count"] == 0
        assert snap_w2_hist["has_more_unread"] is False
        assert expected_8 == {ev["action"] for ev in snap_w2_hist["events"]}

        # Host snapshot (`worker_id=None`) also includes team-level key events covering all 8 types!
        snap_host = board.status_snapshot(worker_id=None, notes_limit=50, events_limit=50, record_call=False)
        host_actions = {ev["action"] for ev in snap_host["events"]}
        assert expected_8 == host_actions


# ---------------------------------------------------------------------------
# 2. Forward unread pagination (no stall) & has_more_unread vs notes_showing
# ---------------------------------------------------------------------------


def test_ws1_forward_unread_pagination_never_stalls_and_splits_has_more_unread(tmp_path: Path) -> None:
    """Verify >limit unread notes, >limit unread events, and interleaved self-notes strictly
    advance `last_acked_seq` on every `board status`, and eliminate `unread: 0 (has_more: true)`.
    """
    db_path = tmp_path / BOARD_DB_FILENAME
    with FreeCollabBoardService(db_path, worker_ids=("w1", "w2")) as board:
        # Scenario A: w2 posts 12 own notes first, then w1 posts 13 notes + 12 trunk publishes.
        for i in range(1, 13):
            board.post_note(f"self-{i}", worker_id="w2")
        w1_note_seqs = [board.post_note(f"peer-note-{i}", worker_id="w1").event_seq for i in range(1, 14)]
        w1_pub_seqs = [
            board.record_trunk_publish("w1", f"pub:{i}", summary=f"p{i}")["event_seq"] for i in range(1, 13)
        ]

        # Call 1: returns oldest 10 unread notes (`w1_note_seqs[:10]`) AND oldest 10 unread events (`w1_pub_seqs[:10]`)
        # — never stalled by w2's 12 earlier own notes!
        st1 = board.status_snapshot(worker_id="w2")
        assert [n["seq"] for n in st1["notes"]] == w1_note_seqs[:10]
        assert [e["seq"] for e in st1["events"]] == w1_pub_seqs[:10]
        assert st1["has_more_unread"] is True
        assert st1["unread_count"] == 25
        acked1 = board.acknowledge_events("w2", st1["delivered_event_seqs"])
        assert acked1 == w1_note_seqs[9]

        # Call 2: strictly advances through remaining 3 unread notes and 2 unread events!
        st2 = board.status_snapshot(worker_id="w2")
        assert [n["seq"] for n in st2["notes"]] == w1_note_seqs[10:]
        assert [e["seq"] for e in st2["events"]] == w1_pub_seqs[10:]
        assert st2["has_more_unread"] is False
        assert st2["unread_count"] == 5
        acked2 = board.acknowledge_events("w2", st2["delivered_event_seqs"])
        assert acked2 == w1_pub_seqs[-1]

        # Call 3: 0 unread -> falls back to recent reverse-chronological history window (last 10).
        resp3 = dispatch_free_collab_cli(board, ["status"], worker_id="w2")
        assert resp3.exit_code == 0
        assert "notes_showing: 10 of 25 total" in resp3.stdout
        assert "events_showing: 10 of 12 total" in resp3.stdout
        assert "unread: 0" not in resp3.stdout
        assert "has_more: true" not in resp3.stdout
        assert "has_more_unread: true" not in resp3.stdout

        resp3_json = dispatch_free_collab_cli(board, ["status", "--json"], worker_id="w2")
        p3 = json.loads(resp3_json.stdout)
        assert p3["unread_count"] == 0
        assert p3["has_more_unread"] is False
        assert p3["has_more"] is False
        assert [n["seq"] for n in p3["notes"]] == w1_note_seqs[-10:]
        assert [e["seq"] for e in p3["events"]] == w1_pub_seqs[-10:]


# ---------------------------------------------------------------------------
# 3. Same-command `board status; board wait` parks cleanly & crash leaves DB unacked
# ---------------------------------------------------------------------------


def test_ws1_same_command_status_then_wait_parks_cleanly_and_crash_preserves_unacked_db(
    tmp_path: Path,
    built_board_binary: Path,
) -> None:
    """Single bash call `board status; board wait` parks cleanly without self-bounce,
    and a simulated crash before `_on_tool_recorded` leaves DB unacked so resume wakes the worker.
    """
    # Part A: Normal completion with real `run_session` + `_on_tool_recorded`
    db_a = tmp_path / "normal" / BOARD_DB_FILENAME
    rpc_a = tmp_path / "normal-rpc"
    with (
        FreeCollabBoardService(db_a, worker_ids=("w1", "w2"), initial_trunk_version="pub:0") as board,
        PerWorkerBoardRpcPool(board, rpc_a, ("w1", "w2")) as pool,
    ):
        board.record_trunk_publish("w1", "pub:1", summary="initial commit")
        n = board.post_note("Detailed status note " + ("x" * 300), worker_id="w1")
        wk = board.wake_members("w1", "w2", reason="sync and wait")

        ws_inner = _RealShellBoardWorkspace("w2", built_board_binary, pool.socket_path_for("w2"), tmp_path / "normal")
        guarded = _LivenessGuardedWorkspace(ws_inner, lambda: True, board=board, worker_id="w2")
        on_tool_rec = _make_on_tool_recorded(board, guarded, "w2")

        calls = 0

        def _transport(_p: Provider, _s: str, _body: str, obs: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            nonlocal calls
            obs["done"] = True
            calls += 1
            return _tool_call_msg("c-combo", "bash", {"command": 'board status; board wait -m "combo park"'})

        st = run_session(
            tmp_path / "normal" / "sess-w2",
            _mock_provider(),
            guarded,
            task="combo status and wait",
            transport=_transport,
            wait=lambda _s: None,
            finish_after_tool=lambda _r: (
                (m := board.get_member("w2")) is not None and m.state == MemberLogicalState.WAITING
            ),
            on_tool_recorded=on_tool_rec,
        )
        assert st["phase"] == "complete"
        assert calls == 1
        ans = json.loads(st["answer"])
        assert "immediate_wakeup" not in ans["output"]
        assert "wait: w2 parked (waiting, since_seq " in ans["output"]
        assert "[BOARD NOTICE] Woken by w1: sync and wait" in ans["output"]
        assert "board_notice" not in ans  # zero duplicate delivery
        # After `_on_tool_recorded`, DB is durably acked!
        m2 = board.get_member("w2")
        assert m2 is not None
        assert m2.state == MemberLogicalState.WAITING
        assert m2.last_acked_seq == max(n.event_seq, wk["event_seq"])
        assert all(dt is not None for _, dt in _notice_delivered_states(db_a, "w2"))

    # Part B: Simulated crash AFTER bash ran `board status; board wait` but BEFORE `_on_tool_recorded`!
    db_b = tmp_path / "crash" / BOARD_DB_FILENAME
    rpc_b = tmp_path / "crash-rpc"
    with (
        FreeCollabBoardService(db_b, worker_ids=("w1", "w2"), initial_trunk_version="pub:0") as board,
        PerWorkerBoardRpcPool(board, rpc_b, ("w1", "w2")) as pool,
    ):
        pub = board.record_trunk_publish("w1", "pub:2", summary="must not lose on crash")
        note = board.post_note("CRASH_MUST_NOT_LOSE_NOTE", worker_id="w1")
        board.wake_members("w1", "w2", reason="crash test notice")

        ws_inner = _RealShellBoardWorkspace("w2", built_board_binary, pool.socket_path_for("w2"), tmp_path / "crash")
        guarded = _LivenessGuardedWorkspace(ws_inner, lambda: True, board=board, worker_id="w2")
        out = guarded.call("bash", {"command": 'board status; board wait -m "will crash before persist"'})
        assert out["exit_code"] == 0
        assert "wait: w2 parked (waiting, since_seq " in out["output"]

        # Simulate crash BEFORE `_on_tool_recorded` runs: DB MUST remain completely unacked!
        m2_crashed = board.get_member("w2")
        assert m2_crashed is not None
        assert m2_crashed.state == MemberLogicalState.WAITING
        assert m2_crashed.last_acked_seq == 0
        assert all(dt is None for _, dt in _notice_delivered_states(db_b, "w2"))

    # Reopen board DB as on `--resume`: Defense 2 wakes w2 immediately with all unacked events & notices!
    with FreeCollabBoardService(db_b, worker_ids=("w1", "w2")) as resumed_board:
        wake = resumed_board.wait_for_member_wakeup("w2", timeout=1.0)
        assert wake.woken is True
        assert wake.reason == "board_event"
        assert pub["event_seq"] in wake.delivered_event_seqs
        assert note.event_seq in wake.delivered_event_seqs
        assert any("crash test notice" in n["message"] for n in wake.notices)


# ---------------------------------------------------------------------------
# 4. `worker_notices` deferred ack on normal path & zero premature consumption on FreeBoardError
# ---------------------------------------------------------------------------


def test_ws1_worker_notices_deferred_ack_and_free_board_error_zero_double_delivery(
    tmp_path: Path,
    built_board_binary: Path,
) -> None:
    """Verify:
    - Normal non-`wait` CLI command keeps `worker_notices.delivered_at IS NULL` until `_on_tool_recorded`.
    - `FreeBoardError` (exit 1 / exit 2) does NOT prematurely consume `worker_notices`, delivering
      it cleanly once via `out['board_notice']` and acking only inside `_on_tool_recorded`.
    """
    db_path = tmp_path / BOARD_DB_FILENAME
    rpc_dir = tmp_path / "board-rpc"
    with (
        FreeCollabBoardService(db_path, worker_ids=("w1", "w2"), initial_trunk_version="pub:0") as board,
        PerWorkerBoardRpcPool(board, rpc_dir, ("w1", "w2")) as pool,
    ):
        ws_inner = _RealShellBoardWorkspace("w2", built_board_binary, pool.socket_path_for("w2"), tmp_path)
        guarded = _LivenessGuardedWorkspace(ws_inner, lambda: True, board=board, worker_id="w2")

        # Case 1: Normal non-`wait` CLI command (`board note`) peeks & stages notice, leaving DB unacked until `_on_tool_recorded`.
        n1_id = board.enqueue_worker_notice("w2", "wake", "Deferred notice #1")
        out_ok = guarded.call("bash", {"command": 'board note "ack test"'})
        assert out_ok["exit_code"] == 0
        assert "[BOARD NOTICE] Deferred notice #1" in out_ok["output"]
        assert "board_notice" not in out_ok  # not duplicated!
        # Before `_on_tool_recorded`, DB row MUST still have delivered_at IS NULL!
        states_before = dict(_notice_delivered_states(db_path, "w2"))
        assert states_before[n1_id] is None

        # Now invoke `_on_tool_recorded` -> notice #1 is durably acked!
        on_tool_rec = _make_on_tool_recorded(board, guarded, "w2")
        on_tool_rec({"call_id": "c1", "logical_id": "l1", "tier1_truncated": False}, out_ok)
        states_after = dict(_notice_delivered_states(db_path, "w2"))
        assert states_after[n1_id] is not None

        # Case 2: `FreeBoardError` (exit 1: `board finalize --epoch 1` while not verifying)
        # MUST NOT consume or print notice in stdout; orchestrator attaches it ONCE in `out["board_notice"]`.
        n2_id = board.enqueue_worker_notice("w2", "verifier_revoked", "Error-path notice #2")
        out_err = guarded.call("bash", {"command": "board finalize --epoch 1"})
        assert out_err["exit_code"] == 1
        assert "[BOARD NOTICE]" not in out_err["output"]  # not consumed/printed on error stdout
        assert out_err.get("board_notice") == "Error-path notice #2"  # delivered ONCE via orchestrator
        # Still unacked in DB before `_on_tool_recorded` (crash-safe)!
        states_err_before = dict(_notice_delivered_states(db_path, "w2"))
        assert states_err_before[n2_id] is None

        # Persisted ack inside `_on_tool_recorded`:
        on_tool_rec({"call_id": "c2", "logical_id": "l2", "tier1_truncated": False}, out_err)
        states_err_after = dict(_notice_delivered_states(db_path, "w2"))
        assert states_err_after[n2_id] is not None


# ---------------------------------------------------------------------------
# 5. `board note -m`, `--json` never truncates, `--since` on notes & events, prompt symmetry
# ---------------------------------------------------------------------------


def test_ws1_note_message_flag_json_never_truncates_since_filter_and_prompt_symmetry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / BOARD_DB_FILENAME
    with FreeCollabBoardService(db_path, worker_ids=("w1", "w2"), initial_trunk_version="pub:0") as board:
        # `board note -m` and `--message` aliases work cleanly.
        r1 = dispatch_free_collab_cli(board, ["note", "-m", "hello via -m", "--json"], worker_id="w1")
        assert r1.exit_code == 0, r1.stdout
        n1_seq = json.loads(r1.stdout)["note"]["event_seq"]
        assert json.loads(r1.stdout)["note"]["body"] == "hello via -m"

        r2 = dispatch_free_collab_cli(board, ["note", "--message", "hello via --message", "--json"], worker_id="w1")
        assert r2.exit_code == 0, r2.stdout
        assert json.loads(r2.stdout)["note"]["body"] == "hello via --message"

        # Passing both positional and -m fails loud (exit 2); attachment flag still forbidden (exit 2).
        r_both = dispatch_free_collab_cli(board, ["note", "pos", "-m", "flag", "--json"], worker_id="w1")
        assert r_both.exit_code == 2 and json.loads(r_both.stdout)["error_code"] == "unexpected_args"
        r_att = dispatch_free_collab_cli(board, ["note", "-m", "hi", "--file", "a.txt", "--json"], worker_id="w1")
        assert r_att.exit_code == 2 and json.loads(r_att.stdout)["error_code"] == "attachments_forbidden"

        # `--json` NEVER truncates even if preview threshold is lowered!
        long_msg = "JSON_FULL_" + ("Z" * 100) + "_END"
        board.post_note(long_msg, worker_id="w1")
        monkeypatch.setattr(free_board_mod, "DEFAULT_NOTE_PREVIEW_CHARS", 20)
        r_json = dispatch_free_collab_cli(board, ["status", "--json"], worker_id="w2")
        assert r_json.exit_code == 0
        pj = json.loads(r_json.stdout)
        assert pj["truncated_seqs"] == []
        assert any(n["body"] == long_msg and n["truncated"] is False for n in pj["notes"])
        # `--full` stays idempotent and compatible.
        r_full = dispatch_free_collab_cli(board, ["status", "--full"], worker_id="w2")
        assert r_full.exit_code == 0 and long_msg in r_full.stdout

        # `--since` uniformly filters BOTH `notes` and `events`.
        pub1 = board.record_trunk_publish("w1", "pub:1", summary="before since")
        pub2 = board.record_trunk_publish("w1", "pub:2", summary="after since")
        n_after = board.post_note("after since note", worker_id="w1")
        r_since = dispatch_free_collab_cli(
            board, ["status", "--since", str(pub1["event_seq"]), "--json"], worker_id="w2"
        )
        assert r_since.exit_code == 0
        ps = json.loads(r_since.stdout)
        assert [n["seq"] for n in ps["notes"]] == [n_after.event_seq]
        assert [e["seq"] for e in ps["events"]] == [pub2["event_seq"]]
        assert n1_seq not in [n["seq"] for n in ps["notes"]]

    # Dual-arm prompt symmetry & updated non-blocking wait semantics.
    spec = SimpleNamespace(
        slug="symmetry-demo",
        instruction_text="Build and verify the requested utility.",
        workdir="/app",
        artifacts=(),
    )
    git_msgs = assemble_group_initial_messages(spec, arm=Arm.GIT, workers_count=3)
    pf_msgs = assemble_group_initial_messages(spec, arm=Arm.PF, workers_count=3)
    assert git_msgs[1] == pf_msgs[1]  # byte-for-byte identical user prompt across arms
    boundary = build_shared_collaboration_boundary(workdir="/app", workers_count=3)
    assert "Use `--full` for full text" not in boundary
    assert "key events" in boundary
    assert "non-blocking" in boundary
    assert "sleep" in boundary and "timeout" in boundary


# ---------------------------------------------------------------------------
# 6. C11 `native/build/board --help` sync & static binary check
# ---------------------------------------------------------------------------


def test_ws1_c11_board_help_in_sync_and_static_elf(tmp_path: Path, built_board_binary: Path) -> None:
    """Verify offline C11 `--help` and live server `--help` match updated copy and binary is static ELF."""
    file_out = subprocess.run(["file", str(built_board_binary)], capture_output=True, text=True, check=True).stdout
    assert "ELF" in file_out and "statically linked" in file_out
    ldd_proc = subprocess.run(["ldd", str(built_board_binary)], capture_output=True, text=True, check=False)
    combined_ldd = (ldd_proc.stdout + ldd_proc.stderr).lower()
    assert ".so" not in combined_ldd

    db_path = tmp_path / BOARD_DB_FILENAME
    rpc_dir = tmp_path / "board-rpc"
    with (
        FreeCollabBoardService(db_path, worker_ids=("w1",)) as board,
        PerWorkerBoardRpcPool(board, rpc_dir, ("w1",)) as pool,
    ):
        for subcmd in (None, "status", "note", "wait", "ready", "wake", "finalize"):
            argv = ["--help"] if subcmd is None else [subcmd, "--help"]
            # Offline C11 help (pointing at nonexistent socket)
            env_off = dict(os.environ)
            env_off["PF_BOARD_SOCK"] = str(tmp_path / "missing.sock")
            env_off["PF_BOARD_PROTOCOL"] = "free"
            off = subprocess.run(
                [str(built_board_binary), *argv],
                env=env_off,
                capture_output=True,
                text=True,
                check=False,
            )
            assert off.returncode == 0, off.stdout + off.stderr

            # Live host RPC help
            env_live = dict(os.environ)
            env_live["PF_BOARD_SOCK"] = str(pool.socket_path_for("w1"))
            env_live["PF_WORKER_ID"] = "w1"
            env_live["PF_BOARD_PROTOCOL"] = "free"
            live = subprocess.run(
                [str(built_board_binary), *argv],
                env=env_live,
                capture_output=True,
                text=True,
                check=False,
            )
            assert live.returncode == 0, live.stdout + live.stderr
            assert live.stdout == format_free_help_text(subcmd)
            assert off.stdout == live.stdout, f"offline vs live --help drift for {argv}:\nOFF:\n{off.stdout}\nLIVE:\n{live.stdout}"

        # Spot-check key updated phrases
        wait_help = format_free_help_text("wait")
        assert "Non-blocking state-transition command" in wait_help
        assert "timeout" in wait_help and "sleep" in wait_help
        status_help = format_free_help_text("status")
        assert "full notes, key events, and review state" in status_help
        note_help = format_free_help_text("note")
        assert "board note -m" in note_help


def test_ws1_status_text_headers_match_json_keys_one_to_one(tmp_path: Path) -> None:
    """Every TOON table column header in `board status` text must exist as an exact key in `--json`."""
    import re

    db_path = tmp_path / BOARD_DB_FILENAME
    with FreeCollabBoardService(db_path, worker_ids=("w1", "w2", "w3"), initial_trunk_version="pub:0") as board:
        board.record_trunk_publish("w1", "pub:1", summary="fix core")
        board.post_note("hello team", worker_id="w1")
        board.declare_ready("w1", summary="w1 ready on pub:1")
        # Ack all for w2 so w2 can park cleanly
        board.acknowledge_events("w2", [e.id for e in board.list_events()])
        board.register_wait("w2", reason="awaiting w3")
        board.isolate_member("w3", reason="provider_401")

        text_resp = dispatch_free_collab_cli(board, ["status"], worker_id="w1")
        json_resp = dispatch_free_collab_cli(board, ["status", "--json"], worker_id="w1")
        assert text_resp.exit_code == 0
        assert json_resp.exit_code == 0
        payload = json.loads(json_resp.stdout)

        headers = dict(re.findall(r"^(members|notes|events)\[\d+\]\{([^}]+)\}:$", text_resp.stdout, re.MULTILINE))
        assert set(headers.keys()) == {"members", "notes", "events"}
        for section, cols_csv in headers.items():
            cols = [c.strip() for c in cols_csv.split(",")]
            items = payload[section]
            assert items, f"expected non-empty {section}"
            for item in items:
                for col in cols:
                    assert col in item, f"column {col!r} from {section} text header missing in JSON keys {sorted(item)}"

        by_wid = {m["worker_id"]: m for m in payload["members"]}
        assert by_wid["w1"]["trunk"] == "pub:1"
        assert by_wid["w1"]["note"] == "w1 ready on pub:1"
        assert by_wid["w2"]["note"] == "awaiting w3"
        assert by_wid["w3"]["note"] == "provider_401"
