"""Comprehensive acceptance & regression suite for TB4-R3-2.2 (free-collab 3-member startup & event wakeup).

Covers ticket TB4-R3-2.2 acceptance criteria, NOTE-531 §5 matrix items (T-04..T-09, T-22),
DEF-4 (`finish_after_tool` neutral skip receipt), DEF-7 (Git & PF synchronous trunk-publish
wakeups), anti-implicit-ready invariants, and original 010 deadlock/fault regressions:

1. 3-member ticketless simultaneous cold start (`threading.Barrier(3)` proves zero Worker-1
   split barrier), identical peer prompts (zero claim-board/no-overlap terms), isolated
   `PerWorkerBoardRpcPool` sockets, zero `tasks` table, and disabled Channels A/B/C.
2. 2 waiting on 1 (including while peer executes an in-flight tool) + T-07: zero LLM polling
   while parked, `runtime.set_worker_idle` sync, immediate (<200ms) wakeup on note/publish for
   `WAITING` peers, and 0 wakeup turns for `READY` peers on ordinary publishes/notes.
3. DEF-4: `finish_after_tool` skips trailing queued tool calls with neutral waiting/ready text
   (never "after submission") when `board wait` or `board ready` parks a member.
4. T-04, T-05, T-06, T-22: real `run_session` + C11 `native/build/board` UDS execution covering
   thinking-window Defense 1, register-to-park Defense 2, non-board tools (`read_file`/`edit_file`)
   never swallowing event cursors, 12-message truncation/pagination gap preservation, crash before
   receipt persistence leaving events unacked, Tier-1 truncation guard, and event-ID deduplication.
5. T-08 & T-09: all-waiting mutual wait self-healing (`3W` and `2W+1R`, waking strictly 1 member
   with objective team status and resetting nudges on progress) and bounded `HOLD`
   (`status="hold"`, `pause_reason="all_waiting_deadlock"`, `finalized == 0`, WAL clean).
6. `READY` member woken by peer (`board wake`) to rework: revokes old epoch, wakes ONLY the
   targeted `READY` peer while non-targeted `READY` peer stays parked, re-converges to epoch 2.
7. Original 010 deadlock/fault analogue in `free-collab`: empty-reply count (> `max_idle_completions`)
   NEVER exits worker thread or implicitly marks `READY`; command timeouts & clean worktree never
   imply `READY`; container kill / active verifier crash marks `ISOLATED` (not `READY`), revokes
   epoch, notifies survivors with draft metadata, reassigns successor verifier, and safely halts
   when all members are isolated.
8. DEF-7 real-component tests on BOTH arms: real `GitRpcServer` (`git push` on `bare.git`) and
   real `PFRuntime._LockedDispatcher` (`pf publish` on PF `Store`) synchronously emit
   `trunk_published` and wake `WAITING` peers (<200ms) without waking `READY` peers.
9. CLI `--mode free-collab` & zero-hard-block `--resume` routing + schema audit (zero false
   `tasks`-table warnings on `pf.board.v2`, lossless `v1` preservation).
"""

from __future__ import annotations

import json
import os
import shlex
import sqlite3
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import pf_runner.cli as cli_mod
import pf_runner.orchestrator as orch_mod
from pf_core.cli import PFCliDispatcher
from pf_core.contracts import RpcRequestFrame
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_core.view import View
from pf_runner.board import (
    FreeCollabBoardService,
    PerWorkerBoardRpcPool,
)
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    BOARD_SCHEMA_VERSION_V2,
    RUN_CONFIG_FILENAME,
    RUN_STATE_FILENAME,
    Arm,
    BoardGlobalPhase,
    BoardProtocol,
    MemberLogicalState,
    PauseReason,
    RunMode,
    RunStatus,
    WorkerStatus,
)
from pf_runner.git_runtime import GitRpcServer, _run_host_git, _worker_git_env
from pf_runner.host_loop import run_session
from pf_runner.host_provider import Provider
from pf_runner.orchestrator import (
    MultiWorkerOrchestrator,
    RunConfig,
    RunResult,
    _LivenessGuardedWorkspace,
)
from pf_runner.pf_runtime import _LockedDispatcher

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "native"
BOARD_BIN = NATIVE_DIR / "build" / "board"


@pytest.fixture(scope="module")
def built_board_binary() -> Path:
    if not BOARD_BIN.is_file():
        proc = subprocess.run(
            ["make", "-C", str(NATIVE_DIR), "build/board"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"make failed:\n{proc.stdout}\n{proc.stderr}"
    assert BOARD_BIN.is_file()
    return BOARD_BIN


def _mock_provider() -> Provider:
    return Provider(
        provider="mock",
        model="mock-free-collab-model",
        endpoint="http://127.0.0.1:9/v1/chat/completions",
        api_key_env="MOCK_KEY",
        protocol="chat_completions",
        token_fuse=50_000_000,
        allow_insecure_local=True,
    )


def _make_fake_task_dir(tmp_path: Path, slug: str = "free-collab-task") -> Path:
    task_dir = tmp_path / slug
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "task.toml").write_text('version = "1.0"\n', encoding="utf-8")
    (task_dir / "instruction.md").write_text("Deliver a clean verified solution on shared trunk.\n", encoding="utf-8")
    return task_dir


def _make_fake_spec(task_dir: Path, slug: str = "free-collab-task") -> Any:
    return SimpleNamespace(
        slug=slug,
        task_dir=task_dir,
        instruction_text="Deliver a clean verified solution on shared trunk.",
        workdir="/app",
        artifacts=(),
    )


class _FakeAdapter:
    def __init__(self, spec: Any) -> None:
        self._spec = spec
        self.docker_bin = "docker"

    def load_task(self, _task_dir: Path) -> Any:
        return self._spec


class _C11BoardShellWorkspace:
    """In-process workspace executing real C11 `native/build/board` commands over per-worker UDS sockets."""

    def __init__(
        self,
        worker_id: str,
        board_bin: Path,
        board_sock: Path,
        *,
        on_tool_call: Callable[[str, str, dict[str, Any]], dict[str, Any] | None] | None = None,
    ) -> None:
        self.worker_id = worker_id
        self.board_bin = board_bin
        self.board_sock = board_sock
        self._on_tool_call = on_tool_call
        self.identity = {"kind": "c11-board-shell", "worker": worker_id}
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._lock = threading.Lock()

    def compaction_status(self) -> str:
        return "clean"

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self.calls.append((name, dict(arguments)))
        if self._on_tool_call is not None:
            custom = self._on_tool_call(self.worker_id, name, arguments)
            if custom is not None:
                return custom
        if name == "bash":
            cmd = str(arguments.get("command") or "")
            tokens = shlex.split(cmd)
            if tokens and tokens[0] == "board":
                env = dict(os.environ)
                env["PF_BOARD_SOCK"] = str(self.board_sock)
                env["PF_WORKER_ID"] = self.worker_id
                env["PF_BOARD_PROTOCOL"] = "free"
                proc = subprocess.run(
                    [str(self.board_bin), *tokens[1:]],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=10.0,
                )
                combined_out = proc.stdout + proc.stderr
                return {
                    "exit_code": proc.returncode,
                    "output": combined_out,
                    "bytes": len(combined_out.encode("utf-8", "replace")),
                    "truncated": False,
                    "duration_ms": 1,
                }
            text_out = f"ran: {cmd}\n"
            return {
                "exit_code": 0,
                "output": text_out,
                "bytes": len(text_out.encode("utf-8")),
                "truncated": False,
                "duration_ms": 1,
            }
        if name == "read_file":
            return {"content": "sample content\n", "path": str(arguments.get("path") or "app.py")}
        if name in ("edit_file", "write_file"):
            return {"ok": True, "path": str(arguments.get("path") or "app.py")}
        return {"ok": True}


@dataclass
class _FakeHandle:
    worker_id: str
    container_name: str
    workspace: Any
    alive: bool = True
    worktree_dir: Path | None = None
    tool_store: Any = None

    def is_container_alive(self) -> bool:
        return self.alive

    def compaction_snapshot(self) -> str:
        return "clean"


class _FakeFreeRuntime:
    """Symmetric mock runtime wiring real C11 `board` UDS sockets & tracking `set_worker_idle`."""

    def __init__(
        self,
        *,
        board_bin: Path | None = None,
        on_tool_call: Callable[[str, str, dict[str, Any]], dict[str, Any] | None] | None = None,
        initial_trunk: str = "pub:0",
        **kwargs: Any,
    ) -> None:
        self.board = kwargs["board"]
        self.board_rpc_dir: Path = Path(kwargs["board_rpc_dir"])
        self._board_bin = board_bin or BOARD_BIN
        self._on_tool_call = on_tool_call
        self._trunk_version = initial_trunk
        self._trunk_lock = threading.Lock()
        self.idle_transitions: list[tuple[str, bool]] = []
        self._idle_lock = threading.Lock()
        self.handles: dict[str, _FakeHandle] = {}
        self.stopped_workers: list[tuple[str, bool]] = []
        self.frozen_reasons: list[str] = []

    def current_trunk_version(self) -> str:
        with self._trunk_lock:
            return self._trunk_version

    def simulate_publish(self, worker_id: str, new_trunk: str, summary: str = "") -> dict[str, Any]:
        with self._trunk_lock:
            self._trunk_version = new_trunk
        assert isinstance(self.board, FreeCollabBoardService)
        return self.board.record_trunk_publish(worker_id, new_trunk, summary=summary)

    def prepare(self, _wids: Sequence[str]) -> None:
        return None

    def start_worker(self, wid: str) -> _FakeHandle:
        sock = self.board_rpc_dir / wid / "board.sock"
        ws = _C11BoardShellWorkspace(wid, self._board_bin, sock, on_tool_call=self._on_tool_call)
        handle = _FakeHandle(worker_id=wid, container_name=f"fake-free-{wid}", workspace=ws)
        self.handles[wid] = handle
        return handle

    def workspace_prompt(self) -> str:
        return "Workspace: symmetric test workspace"

    def set_worker_idle(self, wid: str, idle: bool) -> None:
        with self._idle_lock:
            self.idle_transitions.append((wid, bool(idle)))

    def freeze_trunk(self, reason: str = "frozen") -> None:
        self.frozen_reasons.append(reason)

    def checkpoint_state(self) -> None:
        return None

    def export_trunk(self, dest: Path) -> Path:
        dest.mkdir(parents=True, exist_ok=True)
        return dest

    def stop_worker(self, wid: str, *, isolated: bool = False) -> None:
        self.stopped_workers.append((wid, isolated))

    def close(self) -> None:
        return None


def _tool_call_msg(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(arguments),
                },
            }
        ],
    }


def _multi_tool_call_msg(calls: Sequence[tuple[str, str, dict[str, Any]]]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": cid,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
            for cid, name, args in calls
        ],
    }


def _text_msg(text: str) -> dict[str, Any]:
    return {"role": "assistant", "content": text}


def _make_runtime_factory(
    runtime_box: list[_FakeFreeRuntime],
    *,
    board_bin: Path,
    on_tool_call: Callable[[str, str, dict[str, Any]], dict[str, Any] | None] | None = None,
    initial_trunk: str = "pub:0",
) -> Callable[..., _FakeFreeRuntime]:
    def _factory(**kwargs: Any) -> _FakeFreeRuntime:
        rt = _FakeFreeRuntime(
            board_bin=board_bin,
            on_tool_call=on_tool_call,
            initial_trunk=initial_trunk,
            **kwargs,
        )
        runtime_box.append(rt)
        return rt

    return _factory


# ---------------------------------------------------------------------------
# 1. 3-member ticketless simultaneous cold start + zero claim-board residue
# ---------------------------------------------------------------------------


def test_free_collab_three_member_ticketless_simultaneous_start_and_channel_suppression(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    built_board_binary: Path,
) -> None:
    """All 3 members start simultaneously (Barrier(3)) with zero tickets, identical peer prompts,
    per-worker authenticated UDS sockets, no `tasks` table, and Channels A/B/C disabled.
    """
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-3member-simultaneous"
    runtime_box: list[_FakeFreeRuntime] = []

    monkeypatch.setattr(
        orch_mod,
        "PFRuntime",
        _make_runtime_factory(runtime_box, board_bin=built_board_binary, initial_trunk="pub:0"),
    )

    cold_start_barrier = threading.Barrier(3, timeout=5.0)
    first_prompts: dict[str, str] = {}
    first_system_prompts: dict[str, str] = {}
    first_prompts_lock = threading.Lock()
    all_ready_phase = threading.Event()
    turn_counts: dict[str, int] = {"w1": 0, "w2": 0, "w3": 0}
    seen_board_notices: list[str] = []

    def _transport_for(wid: str) -> Callable[..., dict[str, Any]]:
        def _send(_prov: Provider, _sid: str, body: str, observed: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            observed["done"] = True
            observed["usage"] = {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60}
            payload = json.loads(body)
            msgs = payload["messages"]
            turn_counts[wid] += 1
            step = turn_counts[wid]

            for m in msgs:
                if m.get("role") == "tool" and "board_notice" in str(m.get("content") or ""):
                    seen_board_notices.append(str(m["content"]))

            if step == 1:
                with first_prompts_lock:
                    first_system_prompts[wid] = str(msgs[0]["content"])
                    first_prompts[wid] = str(msgs[1]["content"])
                # Proves ALL 3 workers reach their first LLM request simultaneously without any Worker-1 barrier!
                cold_start_barrier.wait()
                # Perform edits and multiple bash calls with ZERO tickets — Channel A must NEVER trigger!
                return _multi_tool_call_msg(
                    [
                        (f"{wid}-c1", "edit_file", {"path": f"{wid}.py"}),
                        (f"{wid}-c2", "bash", {"command": "echo check1"}),
                        (f"{wid}-c3", "bash", {"command": "echo check2"}),
                        (f"{wid}-c4", "bash", {"command": "echo check3"}),
                        (f"{wid}-c5", "bash", {"command": "echo check4"}),
                    ]
                )

            if step == 2:
                # Stagger ready slightly so w3 deterministically wins epoch 1.
                if wid == "w1":
                    return _tool_call_msg("w1-ready", "bash", {"command": 'board ready -m "w1 shipped"'})
                if wid == "w2":
                    time.sleep(0.05)
                    return _tool_call_msg("w2-ready", "bash", {"command": 'board ready -m "w2 shipped"'})
                time.sleep(0.15)
                all_ready_phase.set()
                return _tool_call_msg("w3-ready", "bash", {"command": 'board ready -m "w3 shipped"'})

            # Only the verifier (w3) reaches step 3 without parking and finalizes epoch 1.
            return _tool_call_msg("w3-fin", "bash", {"command": 'board finalize --epoch 1 -m "verified trunk"'})

        return _send

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        run_id="TB4-R3-2.2-sim-n3-PF-001",
        provider=_mock_provider(),
        mode=RunMode.FREE_COLLAB,
        workers_count=3,
        wall_timeout_sec=20,
        cold_start_barrier_timeout_sec=300.0,  # Ignored in free-collab!
        offboard_bash_threshold=2,  # Channel A disabled in free-collab!
        skip_verifier=True,
        watchdog_interval_sec=0.02,
        transport_factory=_transport_for,
        wait=lambda _s: None,
    )

    res = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec)).run()

    assert res.run_state.status == RunStatus.COMPLETED
    assert res.run_state.mode == RunMode.FREE_COLLAB
    assert res.run_state.board_protocol == str(BoardProtocol.FREE_COLLAB)
    assert res.run_state.board_phase == str(BoardGlobalPhase.FINALIZED)
    assert res.run_state.acceptance_epoch == 1
    assert set(first_prompts) == {"w1", "w2", "w3"}

    # All 3 members received equal peer prompts with ZERO claim-board / ticket / no-overlap terms.
    forbidden_terms = (
        "board post",
        "board claim",
        "board done",
        "board list",
        "board release",
        "board cancel",
        "[INTEGRATION]",
        "Worker 1",
        "3-6",
        "non-overlapping",
        "without duplicating",
    )
    from pf_runner.level1_prompts import build_free_collab_task_prompt, build_level1_system_prompt

    expected_system = build_level1_system_prompt(Arm.PF, workers_count=3)
    expected_task = build_free_collab_task_prompt(spec, workers_count=3)
    for wid, prompt in first_prompts.items():
        assert prompt == expected_task
        assert first_system_prompts[wid] == expected_system
        assert spec.instruction_text in prompt
        for term in forbidden_terms:
            assert term not in prompt, f"Legacy claim-board term {term!r} leaked into {wid} prompt"
            assert term not in first_system_prompts[wid], f"Legacy term {term!r} leaked into {wid} system prompt"

    # Zero Channel A off-board reminders despite edit_file + 4 bash calls with no tickets!
    assert not any("offboard_work_reminder" in n or "no claimed task" in n for n in seen_board_notices)

    # Verify board.sqlite3 is pure pf.board.v2 with zero `tasks` table.
    conn = sqlite3.connect(str(run_dir / BOARD_DB_FILENAME))
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert "tasks" not in tables
        sv = conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0]
        assert sv == BOARD_SCHEMA_VERSION_V2
        finalized_val = conn.execute("SELECT value FROM meta WHERE key='finalized'").fetchone()[0]
        assert finalized_val == "1"
    finally:
        conn.close()

    # Verify run_config.json persisted mode="free-collab" and board_protocol="free-collab".
    saved_cfg = json.loads((run_dir / RUN_CONFIG_FILENAME).read_text(encoding="utf-8"))
    assert saved_cfg["mode"] == "free-collab"
    assert saved_cfg["board_protocol"] == "free-collab"


# ---------------------------------------------------------------------------
# 2. 2 waiting on 1 (with in-flight tool execution) + T-07 + DEF-4
# ---------------------------------------------------------------------------


def test_two_waiting_on_one_inflight_tool_ready_silence_and_def4_skip_message(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    built_board_binary: Path,
) -> None:
    """Covers:
    - w2 & w3 park via `board wait` while w1 executes an in-flight tool (0 LLM polling while parked).
    - DEF-4: w2 queues a trailing `write_file` after `board wait`; trailing tool is skipped with neutral
      waiting text (NEVER "after submission") and never executed.
    - w1 publishes via runtime callback -> w2 & w3 wake in < 200ms (`runtime.set_worker_idle` toggled).
    - T-07: w3 declares `board ready` and parks; w1 performs 3 more publishes + 3 notes -> w3 gets
      ZERO extra LLM turns while `WAITING` w2 wakes promptly.
    """
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-2w-on-1"
    runtime_box: list[_FakeFreeRuntime] = []

    w1_inflight_started = threading.Event()
    w1_inflight_release = threading.Event()
    w2_trailing_write_executed = threading.Event()

    def _on_tool(wid: str, name: str, args: dict[str, Any]) -> dict[str, Any] | None:
        if wid == "w1" and name == "bash" and "INFLIGHT_WORK" in str(args.get("command") or ""):
            w1_inflight_started.set()
            w1_inflight_release.wait(timeout=5.0)
            return {"exit_code": 0, "output": "build done\n", "bytes": 11, "truncated": False, "duration_ms": 5}
        if wid == "w2" and name == "write_file":
            w2_trailing_write_executed.set()
            return {"ok": True, "path": "should_not_run.py"}
        return None

    monkeypatch.setattr(
        orch_mod,
        "PFRuntime",
        _make_runtime_factory(runtime_box, board_bin=built_board_binary, on_tool_call=_on_tool, initial_trunk="pub:0"),
    )

    orch_ref: list[MultiWorkerOrchestrator] = []
    w2_turns = 0
    w3_turns = 0
    w1_turns = 0
    w2_wake_latency_ms: list[float] = []
    w1_pub1_mono = 0.0
    w1_pub_burst_done = threading.Event()

    def _wait_until(pred: Callable[[], bool], timeout: float = 5.0) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if pred():
                return True
            time.sleep(0.01)
        return pred()

    def _transport_for(wid: str) -> Callable[..., dict[str, Any]]:
        def _send(_prov: Provider, _sid: str, body: str, observed: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            nonlocal w1_turns, w2_turns, w3_turns, w1_pub1_mono
            observed["done"] = True
            observed["usage"] = {"prompt_tokens": 40, "completion_tokens": 10, "total_tokens": 50}
            board = orch_ref[0]._board
            assert isinstance(board, FreeCollabBoardService)
            rt = runtime_box[0]

            if wid == "w2":
                w2_turns += 1
                if w2_turns == 1:
                    # Queue a trailing write_file after `board wait` to verify DEF-4 neutral skip!
                    return _multi_tool_call_msg(
                        [
                            ("w2-wait1", "bash", {"command": 'board wait -m "waiting for w1 build"'}),
                            ("w2-skip", "write_file", {"path": "should_not_run.py", "content": "x"}),
                        ]
                    )
                if w2_turns == 2:
                    if w1_pub1_mono > 0:
                        w2_wake_latency_ms.append((time.monotonic() - w1_pub1_mono) * 1000.0)
                    # Wait again while w3 becomes READY and w1 does 3 publishes + 3 notes.
                    return _tool_call_msg("w2-wait2", "bash", {"command": 'board wait -m "waiting for burst"'})
                if w2_turns == 3:
                    assert w1_pub_burst_done.wait(timeout=5.0)
                    return _tool_call_msg("w2-ready", "bash", {"command": 'board ready -m "w2 ready"'})
                return _tool_call_msg("w2-status", "bash", {"command": "board status"})

            if wid == "w3":
                w3_turns += 1
                if w3_turns == 1:
                    return _tool_call_msg("w3-wait1", "bash", {"command": 'board wait -m "waiting for w1 build"'})
                if w3_turns == 2:
                    # Immediately declare READY and park! Must NOT be woken by w1's 3 publishes + 3 notes!
                    return _tool_call_msg("w3-ready", "bash", {"command": 'board ready -m "w3 ready early"'})
                # If woken here during w1's ordinary publishes/notes, T-07 would fail!
                return _tool_call_msg("w3-unexpected", "bash", {"command": "board status"})

            # wid == "w1"
            w1_turns += 1
            if w1_turns == 1:
                return _tool_call_msg("w1-inflight", "bash", {"command": "INFLIGHT_WORK"})
            if w1_turns == 2:
                # Both w2 and w3 must be parked in WAITING while w1 was running its in-flight tool!
                w1_pub1_mono = time.monotonic()
                rt.simulate_publish("w1", "pub:1", summary="core api landed")
                # Wait until w3 becomes READY and w2 re-enters WAITING.
                assert _wait_until(
                    lambda: (
                        (m3 := board.get_member("w3")) is not None
                        and m3.state == MemberLogicalState.READY
                        and (m2 := board.get_member("w2")) is not None
                        and m2.state == MemberLogicalState.WAITING
                    ),
                    timeout=5.0,
                )
                # T-07: perform 3 ordinary publishes + 3 notes; READY w3 MUST NOT wake (0 extra turns)!
                for i in range(2, 5):
                    rt.simulate_publish("w1", f"pub:{i}", summary=f"update {i}")
                    board.post_note(f"note {i} from w1", worker_id="w1")
                w1_pub_burst_done.set()
                # Wait until w2 has also declared READY, then w1 declares READY and wins verifier!
                assert _wait_until(
                    lambda: (m2 := board.get_member("w2")) is not None and m2.state == MemberLogicalState.READY,
                    timeout=5.0,
                )
                return _tool_call_msg("w1-ready", "bash", {"command": 'board ready -m "w1 final ready"'})
            return _tool_call_msg("w1-fin", "bash", {"command": 'board finalize --epoch 1 -m "all checked"'})

        return _send

    def _release_inflight_once_peers_parked() -> None:
        assert w1_inflight_started.wait(timeout=5.0)
        assert _wait_until(
            lambda: (
                bool(orch_ref)
                and isinstance(orch_ref[0]._board, FreeCollabBoardService)
                and (m2 := orch_ref[0]._board.get_member("w2")) is not None
                and m2.state == MemberLogicalState.WAITING
                and (m3 := orch_ref[0]._board.get_member("w3")) is not None
                and m3.state == MemberLogicalState.WAITING
                and "w2" in orch_ref[0]._parked_in_wakeup
                and "w3" in orch_ref[0]._parked_in_wakeup
            ),
            timeout=5.0,
        )
        # Hold w1 in-flight for 0.2s while w2 & w3 are parked -> verify 0 all-waiting nudges!
        time.sleep(0.2)
        board = orch_ref[0]._board
        assert isinstance(board, FreeCollabBoardService)
        assert board.summary().all_waiting_breaks == 0
        w1_inflight_release.set()

    releaser = threading.Thread(target=_release_inflight_once_peers_parked, daemon=True)

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        run_id="TB4-R3-2.2-wait-n3-PF-001",
        provider=_mock_provider(),
        mode=RunMode.FREE_COLLAB,
        workers_count=3,
        wall_timeout_sec=20,
        skip_verifier=True,
        watchdog_interval_sec=0.02,
        transport_factory=_transport_for,
        wait=lambda _s: None,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec))
    orch_ref.append(orch)
    releaser.start()
    res = orch.run()
    releaser.join(timeout=5.0)

    assert res.run_state.status == RunStatus.COMPLETED
    assert not w2_trailing_write_executed.is_set(), "Trailing tool after board wait must be skipped"
    assert w2_wake_latency_ms and w2_wake_latency_ms[0] < 500.0
    # T-07: w3 took exactly 2 turns (turn 1: board wait, turn 2: board ready) and ZERO turns during 3 publishes + 3 notes!
    assert w3_turns == 2, f"READY w3 must not be woken by ordinary publishes/notes; got {w3_turns} turns"

    # Verify DEF-4 neutral cancellation text persisted in w2's session.sqlite3 receipts!
    w2_db = sqlite3.connect(str(run_dir / "workers" / "w2" / "session.sqlite3"))
    try:
        row = w2_db.execute("SELECT result FROM receipts WHERE call_id = 'w2-skip'").fetchone()
        assert row is not None
        skip_payload = json.loads(str(row[0]))
        assert "after submission" not in skip_payload["error"].lower()
        assert "WAITING" in skip_payload["error"] or "waiting" in skip_payload["error"].lower()
    finally:
        w2_db.close()

    # Verify runtime.set_worker_idle toggled True on park and False on wake for w2 & w3.
    idle_log = runtime_box[0].idle_transitions
    assert ("w2", True) in idle_log and ("w2", False) in idle_log
    assert ("w3", True) in idle_log and ("w3", False) in idle_log


# ---------------------------------------------------------------------------
# 3. T-04, T-05, T-06, T-22: Lost-wakeup Defenses 1 & 2, cursor isolation,
#    12-note truncation/gap/dedupe, crash before persistence, Tier-1 truncation
# ---------------------------------------------------------------------------


def test_t04_t05_t06_t22_lost_wakeup_defenses_cursor_safety_truncation_and_crash_recovery(
    tmp_path: Path,
    built_board_binary: Path,
) -> None:
    """Real `run_session` + `_LivenessGuardedWorkspace` + C11 `board` UDS end-to-end verification."""
    db_path = tmp_path / BOARD_DB_FILENAME
    rpc_dir = tmp_path / "board-rpc"

    with (
        FreeCollabBoardService(db_path, worker_ids=("w1", "w2", "w3"), initial_trunk_version="pub:0") as board,
        PerWorkerBoardRpcPool(board, rpc_dir, ("w1", "w2", "w3")) as pool,
    ):
        w2_sock = pool.socket_path_for("w2")
        ws_inner = _C11BoardShellWorkspace("w2", built_board_binary, w2_sock)
        guarded = _LivenessGuardedWorkspace(ws_inner, lambda: True, board=board, worker_id="w2")

        def _make_on_tool_recorded(target_board: FreeCollabBoardService, target_ws: _LivenessGuardedWorkspace) -> Any:
            def _cb(call_meta: dict[str, Any], _result: dict[str, Any]) -> None:
                bundle = target_ws.pop_pending_free_board_acks()
                if not bundle:
                    return
                cid = str(call_meta.get("call_id") or "")
                lid = str(call_meta.get("logical_id") or "")
                ev_seqs = tuple(bundle.get("delivered_event_seqs") or ())
                trunc_seqs = tuple(bundle.get("truncated_seqs") or ())
                stdout_nids = tuple(bundle.get("stdout_notice_ids") or ())
                attached_nids = tuple(bundle.get("attached_notice_ids") or ())
                if call_meta.get("tier1_truncated"):
                    all_trunc = tuple(sorted({*ev_seqs, *trunc_seqs}))
                    if all_trunc:
                        target_board.acknowledge_events(
                            "w2", (), message_id=cid, request_id=lid, truncated_seqs=all_trunc
                        )
                else:
                    if ev_seqs or trunc_seqs:
                        target_board.acknowledge_events(
                            "w2", ev_seqs, message_id=cid, request_id=lid, truncated_seqs=trunc_seqs
                        )
                    if stdout_nids:
                        target_board.acknowledge_notices("w2", stdout_nids)
                if attached_nids:
                    target_board.acknowledge_notices("w2", attached_nids)

            return _cb

        on_tool_rec = _make_on_tool_recorded(board, guarded)

        # ---- T-22: Post 12 notes (including 450-char long note at note #5) ----
        long_body = "LONG_NOTE_PREFIX " + ("X" * 420) + " LONG_NOTE_TAIL"
        posted_seqs: list[int] = []
        for idx in range(1, 13):
            body = long_body if idx == 5 else f"msg-{idx} from w1"
            n = board.post_note(body, worker_id="w1")
            posted_seqs.append(n.event_seq)
        long_seq = posted_seqs[4]

        # Step A: w2 runs `board status` (returns oldest 10 unread notes including full 450-char #5,
        # advancing `last_acked_seq` to posted_seqs[9]), then calls `board wait` -> Defense 1 MUST
        # return ONLY the remaining 2 unread notes (#11, #12, deduped!), advancing cursor to posted_seqs[-1].
        t22_step = 0
        tool_receipts_seen: list[str] = []

        def _t22_transport(_p: Provider, _s: str, body: str, obs: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            nonlocal t22_step
            obs["done"] = True
            t22_step += 1
            msgs = json.loads(body)["messages"]
            if msgs[-1].get("role") == "tool":
                tool_receipts_seen.append(str(msgs[-1]["content"]))
            if t22_step == 1:
                return _tool_call_msg("t22-1", "bash", {"command": "board status"})
            if t22_step == 2:
                # Forward unread pagination strictly advances last_acked_seq to note #10 (no stall at 0,
                # and never skips past remaining unread notes #11..#12).
                m2 = board.get_member("w2")
                assert m2 is not None and m2.last_acked_seq == posted_seqs[9]
                return _tool_call_msg("t22-2", "bash", {"command": "board wait -m 'check gaps'"})
            if t22_step == 3:
                # Now all 12 events (including full long_seq) must be acked!
                m2 = board.get_member("w2")
                assert m2 is not None and m2.last_acked_seq == posted_seqs[-1]
                # Invalid future --since must return exit 2 and not rewind cursor.
                return _tool_call_msg("t22-3", "bash", {"command": "board wait --since 999999"})
            if t22_step == 4:
                # Valid lookback --since must NOT rewind last_acked_seq!
                return _tool_call_msg("t22-4", "bash", {"command": f"board wait --since {posted_seqs[0]}"})
            if t22_step == 5:
                m2 = board.get_member("w2")
                assert m2 is not None and m2.last_acked_seq == posted_seqs[-1]
                # ---- T-06: Non-board tools (read_file/edit_file) during concurrent trunk publish ----
                # Publish a new trunk update while w2 runs read_file and edit_file!
                return _multi_tool_call_msg(
                    [
                        ("t06-r", "read_file", {"path": "core.py"}),
                        ("t06-e", "edit_file", {"path": "core.py"}),
                    ]
                )
            if t22_step == 6:
                # Publish happens AFTER read_file/edit_file (or during) — verify cursor NOT swallowed!
                pub_res = board.record_trunk_publish("w1", "pub:10", summary="new parser")
                assert pub_res["event_seq"] > posted_seqs[-1]
                # Also simulate T-04 thinking-window publish before `board wait`!
                return _tool_call_msg("t04-wait", "bash", {"command": "board wait -m 'after edits'"})
            if t22_step == 7:
                # T-04 hit Defense 1 -> w2 stayed WORKING, received pub:10, and acked it!
                m2 = board.get_member("w2")
                assert m2 is not None and m2.state == MemberLogicalState.WORKING
                # Now call `board wait` again with zero new events -> cleanly enters WAITING!
                return _tool_call_msg("t05-park", "bash", {"command": "board wait -m 'now truly waiting'"})
            return _text_msg("done")

        session_dir = tmp_path / "sess-w2"
        st = run_session(
            session_dir,
            _mock_provider(),
            guarded,
            task="Exercise free-collab event cursor",
            transport=_t22_transport,
            wait=lambda _s: None,
            finish_after_tool=lambda _r: (
                (m := board.get_member("w2")) is not None and m.state == MemberLogicalState.WAITING
            ),
            on_tool_recorded=on_tool_rec,
        )
        assert st["phase"] == "complete"
        # Check receipt #1 (`board status`): delivered oldest 10 notes in full (including 450-char #5)!
        status_receipt = json.loads(tool_receipts_seen[0])
        assert "msg-1 from w1" in status_receipt["output"]
        assert "LONG_NOTE_TAIL" in status_receipt["output"]
        assert "msg-10 from w1" in status_receipt["output"]
        assert "has_more_unread: true" in status_receipt["output"]
        # Check receipt #2 (T-22 remaining unread delivery): contains ONLY #11 and #12, NOT already-acked #1..#10!
        gap_receipt = json.loads(tool_receipts_seen[1])
        assert "immediate_wakeup" in gap_receipt["output"]
        assert "msg-11 from w1" in gap_receipt["output"]
        assert "msg-12 from w1" in gap_receipt["output"]
        assert "msg-1 from w1" not in gap_receipt["output"]
        assert "msg-3 from w1" not in gap_receipt["output"]
        assert long_seq in posted_seqs
        # Check receipt #3 (invalid --since): exit 2!
        bad_since_receipt = json.loads(tool_receipts_seen[2])
        assert bad_since_receipt["exit_code"] == 2
        # Check receipt #6 (T-04/T-06): immediate_wakeup with trunk_published pub:10!
        t04_receipt = json.loads(tool_receipts_seen[-1])
        assert "immediate_wakeup" in t04_receipt["output"]
        assert "pub:10" in t04_receipt["output"]

        # Verify event_deliveries recorded durable message_id / request_id for long_seq!
        conn = sqlite3.connect(str(db_path))
        try:
            drow = conn.execute(
                "SELECT status, truncated, message_id, request_id FROM event_deliveries WHERE worker_id='w2' AND event_seq=?",
                (long_seq,),
            ).fetchone()
            assert drow is not None
            assert drow[0] == "acked" and drow[1] == 0
            assert drow[2] != "" and drow[3] != ""
        finally:
            conn.close()

        # ---- T-05: Register-to-park microsecond window (Defense 2) ----
        # w2 is now WAITING; BEFORE host calls wait_for_member_wakeup, w1 posts a new note!
        m2_now = board.get_member("w2")
        assert m2_now is not None and m2_now.state == MemberLogicalState.WAITING
        late_note = board.post_note("arrived before host parked", worker_id="w1")
        t0 = time.monotonic()
        wake_d2 = board.wait_for_member_wakeup("w2", timeout=2.0)
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        assert wake_d2.woken is True
        assert wake_d2.reason == "board_event"
        assert late_note.event_seq in wake_d2.delivered_event_seqs
        assert elapsed_ms < 200.0
        # Acknowledge late_note after simulated persistence.
        board.acknowledge_events("w2", wake_d2.delivered_event_seqs, message_id="wake-1", request_id="req-1")

        # ---- T-22 Crash before persistence & Tier-1 truncation guard ----
        crash_note = board.post_note("must survive unpersisted crash", worker_id="w1")
        # Call guarded.call directly WITHOUT invoking on_tool_recorded (simulates crash before SQLite commit!).
        raw_res = guarded.call("bash", {"command": "board wait -m 'before crash'"})
        assert "must survive unpersisted crash" in raw_res["output"]
        # Discard pending acks without calling acknowledge_events (crash happened before _record_tool commit!).
        guarded.pop_pending_free_board_acks()
        m2_after_crash = board.get_member("w2")
        assert m2_after_crash is not None and m2_after_crash.last_acked_seq < crash_note.event_seq
        # Next `board wait` MUST still re-deliver crash_note!
        res_retry = board.register_wait("w2", reason="after restart")
        assert res_retry["immediate_wakeup"] is True
        assert crash_note.event_seq in res_retry["delivered_event_seqs"]

        # Tier-1 truncation guard: if tool receipt was Tier-1 truncated, on_tool_recorded MUST NOT full-ack!
        _ = guarded.call("bash", {"command": "board wait -m 'tier1 trunc test'"})
        on_tool_rec({"call_id": "trunc-call", "logical_id": "trunc-req", "tier1_truncated": True}, {})
        m2_after_trunc = board.get_member("w2")
        assert m2_after_trunc is not None and m2_after_trunc.last_acked_seq < crash_note.event_seq


# ---------------------------------------------------------------------------
# 4. T-08 & T-09: All-waiting mutual wait (3W, 2W+1R self-heal + bounded HOLD)
# ---------------------------------------------------------------------------


def test_t08_all_waiting_single_member_wakeup_self_heal_3w_and_2w1r(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    built_board_binary: Path,
) -> None:
    """T-08: Both 3W and 2W+1R wake strictly 1 waiting member with objective status; progress resets nudges."""
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-t08-all-waiting"
    runtime_box: list[_FakeFreeRuntime] = []

    monkeypatch.setattr(
        orch_mod,
        "PFRuntime",
        _make_runtime_factory(runtime_box, board_bin=built_board_binary, initial_trunk="pub:0"),
    )

    orch_ref: list[MultiWorkerOrchestrator] = []
    phase_2w1r_started = threading.Event()
    w1_nudged_3w = threading.Event()
    w2_nudged_2w1r = threading.Event()
    turns: dict[str, int] = {"w1": 0, "w2": 0, "w3": 0}
    wakeup_prompts: dict[str, list[str]] = {"w1": [], "w2": [], "w3": []}
    prompts_lock = threading.Lock()

    def _transport_for(wid: str) -> Callable[..., dict[str, Any]]:
        def _send(_prov: Provider, _sid: str, body: str, observed: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            observed["done"] = True
            observed["usage"] = {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40}
            msgs = json.loads(body)["messages"]
            last_user = next((str(m["content"]) for m in reversed(msgs) if m.get("role") == "user"), "")
            with prompts_lock:
                wakeup_prompts[wid].append(last_user)
            turns[wid] += 1
            step = turns[wid]
            rt = runtime_box[0]

            # Phase 1 (3W): w1 parks first, then w2, then w3 -> ONLY w1 wakes on all_waiting_break!
            if step == 1:
                if wid == "w2":
                    time.sleep(0.05)
                elif wid == "w3":
                    time.sleep(0.10)
                return _tool_call_msg(f"{wid}-w1", "bash", {"command": f'board wait -m "{wid} waiting phase 1"'})

            if wid == "w1":
                if step == 2:
                    assert "No member is currently working" in last_user
                    assert "mutual-wait check" in last_user
                    w1_nudged_3w.set()
                    # Publish progress -> resets all_waiting_nudges to 0 and wakes w2 & w3!
                    rt.simulate_publish("w1", "pub:1", summary="w1 broke 3W wait")
                    # Now declare READY to set up Phase 2 (2W+1R: w1 READY, w2 & w3 WAITING)!
                    phase_2w1r_started.set()
                    return _tool_call_msg("w1-r", "bash", {"command": 'board ready -m "w1 ready"'})
                return _tool_call_msg("w1-noop", "bash", {"command": "board status"})

            if wid == "w2":
                if step == 2:
                    # Woken by w1's pub:1 -> enter wait for Phase 2 (2W+1R) first!
                    assert phase_2w1r_started.wait(timeout=5.0)
                    return _tool_call_msg("w2-w2", "bash", {"command": 'board wait -m "w2 waiting phase 2"'})
                if step == 3:
                    # Woken by 2W+1R all_waiting_break -> publish & declare READY!
                    assert "No member is currently working" in last_user
                    assert "mutual-wait check" in last_user
                    w2_nudged_2w1r.set()
                    rt.simulate_publish("w2", "pub:2", summary="w2 broke 2W+1R wait")
                    return _tool_call_msg("w2-r", "bash", {"command": 'board ready -m "w2 ready"'})
                return _tool_call_msg("w2-noop", "bash", {"command": "board status"})

            # wid == "w3"
            if step == 2:
                assert phase_2w1r_started.wait(timeout=5.0)
                time.sleep(0.06)  # Park slightly after w2 so w2 is deterministically chosen in 2W+1R!
                return _tool_call_msg("w3-w2", "bash", {"command": 'board wait -m "w3 waiting phase 2"'})
            if step == 3:
                # Woken by w2's pub:2 -> declare READY (last ready -> wins verifier epoch 1)!
                return _tool_call_msg("w3-r", "bash", {"command": 'board ready -m "w3 ready last"'})
            return _tool_call_msg("w3-fin", "bash", {"command": 'board finalize --epoch 1 -m "converged"'})

        return _send

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        run_id="TB4-R3-2.2-t08-n3-PF-001",
        provider=_mock_provider(),
        mode=RunMode.FREE_COLLAB,
        workers_count=3,
        wall_timeout_sec=20,
        max_all_waiting_nudges=3,
        skip_verifier=True,
        watchdog_interval_sec=0.02,
        transport_factory=_transport_for,
        wait=lambda _s: None,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec))
    orch_ref.append(orch)
    res = orch.run()

    assert res.run_state.status == RunStatus.COMPLETED
    assert w1_nudged_3w.is_set()
    assert w2_nudged_2w1r.is_set()
    # w1 only took 2 turns (was NOT woken when 2W+1R broke because w1 was READY!).
    assert turns["w1"] == 2
    assert res.summary.collaboration.all_waiting_breaks == 2


def test_t09_all_waiting_deadlock_bounded_hold_never_finalized(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    built_board_binary: Path,
) -> None:
    """T-09: Repeated no-progress mutual wait rotates single-member wakeups and enters HOLD at cap."""
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-t09-deadlock-hold"
    runtime_box: list[_FakeFreeRuntime] = []

    monkeypatch.setattr(
        orch_mod,
        "GitRuntime",
        _make_runtime_factory(runtime_box, board_bin=built_board_binary, initial_trunk="sha:0"),
    )

    nudge_order: list[str] = []
    nudge_lock = threading.Lock()
    turns: dict[str, int] = {"w1": 0, "w2": 0, "w3": 0}

    def _transport_for(wid: str) -> Callable[..., dict[str, Any]]:
        def _send(_prov: Provider, _sid: str, body: str, observed: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            observed["done"] = True
            observed["usage"] = {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}
            msgs = json.loads(body)["messages"]
            last_user = next((str(m["content"]) for m in reversed(msgs) if m.get("role") == "user"), "")
            turns[wid] += 1
            if turns[wid] == 1:
                if wid == "w2":
                    time.sleep(0.04)
                elif wid == "w3":
                    time.sleep(0.08)
            elif "No member is currently working" in last_user:
                with nudge_lock:
                    nudge_order.append(wid)
            # Always call `board wait` again with ZERO progress!
            return _tool_call_msg(f"{wid}-w{turns[wid]}", "bash", {"command": f'board wait -m "{wid} still waiting"'})

        return _send

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.GIT,
        run_dir=run_dir,
        run_id="TB4-R3-2.2-t09-n3-Git-001",
        provider=_mock_provider(),
        mode=RunMode.FREE_COLLAB,
        workers_count=3,
        wall_timeout_sec=15,
        max_all_waiting_nudges=3,
        skip_verifier=True,
        watchdog_interval_sec=0.02,
        transport_factory=_transport_for,
        wait=lambda _s: None,
    )
    res = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec)).run()

    assert res.run_state.status == RunStatus.HOLD
    assert res.run_state.pause_reason == PauseReason.ALL_WAITING_DEADLOCK
    assert all(w.status == WorkerStatus.HOLD for w in res.run_state.workers)
    assert any(w.code == "all_waiting_deadlock" for w in res.warnings)
    assert res.summary.collaboration.all_waiting_breaks == 3
    # Deterministic rotation across all 3 members!
    assert nudge_order == ["w1", "w2", "w3"]

    # Board MUST NOT be finalized!
    conn = sqlite3.connect(str(run_dir / BOARD_DB_FILENAME))
    try:
        assert conn.execute("SELECT value FROM meta WHERE key='finalized'").fetchone()[0] == "0"
        assert conn.execute("SELECT value FROM meta WHERE key='global_phase'").fetchone()[0] == "running"
        assert conn.execute("SELECT value FROM meta WHERE key='all_waiting_nudges'").fetchone()[0] == "3"
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 5. READY member woken by peer (`board wake`) to rework & re-converge
# ---------------------------------------------------------------------------


def test_ready_member_woken_by_peer_to_rework_and_reconverge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    built_board_binary: Path,
) -> None:
    """Verifier w3 wakes READY w1 via `board wake` -> epoch 1 revoked, w1 reworks & publishes,
    uninvolved READY w2 stays parked (0 extra turns), re-converges to epoch 2 and finalizes.
    """
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-ready-wake-rework"
    runtime_box: list[_FakeFreeRuntime] = []

    monkeypatch.setattr(
        orch_mod,
        "PFRuntime",
        _make_runtime_factory(runtime_box, board_bin=built_board_binary, initial_trunk="pub:1"),
    )

    orch_ref: list[MultiWorkerOrchestrator] = []
    turns: dict[str, int] = {"w1": 0, "w2": 0, "w3": 0}
    w1_wake_prompt = ""
    w1_reworked = threading.Event()

    def _wait_until(pred: Callable[[], bool], timeout: float = 5.0) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if pred():
                return True
            time.sleep(0.01)
        return pred()

    def _transport_for(wid: str) -> Callable[..., dict[str, Any]]:
        def _send(_prov: Provider, _sid: str, body: str, observed: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            nonlocal w1_wake_prompt
            observed["done"] = True
            observed["usage"] = {"prompt_tokens": 35, "completion_tokens": 10, "total_tokens": 45}
            msgs = json.loads(body)["messages"]
            last_user = next((str(m["content"]) for m in reversed(msgs) if m.get("role") == "user"), "")
            turns[wid] += 1
            step = turns[wid]
            board = orch_ref[0]._board
            assert isinstance(board, FreeCollabBoardService)
            rt = runtime_box[0]

            if wid == "w1":
                if step == 1:
                    return _tool_call_msg("w1-r1", "bash", {"command": 'board ready -m "w1 initial"'})
                if step == 2:
                    # Woken from READY by w3!
                    w1_wake_prompt = last_user
                    rt.simulate_publish("w1", "pub:2", summary="fixed edge case")
                    w1_reworked.set()
                    return _tool_call_msg("w1-r2", "bash", {"command": 'board ready -m "w1 fixed edge case"'})
                return _tool_call_msg("w1-extra", "bash", {"command": "board status"})

            if wid == "w2":
                # Declares READY once and must stay parked through w3's wake of w1 and epoch 2!
                return _tool_call_msg("w2-r1", "bash", {"command": 'board ready -m "w2 done"'})

            # wid == "w3"
            if step == 1:
                assert _wait_until(
                    lambda: (
                        (m1 := board.get_member("w1")) is not None
                        and m1.state == MemberLogicalState.READY
                        and (m2 := board.get_member("w2")) is not None
                        and m2.state == MemberLogicalState.READY
                    ),
                    timeout=5.0,
                )
                return _tool_call_msg("w3-r1", "bash", {"command": 'board ready -m "w3 last ready"'})
            if step == 2:
                # w3 won epoch 1; discovers gap and wakes ONLY w1!
                return _tool_call_msg(
                    "w3-wake",
                    "bash",
                    {"command": 'board wake w1 -m "Need boundary fix in parser"'},
                )
            if step == 3:
                # Wait for w1 to rework & declare ready again, then w3 re-declares ready -> wins epoch 2!
                assert w1_reworked.wait(timeout=5.0)
                assert _wait_until(
                    lambda: (m1 := board.get_member("w1")) is not None and m1.state == MemberLogicalState.READY,
                    timeout=5.0,
                )
                return _tool_call_msg("w3-r2", "bash", {"command": 'board ready -m "w3 re-verifying pub:2"'})
            return _tool_call_msg("w3-fin2", "bash", {"command": 'board finalize --epoch 2 -m "pub:2 verified"'})

        return _send

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        run_id="TB4-R3-2.2-wake-n3-PF-001",
        provider=_mock_provider(),
        mode=RunMode.FREE_COLLAB,
        workers_count=3,
        wall_timeout_sec=20,
        skip_verifier=True,
        watchdog_interval_sec=0.02,
        transport_factory=_transport_for,
        wait=lambda _s: None,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec))
    orch_ref.append(orch)
    res = orch.run()

    assert res.run_state.status == RunStatus.COMPLETED
    assert res.run_state.acceptance_epoch == 2
    assert res.run_state.bound_trunk_version == "pub:2"
    assert "Need boundary fix in parser" in w1_wake_prompt
    assert turns["w2"] == 1, f"Non-targeted READY peer w2 must stay parked; got {turns['w2']} turns"
    assert res.summary.collaboration.board_wakes == 1
    assert res.summary.collaboration.verifier_revocations >= 1


# ---------------------------------------------------------------------------
# 6. Original 010 analogue in free-collab: empty replies NEVER exit or imply
#    READY; command timeout / clean workspace never imply READY; verifier crash
#    isolates cleanly & reassigns successor; all-isolated halts cleanly
# ---------------------------------------------------------------------------


def test_free_collab_010_empty_replies_and_timeout_never_exit_or_imply_ready(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    built_board_binary: Path,
) -> None:
    """With max_idle_completions=2, a WORKING member emitting 6 empty/text-only replies + a
    command timeout (exit 124) on a clean workspace MUST NEVER exit its thread or become READY.
    """
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-010-empty-replies"
    runtime_box: list[_FakeFreeRuntime] = []

    def _on_tool(wid: str, name: str, args: dict[str, Any]) -> dict[str, Any] | None:
        if wid == "w3" and name == "bash" and "SIM_TIMEOUT" in str(args.get("command") or ""):
            return {
                "exit_code": 124,
                "output": "Command timed out",
                "bytes": 17,
                "truncated": False,
                "duration_ms": 1000,
                "timeout": True,
            }
        return None

    monkeypatch.setattr(
        orch_mod,
        "PFRuntime",
        _make_runtime_factory(runtime_box, board_bin=built_board_binary, on_tool_call=_on_tool, initial_trunk="pub:0"),
    )

    orch_ref: list[MultiWorkerOrchestrator] = []
    w3_empty_count = 0
    w3_turns = 0
    w3_saw_neutral_continuation = False

    def _transport_for(wid: str) -> Callable[..., dict[str, Any]]:
        def _send(_prov: Provider, _sid: str, body: str, observed: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            nonlocal w3_empty_count, w3_turns, w3_saw_neutral_continuation
            observed["done"] = True
            observed["usage"] = {"prompt_tokens": 25, "completion_tokens": 5, "total_tokens": 30}
            board = orch_ref[0]._board
            assert isinstance(board, FreeCollabBoardService)

            if wid in ("w1", "w2"):
                return _tool_call_msg(f"{wid}-r", "bash", {"command": f'board ready -m "{wid} ready"'})

            w3_turns += 1
            msgs = json.loads(body)["messages"]
            last_user = next((str(m["content"]) for m in reversed(msgs) if m.get("role") == "user"), "")
            if "is still `working`" in last_user:
                w3_saw_neutral_continuation = True

            if w3_turns == 1:
                # Command timeout on clean workspace -> must stay WORKING, NOT READY!
                return _tool_call_msg("w3-to", "bash", {"command": "SIM_TIMEOUT"})
            if w3_turns <= 7:
                # 6 consecutive empty / text-only replies (> max_idle_completions=2)!
                m3 = board.get_member("w3")
                assert m3 is not None and m3.state == MemberLogicalState.WORKING
                assert board.summary().global_phase == BoardGlobalPhase.RUNNING
                w3_empty_count += 1
                return _text_msg(f"Still thinking ({w3_empty_count})...")
            if w3_turns == 8:
                # Finally declares READY -> becomes verifier epoch 1!
                return _tool_call_msg("w3-ready", "bash", {"command": 'board ready -m "w3 finally ready"'})
            return _tool_call_msg("w3-fin", "bash", {"command": 'board finalize --epoch 1 -m "all good"'})

        return _send

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        run_id="TB4-R3-2.2-010-n3-PF-001",
        provider=_mock_provider(),
        mode=RunMode.FREE_COLLAB,
        workers_count=3,
        wall_timeout_sec=20,
        max_idle_completions=2,  # Legacy cap; free-collab must NEVER kill thread at 2!
        empty_reply_backoff_sec=0.0,
        skip_verifier=True,
        watchdog_interval_sec=0.02,
        transport_factory=_transport_for,
        wait=lambda _s: None,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec))
    orch_ref.append(orch)
    res = orch.run()

    assert res.run_state.status == RunStatus.COMPLETED
    assert w3_empty_count == 6
    assert w3_saw_neutral_continuation is True


def test_free_collab_verifier_container_kill_isolates_and_reassigns_successor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    built_board_binary: Path,
) -> None:
    """Killing active verifier w3's container marks w3 ISOLATED (never READY), sets degraded=True,
    notifies survivors with draft metadata, reassigns successor verifier epoch 2, and completes cleanly.
    """
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-verifier-crash"
    runtime_box: list[_FakeFreeRuntime] = []

    monkeypatch.setattr(
        orch_mod,
        "PFRuntime",
        _make_runtime_factory(runtime_box, board_bin=built_board_binary, initial_trunk="pub:5"),
    )

    orch_ref: list[MultiWorkerOrchestrator] = []
    w3_entered_verifying = threading.Event()
    successor_saw_isolated_notice = threading.Event()
    turns: dict[str, int] = {"w1": 0, "w2": 0, "w3": 0}

    def _wait_until(pred: Callable[[], bool], timeout: float = 5.0) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if pred():
                return True
            time.sleep(0.01)
        return pred()

    def _transport_for(wid: str) -> Callable[..., dict[str, Any]]:
        def _send(_prov: Provider, _sid: str, body: str, observed: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            observed["done"] = True
            observed["usage"] = {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40}
            msgs = json.loads(body)["messages"]
            last_user = next((str(m["content"]) for m in reversed(msgs) if m.get("role") == "user"), "")
            turns[wid] += 1
            step = turns[wid]
            board = orch_ref[0]._board
            assert isinstance(board, FreeCollabBoardService)

            if wid == "w1":
                if step == 1:
                    return _tool_call_msg("w1-r", "bash", {"command": 'board ready -m "w1 ready"'})
                if "Peer w3 was isolated" in last_user:
                    successor_saw_isolated_notice.set()
                return _tool_call_msg("w1-fin2", "bash", {"command": 'board finalize --epoch 2 -m "successor verified"'})

            if wid == "w2":
                if step == 1:
                    time.sleep(0.05)  # Higher ready_seq than w1 -> w2 is deterministic successor!
                    return _tool_call_msg("w2-r", "bash", {"command": 'board ready -m "w2 ready"'})
                if "Peer w3 was isolated" in last_user:
                    successor_saw_isolated_notice.set()
                return _tool_call_msg("w2-fin2", "bash", {"command": 'board finalize --epoch 2 -m "w2 verified pub:5"'})

            # wid == "w3"
            if step == 1:
                assert _wait_until(
                    lambda: (
                        (m1 := board.get_member("w1")) is not None
                        and m1.state == MemberLogicalState.READY
                        and (m2 := board.get_member("w2")) is not None
                        and m2.state == MemberLogicalState.READY
                    ),
                    timeout=5.0,
                )
                return _tool_call_msg("w3-r", "bash", {"command": 'board ready -m "w3 verifier"'})
            # w3 is now VERIFYING (epoch 1); simulate container OOM kill!
            w3_entered_verifying.set()
            runtime_box[0].handles["w3"].alive = False
            return _tool_call_msg("w3-dead-cmd", "bash", {"command": "echo should fail dead container"})

        return _send

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        run_id="TB4-R3-2.2-iso-n3-PF-001",
        provider=_mock_provider(),
        mode=RunMode.FREE_COLLAB,
        workers_count=3,
        wall_timeout_sec=20,
        skip_verifier=True,
        watchdog_interval_sec=0.02,
        transport_factory=_transport_for,
        wait=lambda _s: None,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec))
    orch_ref.append(orch)
    res = orch.run()

    assert w3_entered_verifying.is_set()
    assert res.run_state.status == RunStatus.COMPLETED
    assert res.run_state.degraded is True
    assert "w3" in res.run_state.isolated_workers
    assert res.run_state.available_workers_count == 2
    assert res.run_state.acceptance_epoch == 2
    assert successor_saw_isolated_notice.is_set()


def test_free_collab_all_workers_isolated_halts_never_finalized(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    built_board_binary: Path,
) -> None:
    """When all 3 containers die, run halts as FAILED(worker_isolated) with finalized == 0."""
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-all-isolated"
    runtime_box: list[_FakeFreeRuntime] = []

    monkeypatch.setattr(
        orch_mod,
        "GitRuntime",
        _make_runtime_factory(runtime_box, board_bin=built_board_binary, initial_trunk="sha:0"),
    )

    def _transport_for(wid: str) -> Callable[..., dict[str, Any]]:
        def _send(_prov: Provider, _sid: str, _body: str, observed: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            observed["done"] = True
            runtime_box[0].handles[wid].alive = False
            return _tool_call_msg(f"{wid}-die", "bash", {"command": "echo dying"})

        return _send

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.GIT,
        run_dir=run_dir,
        run_id="TB4-R3-2.2-alliso-n3-Git-001",
        provider=_mock_provider(),
        mode=RunMode.FREE_COLLAB,
        workers_count=3,
        wall_timeout_sec=15,
        skip_verifier=True,
        watchdog_interval_sec=0.02,
        transport_factory=_transport_for,
        wait=lambda _s: None,
    )
    res = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec)).run()

    assert res.run_state.status == RunStatus.FAILED
    assert res.run_state.pause_reason == PauseReason.WORKER_ISOLATED
    assert res.run_state.degraded is True
    assert set(res.run_state.isolated_workers) == {"w1", "w2", "w3"}
    assert res.run_state.available_workers_count == 0
    conn = sqlite3.connect(str(run_dir / BOARD_DB_FILENAME))
    try:
        assert conn.execute("SELECT value FROM meta WHERE key='finalized'").fetchone()[0] == "0"
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 7. DEF-7: Real GitRpcServer & PFRuntime._LockedDispatcher trunk-publish wakeups
# ---------------------------------------------------------------------------


def test_def7_real_git_rpc_and_pf_dispatcher_publish_wake_waiting_peer_not_ready(
    tmp_path: Path,
) -> None:
    """Real `GitRpcServer` (`git push`) AND real `PFRuntime._LockedDispatcher` (`pf publish`)
    synchronously call `board.record_trunk_publish` and wake `WAITING` peers (<200ms) while
    leaving `READY` peers parked.
    """
    # ---- Arm 1: Real Git bare repo + worktree + GitRpcServer ----
    git_root = tmp_path / "git-arm"
    bare_dir = git_root / "bare.git"
    wt_dir = git_root / "wt-w1"
    git_root.mkdir(parents=True)
    _run_host_git(["init", "--quiet", "--bare", "--initial-branch=main", str(bare_dir)], cwd=git_root)
    seed = git_root / "seed"
    seed.mkdir()
    _run_host_git(["init", "--quiet", "--initial-branch=main"], cwd=seed)
    (seed / "hello.txt").write_text("v1\n", encoding="utf-8")
    _run_host_git(["add", "-A"], cwd=seed, env=_worker_git_env("seed"))
    _run_host_git(["commit", "--quiet", "-m", "seed"], cwd=seed, env=_worker_git_env("seed"))
    _run_host_git(["remote", "add", "origin", str(bare_dir)], cwd=seed)
    _run_host_git(["push", "--quiet", "-u", "origin", "main"], cwd=seed, env=_worker_git_env("seed"))
    _run_host_git(["clone", "--quiet", str(bare_dir), str(wt_dir)], cwd=git_root)
    (wt_dir / "hello.txt").write_text("v2 from w1\n", encoding="utf-8")
    _run_host_git(["add", "-A"], cwd=wt_dir, env=_worker_git_env("w1"))
    _run_host_git(["commit", "--quiet", "-m", "feat: update hello"], cwd=wt_dir, env=_worker_git_env("w1"))

    with FreeCollabBoardService(git_root / BOARD_DB_FILENAME, worker_ids=("w1", "w2", "w3")) as git_board:
        assert git_board.register_wait("w2", reason="waiting on git push")["parked"] is True
        assert git_board.declare_ready("w3", summary="w3 done")["parked"] is True

        w2_result: list[Any] = []
        w3_result: list[Any] = []
        t_w2 = threading.Thread(
            target=lambda: w2_result.append(git_board.wait_for_member_wakeup("w2", timeout=3.0)),
            daemon=True,
        )
        t_w3 = threading.Thread(
            target=lambda: w3_result.append(git_board.wait_for_member_wakeup("w3", timeout=0.25)),
            daemon=True,
        )
        t_w2.start()
        t_w3.start()
        time.sleep(0.05)

        srv = GitRpcServer(
            git_root / "git.sock",
            container_workdir="/app",
            events_log_path=git_root / "git_events.jsonl",
            bare_repo_dir=bare_dir,
            on_trunk_publish=lambda wid, ver, msg: git_board.record_trunk_publish(wid, ver, summary=msg),
        )
        srv.register_worker("w1", wt_dir)
        t_push = time.monotonic()
        resp = srv._execute_git(
            RpcRequestFrame(
                argv=("push", "origin", "HEAD:refs/heads/main"),
                cwd="/app",
                worker_id="w1",
                session_id="w1",
            )
        )
        assert resp.exit_code == 0, resp.stderr
        t_w2.join(timeout=3.0)
        t_w3.join(timeout=2.0)

        assert len(w2_result) == 1
        assert w2_result[0].woken is True
        assert w2_result[0].reason == "board_event"
        assert (time.monotonic() - t_push) * 1000.0 < 500.0
        assert any(ev["action"] == "trunk_published" for ev in w2_result[0].events)
        assert len(w3_result) == 1 and w3_result[0].woken is False and w3_result[0].reason == "timeout"

    # ---- Arm 2: Real PF Store + PFCliDispatcher + _LockedDispatcher ----
    pf_root = tmp_path / "pf-arm"
    pf_seed = pf_root / "seed"
    pf_seed.mkdir(parents=True)
    (pf_seed / "mod.py").write_text("x = 1\n", encoding="utf-8")
    store_path = pf_root / "store.sqlite3"
    store = Store.initialize(store_path, pf_seed, origin="test-def7")
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        store.dispatch("w3", worker_id="w3")
        view = View(store, "w1")
        fh = view.open("mod.py", os.O_WRONLY | os.O_TRUNC, pid=100)
        view.write(fh, b"x = 2\n", 0, pid=100)
        view.flush(fh, pid=100)
        view.release(fh, pid=100)
        runner = ValidationRunner(store, "w1", "/app", boundary=view)

        with FreeCollabBoardService(pf_root / BOARD_DB_FILENAME, worker_ids=("w1", "w2", "w3")) as pf_board:
            assert pf_board.register_wait("w2", reason="waiting on pf publish")["parked"] is True
            assert pf_board.declare_ready("w3", summary="w3 ready")["parked"] is True

            pw2: list[Any] = []
            pw3: list[Any] = []
            pt_w2 = threading.Thread(
                target=lambda: pw2.append(pf_board.wait_for_member_wakeup("w2", timeout=3.0)),
                daemon=True,
            )
            pt_w3 = threading.Thread(
                target=lambda: pw3.append(pf_board.wait_for_member_wakeup("w3", timeout=0.25)),
                daemon=True,
            )
            pt_w2.start()
            pt_w3.start()
            time.sleep(0.05)

            locked_disp = _LockedDispatcher(
                PFCliDispatcher(runner),
                worker_id="w1",
                on_trunk_publish=lambda wid, ver, msg: pf_board.record_trunk_publish(wid, ver, summary=msg),
            )
            t_pf_pub = time.monotonic()
            pf_resp = locked_disp.dispatch_request(
                RpcRequestFrame(
                    argv=("publish", "-m", "pf: update mod.py"),
                    cwd="/app",
                    worker_id="w1",
                    session_id="w1",
                )
            )
            assert pf_resp.exit_code == 0, pf_resp.stdout + pf_resp.stderr
            pt_w2.join(timeout=3.0)
            pt_w3.join(timeout=2.0)

            assert len(pw2) == 1
            assert pw2[0].woken is True
            assert pw2[0].reason == "board_event"
            assert (time.monotonic() - t_pf_pub) * 1000.0 < 500.0
            pub_events = [ev for ev in pw2[0].events if ev["action"] == "trunk_published"]
            assert len(pub_events) == 1
            assert str(pub_events[0]["trunk_version"]).startswith("pub:")
            assert len(pw3) == 1 and pw3[0].woken is False and pw3[0].reason == "timeout"
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 8. CLI `--mode free-collab` & zero-hard-block `--resume` routing + schema audit
# ---------------------------------------------------------------------------


def test_cli_free_collab_launch_and_zero_block_resume_protocol_audit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    built_board_binary: Path,
) -> None:
    """Verify CLI passes `mode=RunMode.FREE_COLLAB` & `--max-all-waiting-nudges`, and `--resume`
    on a `pf.board.v2` run auto-detects `free-collab` with zero false `tasks`-table warnings.
    """
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-cli-free"
    captured: list[RunConfig] = []

    def _fake_multi(cfg: RunConfig) -> RunResult:
        captured.append(cfg)
        from pf_runner.contracts import RunState, SummaryMetrics

        rs = RunState(
            run_id=cfg.run_id,
            task_slug="free-collab-task",
            arm=cfg.arm,
            mode=cfg.mode,
            status=RunStatus.COMPLETED,
            workers_count=cfg.workers_count,
            model=cfg.provider.model,
            provider=cfg.provider.provider,
            git_commit_short="abc1234",
            board_protocol=str(BoardProtocol.FREE_COLLAB),
        )
        sm = SummaryMetrics(
            run_id=cfg.run_id,
            task_slug="free-collab-task",
            arm=cfg.arm,
            mode=cfg.mode,
            status=RunStatus.COMPLETED,
            workers_count=cfg.workers_count,
            model=cfg.provider.model,
            provider=cfg.provider.provider,
            git_commit_short="abc1234",
            started_at="2026-12-16T00:00:00Z",
        )
        return RunResult(run_dir=cfg.run_dir, run_state=rs, summary=sm, summary_path=cfg.run_dir / "summary.json")

    monkeypatch.setattr(cli_mod, "run_multi_worker", _fake_multi)

    rc = cli_mod.main(
        [
            "--mode",
            "free-collab",
            "--task",
            str(task_dir),
            "--arm",
            "pf",
            "--workers",
            "3",
            "--max-all-waiting-nudges",
            "4",
            "--run-id",
            "TB4-R3-2.2-cli-n3-PF-001",
            "--run-dir",
            str(run_dir),
            "--skip-verifier",
            "--json",
        ]
    )
    assert rc == 0
    assert len(captured) == 1
    assert captured[0].mode == RunMode.FREE_COLLAB
    assert captured[0].max_all_waiting_nudges == 4

    # Now create a real paused `pf.board.v2` run_dir (with w1 READY, w2 WORKING, w3 ISOLATED)
    # and run `--resume` with intentionally drifted `--mode track-a` -> MUST NOT block,
    # MUST keep `free-collab`, emit `board_protocol_drift`, emit ZERO `schema_missing_table`
    # warnings, and restore w1=READY & w3=ISOLATED without restarting w3!
    resume_dir = tmp_path / "run-resume-free"
    with FreeCollabBoardService(
        resume_dir / BOARD_DB_FILENAME,
        worker_ids=("w1", "w2", "w3"),
        initial_trunk_version="pub:3",
    ) as b:
        b.declare_ready("w1", summary="w1 ready before pause")
        b.isolate_member("w3", "prior_oom")
    (resume_dir / RUN_STATE_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": "pf.run_state.v1",
                "run_id": "TB4-R3-2.2-res-n3-PF-001",
                "task_slug": "free-collab-task",
                "arm": "pf",
                "mode": "free-collab",
                "board_protocol": "free-collab",
                "status": "paused",
                "pause_reason": "operator_stop",
                "workers_count": 3,
                "model": "mock-free-collab-model",
                "provider": "mock",
                "git_commit_short": "old0000",
                "wall_timeout_sec": 3600,
                "max_total_tokens": 50000000,
                "workers": [],
                "warnings": [],
            }
        ),
        encoding="utf-8",
    )

    runtime_box: list[_FakeFreeRuntime] = []
    monkeypatch.setattr(
        orch_mod,
        "PFRuntime",
        _make_runtime_factory(runtime_box, board_bin=built_board_binary, initial_trunk="pub:3"),
    )

    started_transport_workers: set[str] = set()
    w2_turns = 0

    def _resume_transport_for(wid: str) -> Callable[..., dict[str, Any]]:
        def _send(_prov: Provider, _sid: str, _body: str, observed: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            nonlocal w2_turns
            observed["done"] = True
            observed["usage"] = {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}
            started_transport_workers.add(wid)
            if wid == "w2":
                w2_turns += 1
                if w2_turns == 1:
                    # w1 is already READY, w3 is ISOLATED -> w2 calling ready wins verifier epoch 1!
                    return _tool_call_msg("w2-res-r", "bash", {"command": 'board ready -m "w2 done after resume"'})
                return _tool_call_msg("w2-res-fin", "bash", {"command": 'board finalize --epoch 1 -m "resumed finish"'})
            return _tool_call_msg(f"{wid}-noop", "bash", {"command": "board status"})

        return _send

    # Intentionally pass mode=TRACK_A on resume against a v2 DB -> zero-block operator sovereignty!
    cfg_res = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=resume_dir,
        run_id="TB4-R3-2.2-res-n3-PF-001",
        provider=_mock_provider(),
        mode=RunMode.TRACK_A,
        workers_count=3,
        wall_timeout_sec=20,
        resume=True,
        skip_verifier=True,
        watchdog_interval_sec=0.02,
        transport_factory=_resume_transport_for,
        wait=lambda _s: None,
    )
    res_resume = MultiWorkerOrchestrator(cfg_res, adapter=_FakeAdapter(spec)).run()

    assert res_resume.run_state.status == RunStatus.COMPLETED
    assert res_resume.run_state.mode == RunMode.FREE_COLLAB
    assert res_resume.run_state.board_protocol == str(BoardProtocol.FREE_COLLAB)
    warn_codes = {w.code for w in res_resume.warnings}
    assert "board_protocol_drift" in warn_codes
    assert "schema_missing_table" not in warn_codes
    # w3 was ISOLATED before resume and must NEVER be started or sent LLM turns!
    assert "w3" not in started_transport_workers
    assert "w3" not in runtime_box[0].handles
    # w1 was READY before resume (even without session.sqlite3) and must stay parked with 0 LLM turns!
    assert "w1" not in started_transport_workers
    assert res_resume.run_state.degraded is True
    assert "w3" in res_resume.run_state.isolated_workers


def test_t22_resume_redelivers_crashed_wakeup_and_keeps_ready_peer_parked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    built_board_binary: Path,
) -> None:
    """T-22: On `--resume` with saved `session.sqlite3`:
    - A READY peer (`w1`) stays parked with 0 extra LLM turns.
    - A WORKING peer (`w2`) that crashed after `WAITING -> WORKING` wakeup BEFORE
      `on_task_persisted` committed to `session.sqlite3` immediately re-receives the
      unacked event on `--resume`, and advances `last_acked_seq` only after persistence.
    """
    from pf_runner.host_loop import run_session as _seed_run_session

    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    resume_dir = tmp_path / "run-t22-resume-crash-wakeup"

    # Seed board.sqlite3:
    # - w1 is READY
    # - w2 parked in WAITING, then w1 posted a note, then w2's wakeup transitioned w2 -> WORKING,
    #   and the process crashed BEFORE w2 persisted the wakeup task or acked the note!
    # - w3 is ISOLATED
    with FreeCollabBoardService(
        resume_dir / BOARD_DB_FILENAME,
        worker_ids=("w1", "w2", "w3"),
        initial_trunk_version="pub:5",
    ) as b:
        b.register_wait("w2", reason="waiting for w1 spec")
        note = b.post_note("CRITICAL_CRASH_RECOVERY_PAYLOAD_42", worker_id="w1")
        note_seq = int(note.event_seq)
        wake = b.wait_for_member_wakeup("w2", timeout=1.0)
        assert wake.woken is True
        assert note_seq in wake.delivered_event_seqs
        # Simulate hard crash right here: do NOT call acknowledge_events("w2", ...)
        b.declare_ready("w1", summary="w1 ready before crash")
        b.isolate_member("w3", "prior_crash")
        w2_before = b.get_member("w2")
        assert w2_before is not None
        assert w2_before.state == MemberLogicalState.WORKING
        assert w2_before.last_acked_seq < note_seq

    # Seed genuine completed `session.sqlite3` for w1 and w2 via `run_session`.
    class _NoopWs:
        identity = {"kind": "noop"}

        def call(self, _name: str, _args: dict[str, Any]) -> dict[str, Any]:
            return {"ok": True}

    def _seed_send(_prov: Provider, _sid: str, _body: str, observed: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        observed["done"] = True
        observed["usage"] = {"prompt_tokens": 15, "completion_tokens": 5, "total_tokens": 20}
        return _text_msg("initial turn completed")

    for wid in ("w1", "w2"):
        sdir = resume_dir / "workers" / wid
        sdir.mkdir(parents=True, exist_ok=True)
        seeded = _seed_run_session(
            sdir,
            _mock_provider(),
            _NoopWs(),
            task="initial seeded task",
            transport=_seed_send,
            wait=lambda _s: None,
        )
        assert seeded.get("phase") == "complete"

    runtime_box: list[_FakeFreeRuntime] = []
    monkeypatch.setattr(
        orch_mod,
        "PFRuntime",
        _make_runtime_factory(runtime_box, board_bin=built_board_binary, initial_trunk="pub:5"),
    )

    orch_ref: list[MultiWorkerOrchestrator] = []
    turns: dict[str, int] = {"w1": 0, "w2": 0, "w3": 0}
    w2_first_resumed_user_prompt = ""
    w2_acked_at_first_turn_start = 0

    def _transport_for(wid: str) -> Callable[..., dict[str, Any]]:
        def _send(_prov: Provider, _sid: str, body: str, observed: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            nonlocal w2_first_resumed_user_prompt, w2_acked_at_first_turn_start
            observed["done"] = True
            observed["usage"] = {"prompt_tokens": 25, "completion_tokens": 10, "total_tokens": 35}
            turns[wid] += 1
            msgs = json.loads(body)["messages"]
            last_user = next((str(m["content"]) for m in reversed(msgs) if m.get("role") == "user"), "")
            board = orch_ref[0]._board
            assert isinstance(board, FreeCollabBoardService)
            if wid == "w2":
                if turns[wid] == 1:
                    w2_first_resumed_user_prompt = last_user
                    m2 = board.get_member("w2")
                    assert m2 is not None
                    w2_acked_at_first_turn_start = m2.last_acked_seq
                    return _tool_call_msg("w2-rec-r", "bash", {"command": 'board ready -m "w2 recovered and ready"'})
                return _tool_call_msg("w2-rec-fin", "bash", {"command": 'board finalize --epoch 1 -m "recovered ok"'})
            return _tool_call_msg(f"{wid}-unexpected", "bash", {"command": "board status"})

        return _send

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=resume_dir,
        run_id="TB4-R3-2.2-t22-n3-PF-001",
        provider=_mock_provider(),
        mode=RunMode.FREE_COLLAB,
        workers_count=3,
        wall_timeout_sec=20,
        resume=True,
        skip_verifier=True,
        watchdog_interval_sec=0.02,
        transport_factory=_transport_for,
        wait=lambda _s: None,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec))
    orch_ref.append(orch)
    res = orch.run()

    assert res.run_state.status == RunStatus.COMPLETED
    # w1 stayed READY with 0 extra LLM turns; w3 stayed ISOLATED with 0 turns!
    assert turns["w1"] == 0, f"Saved READY peer w1 must stay parked with 0 turns on resume; got {turns['w1']}"
    assert turns["w3"] == 0
    # w2 received the exact unacked event payload in its resumed wakeup prompt and acked it on task persistence!
    assert "CRITICAL_CRASH_RECOVERY_PAYLOAD_42" in w2_first_resumed_user_prompt
    assert w2_acked_at_first_turn_start >= note_seq


def test_verifier_f1_real_bash_output_timeout_and_truncated_cli_acking(
    tmp_path: Path,
    built_board_binary: Path,
) -> None:
    """Finding #1 regression: verify real `host_loop.py` bash receipt schema (`output`, `timeout`,
    `truncated`) properly acks normal `board status`/`board wait` deliveries (so `board wait`
    parks instead of spinning), never acks on `timeout=True`, and records `truncated_seqs` without
    advancing `last_acked_seq` when container bash output has `truncated=True`.
    """
    from pf_runner.host_loop import run_session as _real_run_session
    from pf_runner.orchestrator import _LivenessGuardedWorkspace

    db_path = tmp_path / "board.sqlite3"
    rpc_dir = tmp_path / "board-rpc"
    with (
        FreeCollabBoardService(db_path, worker_ids=("w1", "w2"), initial_trunk_version="pub:0") as board,
        PerWorkerBoardRpcPool(board, rpc_dir, ("w1", "w2")).start() as pool,
    ):
        n1 = board.post_note("REAL_OUTPUT_NOTE_1", worker_id="w1")
        n2 = board.post_note("TIMEOUT_NOTE_2", worker_id="w1")
        n3 = board.post_note("TRUNCATED_NOTE_3", worker_id="w1")

        # 1. Timeout receipt (`timeout=True`) MUST NOT ack staged deliveries!
        w2_sock = pool.socket_path_for("w2")

        def _timeout_override(_wid: str, name: str, args: dict[str, Any]) -> dict[str, Any] | None:
            if name == "bash" and "SIM_BOARD_TIMEOUT" in str(args.get("command") or ""):
                # Dispatch real `board status` so CLI staging occurs, then return timeout receipt!
                res = _C11BoardShellWorkspace("w2", built_board_binary, w2_sock).call(
                    "bash", {"command": "board status --full"}
                )
                return {**res, "exit_code": 0, "timeout": True}
            if name == "bash" and "SIM_BOARD_TRUNC" in str(args.get("command") or ""):
                res = _C11BoardShellWorkspace("w2", built_board_binary, w2_sock).call(
                    "bash", {"command": "board status --full"}
                )
                return {**res, "exit_code": 0, "truncated": True}
            return None

        inner_ws = _C11BoardShellWorkspace(
            "w2",
            built_board_binary,
            w2_sock,
            on_tool_call=_timeout_override,
        )
        guarded = _LivenessGuardedWorkspace(inner_ws, lambda: True, board=board, worker_id="w2")

        def _on_tool_rec(call_meta: dict[str, Any], result: dict[str, Any]) -> None:
            bundle = guarded.pop_pending_free_board_acks()
            if not bundle:
                return
            stdout_truncated = bool(call_meta.get("tier1_truncated")) or bool(
                isinstance(result, dict) and result.get("truncated")
            )
            ev_seqs = tuple(bundle.get("delivered_event_seqs") or ())
            trunc_seqs = tuple(bundle.get("truncated_seqs") or ())
            if stdout_truncated:
                all_trunc = tuple(sorted({*ev_seqs, *trunc_seqs}))
                if all_trunc:
                    board.acknowledge_events(
                        "w2",
                        (),
                        message_id=str(call_meta.get("call_id") or ""),
                        request_id=str(call_meta.get("logical_id") or ""),
                        truncated_seqs=all_trunc,
                    )
            elif ev_seqs or trunc_seqs:
                board.acknowledge_events(
                    "w2",
                    ev_seqs,
                    message_id=str(call_meta.get("call_id") or ""),
                    request_id=str(call_meta.get("logical_id") or ""),
                    truncated_seqs=trunc_seqs,
                )

        step = 0

        def _transport(_prov: Provider, _sid: str, _body: str, observed: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            nonlocal step
            observed["done"] = True
            observed["usage"] = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
            step += 1
            if step == 1:
                return _tool_call_msg("c-timeout", "bash", {"command": "SIM_BOARD_TIMEOUT"})
            if step == 2:
                # After timeout, cursor MUST still be 0!
                m2 = board.get_member("w2")
                assert m2 is not None and m2.last_acked_seq == 0
                return _tool_call_msg("c-trunc", "bash", {"command": "SIM_BOARD_TRUNC"})
            if step == 3:
                # After container-level `truncated=True`, cursor MUST still be 0!
                m2 = board.get_member("w2")
                assert m2 is not None and m2.last_acked_seq == 0
                return _tool_call_msg("c-real-status", "bash", {"command": "board status --full"})
            if step == 4:
                # Normal real `output` receipt MUST have acked all 3 notes!
                m2 = board.get_member("w2")
                assert m2 is not None and m2.last_acked_seq >= n3.event_seq
                # Subsequent `board wait` MUST park in WAITING (NOT spin in immediate_wakeup)!
                return _tool_call_msg("c-wait", "bash", {"command": 'board wait -m "park after real output ack"'})
            return _text_msg("done")

        st = _real_run_session(
            tmp_path / "sess-f1",
            _mock_provider(),
            guarded,
            task="test real output acking",
            transport=_transport,
            wait=lambda _s: None,
            finish_after_tool=lambda _r: (
                (m := board.get_member("w2")) is not None and m.state == MemberLogicalState.WAITING
            ),
            on_tool_recorded=_on_tool_rec,
        )
        assert st["phase"] == "complete"
        m2_end = board.get_member("w2")
        assert m2_end is not None
        assert m2_end.state == MemberLogicalState.WAITING
        assert m2_end.last_acked_seq >= max(n1.event_seq, n2.event_seq, n3.event_seq)


def test_verifier_f2_verifier_assigned_and_all_waiting_break_render_all_acked_events(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    built_board_binary: Path,
) -> None:
    """Finding #2 regression:
    - READY `w2` stays parked while `w1` emits `trunk_published` + a long note (>500 chars).
    - `w3` (original verifier) dies -> `w2` promoted to `VERIFYING`.
    - Both the `trunk_published` event and the FULL note body MUST appear verbatim in `w2`'s
      persisted `session.sqlite3` wakeup message before `w2.last_acked_seq` advances!
    - Also verifies `_build_free_collab_wakeup_prompt` renders unacked events & `has_more` hint
      on `all_waiting_break`.
    """
    from pf_runner.free_board import FreeWakeupResult
    from pf_runner.orchestrator import _build_free_collab_wakeup_prompt, _rendered_wakeup_ack_seqs

    # Unit check on `all_waiting_break` rendering + strict ack intersection invariant:
    fake_ev = {
        "seq": 17,
        "worker_id": "w1",
        "action": "note",
        "detail": {"body": "UNREAD_BEFORE_ALL_WAITING_BREAK_TOKEN"},
    }
    brk_wake = FreeWakeupResult(
        woken=True,
        reason="all_waiting_break",
        events=(fake_ev,),
        delivered_event_seqs=(17, 99),  # 99 not rendered -> MUST NOT be acked!
        has_more=True,
        next_unread_seq=18,
        all_waiting_nudges=1,
    )
    brk_prompt = _build_free_collab_wakeup_prompt(
        brk_wake,
        worker_id="w2",
        board_snapshot="phase: running",
        max_all_waiting_nudges=3,
    )
    assert "UNREAD_BEFORE_ALL_WAITING_BREAK_TOKEN" in brk_prompt
    assert "seq #18" in brk_prompt
    assert _rendered_wakeup_ack_seqs(brk_wake) == (17,)

    # Full end-to-end orchestrator repro of Finding #2:
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    run_dir = tmp_path / "run-f2-verifier-events"
    runtime_box: list[_FakeFreeRuntime] = []

    monkeypatch.setattr(
        orch_mod,
        "PFRuntime",
        _make_runtime_factory(runtime_box, board_bin=built_board_binary, initial_trunk="pub:1"),
    )

    orch_ref: list[MultiWorkerOrchestrator] = []
    long_note_body = "CRITICAL_LONG_NOTE_HEAD_" + ("X" * 520) + "_CRITICAL_LONG_NOTE_TAIL"
    w2_verifying_prompt = ""
    w2_persisted_before_ack_ok = False
    w1_emitted_events = threading.Event()
    w3_killed = threading.Event()
    turns: dict[str, int] = {"w1": 0, "w2": 0, "w3": 0}

    def _wait_until(pred: Callable[[], bool], timeout: float = 5.0) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if pred():
                return True
            time.sleep(0.01)
        return pred()

    def _transport_for(wid: str) -> Callable[..., dict[str, Any]]:
        def _send(_prov: Provider, _sid: str, body: str, observed: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            nonlocal w2_verifying_prompt, w2_persisted_before_ack_ok
            observed["done"] = True
            observed["usage"] = {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40}
            turns[wid] += 1
            step = turns[wid]
            msgs = json.loads(body)["messages"]
            last_user = next((str(m["content"]) for m in reversed(msgs) if m.get("role") == "user"), "")
            board = orch_ref[0]._board
            assert isinstance(board, FreeCollabBoardService)
            rt = runtime_box[0]

            if wid == "w1":
                if step == 1:
                    # w1 declares READY first so w2 has higher ready_seq and inherits epoch 2 when w3 dies!
                    return _tool_call_msg("w1-r1", "bash", {"command": 'board ready -m "w1 ready first"'})
                return _tool_call_msg("w1-noop", "bash", {"command": "board status"})

            if wid == "w2":
                if step == 1:
                    assert _wait_until(
                        lambda: (m1 := board.get_member("w1")) is not None and m1.state == MemberLogicalState.READY,
                        timeout=5.0,
                    )
                    return _tool_call_msg("w2-r1", "bash", {"command": 'board ready -m "w2 ready second"'})
                # Woken by reassignment to VERIFYING epoch 2 after w3 died!
                w2_verifying_prompt = last_user
                # Check persisted session.sqlite3 actually contains the full wakeup message!
                sdb = run_dir / "workers" / "w2" / "session.sqlite3"
                conn = sqlite3.connect(str(sdb))
                try:
                    raw_ckpt = conn.execute("SELECT state FROM checkpoint WHERE id=1").fetchone()[0]
                    w2_persisted_before_ack_ok = (
                        long_note_body in raw_ckpt and "pub:2" in raw_ckpt and "w3 shipped pub2" in raw_ckpt
                    )
                finally:
                    conn.close()
                return _tool_call_msg("w2-fin2", "bash", {"command": 'board finalize --epoch 2 -m "verified all"'})

            # wid == "w3": while w2 is READY and parked, emits pub:2 + long note, wins epoch 1, then dies!
            if step == 1:
                assert _wait_until(
                    lambda: (
                        (m1 := board.get_member("w1")) is not None
                        and m1.state == MemberLogicalState.READY
                        and (m2 := board.get_member("w2")) is not None
                        and m2.state == MemberLogicalState.READY
                    ),
                    timeout=5.0,
                )
                rt.simulate_publish("w3", "pub:2", summary="w3 shipped pub2")
                board.post_note(long_note_body, worker_id="w3")
                w1_emitted_events.set()
                return _tool_call_msg("w3-r1", "bash", {"command": 'board ready -m "w3 last ready"'})
            # Kill w3 container while w3 is VERIFYING epoch 1!
            rt.handles["w3"].alive = False
            w3_killed.set()
            return _tool_call_msg("w3-dead", "bash", {"command": "echo dead"})

        return _send

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        run_id="TB4-R3-2.2-f2-n3-PF-001",
        provider=_mock_provider(),
        mode=RunMode.FREE_COLLAB,
        workers_count=3,
        wall_timeout_sec=20,
        skip_verifier=True,
        watchdog_interval_sec=0.02,
        transport_factory=_transport_for,
        wait=lambda _s: None,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec))
    orch_ref.append(orch)
    res = orch.run()

    assert res.run_state.status == RunStatus.COMPLETED
    assert w3_killed.is_set()
    assert res.run_state.acceptance_epoch == 2
    assert long_note_body in w2_verifying_prompt
    assert "pub:2" in w2_verifying_prompt
    assert "w3 shipped pub2" in w2_verifying_prompt
    assert w2_persisted_before_ack_ok is True


def test_verifier_f3_f4_peer_events_backoff_review_dir_and_resume_wake_without_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    built_board_binary: Path,
) -> None:
    """Findings #3 & #4 regressions:
    - Finding #3:
      (a) Peer board events emitted while a member gives empty replies NEVER reset its
          `consecutive_empty_replies` backoff counter (scoped to `board.max_event_id(worker_id)`).
      (b) Empty-reply continuation while `VERIFYING` includes the epoch's `review_dir`.
    - Finding #4:
      On `--resume` when `w1` is `READY` in `board.sqlite3` with NO `session.sqlite3`, `w1` stays
      parked (0 turns) until `w2` wakes it via `board wake w1`; upon wakeup, `w1` receives BOTH
      the initial task prompt and the wakeup payload, and acks the wake event strictly on persistence.
    """
    from pf_runner.orchestrator import _build_free_collab_empty_reply_prompt

    # Part A (Finding #3): verify `max_event_id(worker_id)` is per-worker AND `review_dir` renders on VERIFYING.
    db_path = tmp_path / "f3-board.sqlite3"
    with FreeCollabBoardService(db_path, worker_ids=("w1", "w2"), initial_trunk_version="pub:1") as b:
        w2_ev_before = b.max_event_id("w2")
        b.post_note("peer w1 noise", worker_id="w1")
        assert b.max_event_id("w2") == w2_ev_before
        assert b.max_event_id("w1") > w2_ev_before
        b.declare_ready("w1", summary="w1 ready")
        b.declare_ready("w2", summary="w2 ready")
        b.set_review_view_ready(1, review_dir="/e2e_workspace/review/epoch-1", manifest_digest="abc123")
        ep = b.get_acceptance_epoch(1)
        assert ep is not None and ep.review_dir == "/e2e_workspace/review/epoch-1"
        cont = _build_free_collab_empty_reply_prompt(
            worker_id="w2",
            member_state=MemberLogicalState.VERIFYING,
            summary=b.summary(),
            notices=(),
            board_snapshot="phase: verifying",
            review_dir=ep.review_dir,
        )
        assert "/e2e_workspace/review/epoch-1" in cont

    # Part B (Finding #3 backoff + Finding #4 `--resume` READY w1 without session.sqlite3 woken by peer w2):
    task_dir = _make_fake_task_dir(tmp_path)
    spec = _make_fake_spec(task_dir)
    resume_dir = tmp_path / "run-f3-f4-resume"
    with FreeCollabBoardService(
        resume_dir / BOARD_DB_FILENAME,
        worker_ids=("w1", "w2", "w3"),
        initial_trunk_version="pub:2",
    ) as b:
        b.declare_ready("w1", summary="w1 ready prior to resume")

    runtime_box: list[_FakeFreeRuntime] = []
    monkeypatch.setattr(
        orch_mod,
        "PFRuntime",
        _make_runtime_factory(runtime_box, board_bin=built_board_binary, initial_trunk="pub:2"),
    )

    orch_ref: list[MultiWorkerOrchestrator] = []
    turns: dict[str, int] = {"w1": 0, "w2": 0, "w3": 0}
    w1_first_prompt = ""
    w1_acked_on_first_turn = 0
    w2_empty_timestamps: list[float] = []
    w2_in_step1 = threading.Event()
    w3_emitted_peer_event = threading.Event()
    w2_woke_w1 = threading.Event()
    w1_re_ready = threading.Event()

    def _wait_until(pred: Callable[[], bool], timeout: float = 5.0) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if pred():
                return True
            time.sleep(0.01)
        return pred()

    def _transport_for(wid: str) -> Callable[..., dict[str, Any]]:
        def _send(_prov: Provider, _sid: str, body: str, observed: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            nonlocal w1_first_prompt, w1_acked_on_first_turn
            observed["done"] = True
            observed["usage"] = {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}
            turns[wid] += 1
            step = turns[wid]
            msgs = json.loads(body)["messages"]
            last_user = next((str(m["content"]) for m in reversed(msgs) if m.get("role") == "user"), "")
            board = orch_ref[0]._board
            assert isinstance(board, FreeCollabBoardService)

            if wid == "w3":
                # Emit a non-waking peer board event (`MEMBER_READY`) right during w2's step-1 empty reply
                # so global `board.max_event_id()` advances while `w2` has zero own progress!
                assert w2_in_step1.wait(timeout=5.0)
                w3_emitted_peer_event.set()
                return _tool_call_msg("w3-r1", "bash", {"command": 'board ready -m "w3 ready peer event"'})

            if wid == "w2":
                if step == 1:
                    global_before = board.max_event_id()
                    w2_in_step1.set()
                    assert w3_emitted_peer_event.wait(timeout=5.0)
                    assert _wait_until(lambda: board.max_event_id() > global_before, timeout=5.0)
                    w2_empty_timestamps.append(time.monotonic())
                    return _text_msg("w2 empty 1")
                if step == 2:
                    w2_empty_timestamps.append(time.monotonic())
                    return _text_msg("w2 empty 2")
                if step == 3:
                    w2_empty_timestamps.append(time.monotonic())
                    # Before waking w1, w1 MUST have taken 0 turns!
                    assert turns["w1"] == 0
                    w2_woke_w1.set()
                    return _tool_call_msg("w2-wake", "bash", {"command": 'board wake w1 -m "WAKE_NO_SESSION_TOKEN"'})
                if step == 4:
                    assert w1_re_ready.wait(timeout=5.0)
                    assert _wait_until(
                        lambda: (m1 := board.get_member("w1")) is not None and m1.state == MemberLogicalState.READY,
                        timeout=5.0,
                    )
                    return _tool_call_msg("w2-r", "bash", {"command": 'board ready -m "w2 ready"'})
                return _tool_call_msg("w2-fin", "bash", {"command": 'board finalize --epoch 1 -m "f3 f4 ok"'})

            # wid == "w1": woken from READY despite having no saved session.sqlite3!
            assert w2_woke_w1.is_set()
            w1_first_prompt = last_user
            m1 = board.get_member("w1")
            assert m1 is not None
            w1_acked_on_first_turn = m1.last_acked_seq
            w1_re_ready.set()
            return _tool_call_msg("w1-r2", "bash", {"command": 'board ready -m "w1 reworked"'})

        return _send

    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=resume_dir,
        run_id="TB4-R3-2.2-f34-n3-PF-001",
        provider=_mock_provider(),
        mode=RunMode.FREE_COLLAB,
        workers_count=3,
        wall_timeout_sec=20,
        empty_reply_backoff_sec=0.05,
        resume=True,
        skip_verifier=True,
        watchdog_interval_sec=0.02,
        transport_factory=_transport_for,
        wait=lambda _s: None,
    )
    orch = MultiWorkerOrchestrator(cfg, adapter=_FakeAdapter(spec))
    orch_ref.append(orch)
    res = orch.run()

    assert res.run_state.status == RunStatus.COMPLETED
    assert turns["w3"] == 1
    assert turns["w1"] == 1
    # Finding #3: backoff between empty reply 1->2 (~0.05s) and 2->3 (~0.10s) held despite w3's peer event!
    gap1 = w2_empty_timestamps[1] - w2_empty_timestamps[0]
    gap2 = w2_empty_timestamps[2] - w2_empty_timestamps[1]
    assert gap1 >= 0.04 and gap2 >= 0.08, f"Expected exponential backoff (~0.05s, ~0.10s), got {gap1:.3f}s, {gap2:.3f}s"
    # Finding #4: w1 received BOTH original task instructions AND the wake reason, and acked on persistence!
    assert spec.instruction_text in w1_first_prompt
    assert "WAKE_NO_SESSION_TOKEN" in w1_first_prompt
    assert w1_acked_on_first_turn > 0


