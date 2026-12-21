"""TB4-R3-7.1 comprehensive test suite: unified per-step timing, budget persistence, and timeout closure.

Covers R01, R02, and R03 across `{N=1, N=3} × {Git, PF}` using a deterministic controllable
monotonic clock (`FakeClock`) with zero paid LLM calls:
1. Layer 1 (Unit & Primitive Contracts):
   - Harbor timeout resolution (`step.agent.timeout_sec` > `task.agent.timeout_sec`, plus locked
     `Multi-step-SWE/tasks/libstorage-gopath-to-go1.25` verification with read-only `timer.sh`).
   - Request & tool timeout capping (`cap_tool_timeout` with 1 ms precision, zero `max(1.0, ...)`
     floor, `LocalToolWorkspace` pre-start abort, `cap_provider_timeouts`, and `run_session`
     pre-dispatch + post-return deadline recheck).
   - `close_pending_step_tools` clean flushing of interrupted tool calls across step boundaries.
   - `evaluate_harbor_step_progression` matching `harbor-framework/harbor@3e5af0b`
     (`AgentTimeoutError` -> `should_grade=True, has_valid_reward=True`, `min_reward` gate,
     verifier-crash stop, and step advancement).
   - `StepBudgetTracker` idempotent segment settlement, HOLD downtime exclusion, and hard-crash
     recovery (`step_budget_crash_gap_detected` warning + `[0, max_unaccounted_ms]` window).
   - `StepClosureArbiter` + `FreeCollabBoardService.finalize` single-commit concurrency arbitration
     + `InFlightWriteTracker.wait_until_drained`.
2. Layer 2 (Full 4-Arm `{N=1, N=3} × {Git, PF}` Controlled-Clock Matrix):
   - R01a: 1 ms synthetic step timeout stops ALL 4 arms cleanly (reproducing & fixing the review
     finding), seals N=1 workspace or N=3 last confirmed trunk (no auto-finalize, no auto-ready,
     no private drafts merged), grades officially, and advances to Step 2 with fresh budget.
   - R01b: Adjacent 2s and 5s steps + 20s slow verifier across ALL 4 arms (verifying exact step
     elapsed time, zero verifier bleed into Step 1 / Step 2 / operator budget, and `min_reward`
     early-stop after `STEP_TIMEOUT`).
   - R02: Operator HOLD (10s downtime) + segment wall-timeout cut + hard-crash unsettled segment
     + `--resume` across ALL 4 arms (HOLD downtime excluded, budget NOT re-granted, crash gap
     flagged warn-only, remaining budget honored to the ms, Step 2 gets full fresh budget).
   - R01c: Three members simultaneously `WAITING` in N=3 (`{Git, PF}`) — team clock counts ONCE
     (not 3x), waiting counts toward step budget, all 3 wake on `STEP_TIMEOUT` without faking
     `finalize`/`ready`, and chain advances cleanly to Step 2.
   - R03: Concurrent `board finalize` vs `STEP_TIMEOUT` race in N=3 (`{Git, PF}`) — both winner
     orderings verified (`STEP_TIMEOUT` wins -> `finalize` rejected `step_already_closed`;
     `FINALIZED` wins -> late timeout cannot overwrite finalized closure).
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import pf_runner.orchestrator as orch_mod
from pf_plugins.harbor.results import VerificationResult
from pf_plugins.harbor.spec import load_task_spec
from pf_runner.board import FreeCollabBoardService
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    STEPS_DIRNAME,
    Arm,
    PauseReason,
    RunMode,
    RunStatus,
)
from pf_runner.free_board import FreeBoardError
from pf_runner.host_archive import archive
from pf_runner.host_loop import (
    LocalToolWorkspace,
    ToolCancelled,
    close_pending_step_tools,
    run_session,
)
from pf_runner.host_provider import GoUsageLimitError, Provider, RequestCancelled
from pf_runner.orchestrator import MultiWorkerOrchestrator, RunConfig
from pf_runner.run_lock import ChainStateStore
from pf_runner.single_agent import SingleAgentConfig, _SingleAgentRunner
from pf_runner.step_budget import (
    BudgetExpiryKind,
    StepBudgetTracker,
    cap_provider_timeouts,
    cap_tool_timeout,
    resolve_step_agent_timeout,
)
from pf_runner.step_lifecycle import (
    StepClosureArbiter,
    StepClosureKind,
    evaluate_harbor_step_progression,
)
from pf_runner.trunk_gate import InFlightWriteTracker
from tests.test_tb4_r3_4_5_multistep_progression import (
    _dummy_provider,
    _final_text_msg,
    _HostOnlyGitRuntime,
    _HostOnlyPFRuntime,
    _install_fake_pf_mounted_session,
    _make_host_only_bin_dir,
    _patch_host_only_image_inspect,
    _seed_tree,
    _SyntheticMultiStepAdapter,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MULTISTEP_BENCH_ROOT = REPO_ROOT.parent / "Multi-step-SWE"


def _tool_call_msg(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        ],
    }


class FakeClock:
    """Thread-safe deterministic monotonic + UTC clock for zero-flake timeout tests."""

    def __init__(self, start_mono: float = 1000.0) -> None:
        self._lock = threading.Lock()
        self._mono = float(start_mono)
        self._base_utc = datetime(2026, 12, 19, 12, 0, 0, tzinfo=UTC)
        self._start_mono = float(start_mono)

    def monotonic(self) -> float:
        with self._lock:
            return self._mono

    def advance(self, seconds: float) -> float:
        with self._lock:
            self._mono += max(0.0, float(seconds))
            return self._mono

    def utc_now_iso(self) -> str:
        with self._lock:
            dt = self._base_utc + timedelta(seconds=(self._mono - self._start_mono))
            return dt.isoformat().replace("+00:00", "Z")


def _create_timed_2step_task(
    root: Path,
    *,
    slug: str = "synth-2step-timed",
    step1_timeout_sec: float | None = 2.0,
    step2_timeout_sec: float | None = 5.0,
    task_timeout_sec: float | None = 60.0,
    step1_min_reward: float | None = None,
) -> Path:
    task_dir = root / slug
    env_dir = task_dir / "environment"
    env_dir.mkdir(parents=True, exist_ok=True)
    (env_dir / "Dockerfile").write_text("FROM scratch\nWORKDIR /app\n", encoding="utf-8")

    lines = [
        'schema_version = "1.4"',
        'multi_step_reward_strategy = "mean"',
        'artifacts = [{ source = "/app" }]',
        "",
        "[task]",
        f'name = "{slug}"',
        'version = "1.0.0"',
        "",
        "[environment]",
        'workdir = "/app"',
        "build_timeout_sec = 60.0",
        "",
        "[verifier]",
        'environment_mode = "separate"',
        "timeout_sec = 60.0",
    ]
    if task_timeout_sec is not None:
        lines.extend(["", "[agent]", f"timeout_sec = {task_timeout_sec}"])

    lines.extend(["", "[[steps]]", 'name = "01-alpha"'])
    if step1_min_reward is not None:
        lines.append(f"min_reward = {step1_min_reward}")
    if step1_timeout_sec is not None:
        lines.extend(["[steps.agent]", f"timeout_sec = {step1_timeout_sec}"])
    lines.extend(["[steps.verifier]", "timeout_sec = 60.0"])

    lines.extend(["", "[[steps]]", 'name = "02-beta"'])
    if step2_timeout_sec is not None:
        lines.extend(["[steps.agent]", f"timeout_sec = {step2_timeout_sec}"])
    lines.extend(["[steps.verifier]", "timeout_sec = 60.0"])

    (task_dir / "task.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")

    s1 = task_dir / "steps" / "01-alpha"
    s2 = task_dir / "steps" / "02-beta"
    (s1 / "tests").mkdir(parents=True, exist_ok=True)
    (s2 / "tests").mkdir(parents=True, exist_ok=True)
    (s1 / "instruction.md").write_text(
        "# Step 1 (STEP1_MARKER)\nWrite `step1.txt` with content `s1-done`.\n",
        encoding="utf-8",
    )
    (s2 / "instruction.md").write_text(
        "# Step 2 (STEP2_MARKER)\nWrite `step2.txt` with content `s2-done`.\n",
        encoding="utf-8",
    )
    (s1 / "tests" / "test.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (s2 / "tests" / "test.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    return task_dir


def _step_from_body(body: str) -> int:
    if "STEP2_MARKER" in body:
        return 2
    return 1


def _n3_publish_cmd(arm: Arm, rel: str, content: str, msg: str) -> str:
    if arm == Arm.GIT:
        return f"printf '{content}\\n' > {rel} && git add {rel} && git commit -m '{msg}' && git push origin HEAD:main"
    return f"pf_test_write {rel} {content}"


def _n3_draft_only_cmd(rel: str, content: str) -> str:
    return f"printf '{content}\\n' > {rel}"


# ===========================================================================
# LAYER 1 — Unit & Primitive Contracts
# ===========================================================================


def test_l1_harbor_timeout_resolution_and_locked_benchmark_spec(tmp_path: Path) -> None:
    """Step agent_timeout_sec overrides task-level; missing step timeout falls back to task-level."""
    task_dir = _create_timed_2step_task(
        tmp_path,
        step1_timeout_sec=0.001,
        step2_timeout_sec=None,
        task_timeout_sec=42.5,
    )
    spec = load_task_spec(task_dir)
    assert spec.multi_step is not None
    r1 = resolve_step_agent_timeout(spec, step=spec.multi_step.steps[0])
    r2 = resolve_step_agent_timeout(spec, step=spec.multi_step.steps[1])
    assert r1.timeout_sec == pytest.approx(0.001)
    assert r1.source == "step.agent.timeout_sec"
    assert r2.timeout_sec == pytest.approx(42.5)
    assert r2.source == "task.agent.timeout_sec"

    # Duck-typed unset spec resolves to None cleanly.
    unset_res = resolve_step_agent_timeout(SimpleNamespace(agent=SimpleNamespace(timeout_sec=None)))
    assert unset_res.timeout_sec is None
    assert unset_res.source == "unset"

    # Locked Multi-step-SWE task (read-only) resolves 7200s on all 8 steps without touching timer.sh.
    libstorage_dir = MULTISTEP_BENCH_ROOT / "tasks" / "libstorage-gopath-to-go1.25"
    if libstorage_dir.is_dir():
        ls_spec = load_task_spec(libstorage_dir)
        assert ls_spec.multi_step is not None
        assert len(ls_spec.multi_step.steps) == 8
        for st in ls_spec.multi_step.steps:
            res = resolve_step_agent_timeout(ls_spec, step=st)
            assert res.timeout_sec == 7200.0
            assert res.source == "step.agent.timeout_sec"


def test_l1_timeout_capping_pre_and_post_model_recheck_and_tool_flush(tmp_path: Path) -> None:
    """Verify 1 ms cap precision, pre/post transport deadline checks, and pending tool flushing."""
    # Tool cap removes the old max(1.0, ...) floor and aborts at <= 0.
    assert cap_tool_timeout(120.0, 0.001) == pytest.approx(0.001)
    assert cap_tool_timeout(120.0, 0.25) == pytest.approx(0.25)
    assert cap_tool_timeout(10.0, 60.0) == pytest.approx(10.0)
    assert cap_tool_timeout(120.0, 0.0) is None
    assert cap_tool_timeout(120.0, -5.0) is None

    # LocalToolWorkspace raises ToolCancelled before launching when deadline already passed.
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    clk = FakeClock(500.0)
    ws = LocalToolWorkspace(ws_dir, trace_enabled=False)
    ws.configure_cancellation(wall_deadline=500.0, clock=clk.monotonic)
    with pytest.raises(ToolCancelled):
        ws.call("bash", {"command": "echo should-not-run"})

    # Provider timeout capping returns capped copy without mutating original.
    orig_prov = _dummy_provider()
    capped_prov = cap_provider_timeouts(orig_prov, 0.05)
    assert capped_prov.connect_timeout_seconds == pytest.approx(0.05)
    assert capped_prov.timeout_seconds == pytest.approx(0.05)
    assert capped_prov.max_request_seconds == pytest.approx(0.05)
    assert orig_prov.max_request_seconds > 1.0

    # run_session: transport sees capped provider AND post-return recheck catches expiry even on final text!
    observed_timeouts: list[tuple[float, float, float]] = []

    def _advancing_transport(
        prov: Provider,
        _sid: str,
        _body: str,
        obs: dict[str, Any],
        *,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        _ = should_cancel
        observed_timeouts.append(
            (prov.connect_timeout_seconds, prov.timeout_seconds, prov.max_request_seconds)
        )
        # Advance clock past the 0.001s deadline DURING the model request, then return a final answer.
        clk.advance(0.005)
        obs.update(done=True, finish="stop", model=prov.model, usage={"input_tokens": 10, "output_tokens": 5})
        return _final_text_msg("trying to slip through after 1ms deadline")

    sess_dir = tmp_path / "sess-post-recheck"
    st = run_session(
        sess_dir,
        orig_prov,
        LocalToolWorkspace(ws_dir, trace_enabled=False),
        task="step 1 task",
        transport=_advancing_transport,
        wait=lambda _s: None,
        wall_timeout_sec=0.001,
        pause_reason_fn=lambda: str(PauseReason.STEP_TIMEOUT),
        clock=clk.monotonic,
    )
    assert observed_timeouts == [(pytest.approx(0.001), pytest.approx(0.001), pytest.approx(0.001))]
    assert st["pause"] == str(PauseReason.STEP_TIMEOUT)
    assert st["phase"] == "paused"

    # close_pending_step_tools flushes interrupted tool calls so Step k+1 starts cleanly.
    sess_tool = tmp_path / "sess-tool-flush"
    cancel_ev = threading.Event()
    ws2 = LocalToolWorkspace(ws_dir, trace_enabled=False)
    ws2.configure_cancellation(cancel_event=cancel_ev, clock=clk.monotonic)

    def _tool_then_cancel(
        prov: Provider,
        _sid: str,
        _body: str,
        obs: dict[str, Any],
        *,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        _ = should_cancel
        cancel_ev.set()
        obs.update(done=True, finish="tool_calls", model=prov.model, usage={"input_tokens": 10, "output_tokens": 5})
        return _tool_call_msg("call_dangling_1", "bash", {"command": "echo hi"})

    st_t = run_session(
        sess_tool,
        orig_prov,
        ws2,
        task="step 1 with dangling tool",
        transport=_tool_then_cancel,
        wait=lambda _s: None,
        pause_requested=lambda: False,
        clock=clk.monotonic,
    )
    assert st_t["phase"] == "paused"
    assert st_t["queue"]
    closed = close_pending_step_tools(sess_tool, reason="step_timeout", step_index=1)
    assert closed == 1
    with archive(sess_tool) as db:
        row = db.execute("SELECT state FROM checkpoint WHERE id=1").fetchone()
        assert row is not None
        saved = json.loads(str(row[0]))
    assert saved["active_tool"] is None
    assert saved["queue"] == []
    assert saved["phase"] == "complete"
    assert saved["pause"] is None
    assert saved["messages"][-1]["role"] == "tool"
    assert saved["messages"][-1]["tool_call_id"] == "call_dangling_1"


def test_l1_harbor_progression_and_budget_crash_recovery(tmp_path: Path) -> None:
    """Verify official Harbor progression decisions and StepBudgetTracker crash-gap persistence."""
    # Official Harbor progression rules (harbor-framework/harbor@3e5af0b).
    d_adv = evaluate_harbor_step_progression(
        closure_kind=StepClosureKind.STEP_TIMEOUT,
        step_index=1,
        step_name="01-alpha",
        min_reward=None,
        skip_verifier=False,
        verified=True,
        reward=0.5,
        has_next_step=True,
    )
    assert d_adv.step_status == "step_timeout"
    assert d_adv.step_timeout_reached is True
    assert d_adv.cap_reached is False
    assert d_adv.should_advance is True

    d_min_fail = evaluate_harbor_step_progression(
        closure_kind=StepClosureKind.STEP_TIMEOUT,
        step_index=1,
        step_name="01-alpha",
        min_reward=1.0,
        skip_verifier=False,
        verified=True,
        reward=0.5,
        has_next_step=True,
    )
    assert d_min_fail.step_status == "min_reward_failed"
    assert d_min_fail.step_timeout_reached is True
    assert d_min_fail.min_reward_failed is True
    assert d_min_fail.should_advance is False

    d_unver = evaluate_harbor_step_progression(
        closure_kind=StepClosureKind.STEP_TIMEOUT,
        step_index=1,
        step_name="01-alpha",
        min_reward=None,
        skip_verifier=False,
        verified=False,
        reward=None,
        has_next_step=True,
    )
    assert d_unver.should_advance is False
    assert d_unver.stop_reason == "step_timeout_unverified:01-alpha"

    d_cap = evaluate_harbor_step_progression(
        closure_kind=StepClosureKind.SEGMENT_WALL_TIMEOUT,
        step_index=1,
        step_name="01-alpha",
        min_reward=None,
        skip_verifier=False,
        verified=True,
        reward=1.0,
        has_next_step=True,
    )
    assert d_cap.step_status == "cap_reached"
    assert d_cap.cap_reached is True
    assert d_cap.step_timeout_reached is False
    assert d_cap.should_advance is False

    # StepBudgetTracker: segment settle idempotency + crash recovery uncertainty window.
    clk = FakeClock(100.0)
    run_dir = tmp_path / "run-budget"
    cs = ChainStateStore(run_dir, total_steps=2, selected_steps=2, resume=False)
    b1 = StepBudgetTracker(
        step_index=1,
        step_name="01-alpha",
        step_timeout_sec=5.0,
        segment_wall_timeout_sec=10.0,
        chain_state=cs,
        segment_id="seg-1",
        clock=clk.monotonic,
        utc_now_fn=clk.utc_now_iso,
    )
    b1.begin_segment()
    clk.advance(1.2)
    b1.heartbeat(persist=True)
    # Simulate hard crash: DO NOT call b1.settle_segment(), advance clock 4.8s before restart.
    clk.advance(4.8)

    cs_resume = ChainStateStore(run_dir, total_steps=2, selected_steps=2, resume=True)
    b2 = StepBudgetTracker(
        step_index=1,
        step_name="01-alpha",
        step_timeout_sec=5.0,
        segment_wall_timeout_sec=10.0,
        chain_state=cs_resume,
        segment_id="seg-2",
        clock=clk.monotonic,
        utc_now_fn=clk.utc_now_iso,
    )
    assert [w.code for w in b2.warnings] == ["step_budget_crash_gap_detected"]
    assert b2.consumed_ms() == 1200
    assert b2.step_remaining_sec() == pytest.approx(3.8)
    snap = b2.snapshot()
    assert snap["has_crash_uncertainty"] is True
    assert snap["unrecovered_crash_ms_min"] == 0
    assert snap["unrecovered_crash_ms_max"] == 4800
    assert len(snap["crash_uncertainty_windows"]) == 1

    b2.begin_segment()
    clk.advance(3.8)
    assert b2.check_deadline() == BudgetExpiryKind.STEP_TIMEOUT
    d1, total1 = b2.settle_segment(stop_reason="step_timeout")
    d2, total2 = b2.settle_segment(stop_reason="step_timeout")
    assert (d1, total1) == (3800, 5000)
    assert (d2, total2) == (0, 5000)


def test_l1_single_commit_closure_arbiter_and_write_drain(tmp_path: Path) -> None:
    """Verify atomic single-commit arbitration with FreeCollabBoardService.finalize and write drain."""
    # Case A: STEP_TIMEOUT commits first -> racing board finalize rejected cleanly.
    arb_a = StepClosureArbiter(step_index=1, step_name="01-alpha")
    board_a = FreeCollabBoardService(
        tmp_path / "board_a.sqlite3",
        worker_ids=("w1", "w2", "w3"),
        run_id="r-arb-a",
        get_trunk_version_fn=lambda: "pub:1",
    )
    try:
        board_a.configure_runtime_hooks(
            before_finalize_commit_fn=lambda meta: (
                (True, "")
                if arb_a.try_commit(
                    StepClosureKind.FINALIZED,
                    trunk_version=str(meta.get("trunk_version") or ""),
                    acceptance_epoch=meta.get("acceptance_epoch"),
                    finalized_by=meta.get("worker_id"),
                )[0]
                else (False, arb_a.decision.reason if arb_a.decision else "closed")
            ),
            require_review_ready=False,
        )
        board_a.declare_ready("w1", summary="r1")
        board_a.declare_ready("w2", summary="r2")
        r3 = board_a.declare_ready("w3", summary="r3")
        epoch = int(r3["acceptance_epoch"])

        won_to, dec_to = arb_a.try_commit(StepClosureKind.STEP_TIMEOUT, reason="step_timeout")
        assert won_to is True
        assert dec_to.kind == StepClosureKind.STEP_TIMEOUT

        with pytest.raises(FreeBoardError) as exc_info:
            board_a.finalize("w3", expected_epoch=epoch, summary="too late")
        assert exc_info.value.code == "step_already_closed"
        assert board_a.is_finalized() is False
    finally:
        board_a.close()

    # Case B: FINALIZED commits first -> racing STEP_TIMEOUT loses and cannot overwrite.
    arb_b = StepClosureArbiter(step_index=1, step_name="01-alpha")
    board_b = FreeCollabBoardService(
        tmp_path / "board_b.sqlite3",
        worker_ids=("w1", "w2", "w3"),
        run_id="r-arb-b",
        get_trunk_version_fn=lambda: "pub:2",
    )
    try:
        board_b.configure_runtime_hooks(
            before_finalize_commit_fn=lambda meta: (
                (True, "")
                if arb_b.try_commit(
                    StepClosureKind.FINALIZED,
                    trunk_version=str(meta.get("trunk_version") or ""),
                    acceptance_epoch=meta.get("acceptance_epoch"),
                    finalized_by=meta.get("worker_id"),
                )[0]
                else (False, arb_b.decision.reason if arb_b.decision else "closed")
            ),
            require_review_ready=False,
        )
        board_b.declare_ready("w1", summary="r1")
        board_b.declare_ready("w2", summary="r2")
        r3b = board_b.declare_ready("w3", summary="r3")
        epoch_b = int(r3b["acceptance_epoch"])

        board_b.finalize("w3", expected_epoch=epoch_b, summary="on time")
        assert board_b.is_finalized() is True
        won_late, dec_win = arb_b.try_commit(StepClosureKind.STEP_TIMEOUT, reason="step_timeout")
        assert won_late is False
        assert dec_win.kind == StepClosureKind.FINALIZED
    finally:
        board_b.close()

    # InFlightWriteTracker: freeze rejects new writes while wait_until_drained waits for admitted write.
    tracker = InFlightWriteTracker()
    op_id, rej = tracker.begin_write("w1", "publish")
    assert op_id is not None and rej == ""
    tracker.freeze("step_timeout")
    op2, rej2 = tracker.begin_write("w2", "publish")
    assert op2 is None and rej2 == "step_timeout"

    drained_box: list[bool] = []

    def _release_soon() -> None:
        time.sleep(0.05)
        tracker.end_write(op_id)

    t_rel = threading.Thread(target=_release_soon, daemon=True)
    t_rel.start()
    drained_box.append(tracker.wait_until_drained(timeout_sec=2.0))
    t_rel.join(timeout=2.0)
    assert drained_box == [True]


# ===========================================================================
# LAYER 2 — Full 4-Arm `{N=1, N=3} × {Git, PF}` Controlled-Clock Matrix
# ===========================================================================


def _patch_host_only_runtimes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    bin_dir = _make_host_only_bin_dir(tmp_path / "host-bin")
    _patch_host_only_image_inspect(monkeypatch)
    _install_fake_pf_mounted_session(monkeypatch)
    monkeypatch.setattr(orch_mod, "GitRuntime", _HostOnlyGitRuntime)
    monkeypatch.setattr(orch_mod, "PFRuntime", _HostOnlyPFRuntime)
    return bin_dir


@pytest.mark.parametrize("workers_count", [1, 3])
@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_l2_r01_1ms_step_timeout_stops_all_four_arms_and_advances(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workers_count: int,
    arm: Arm,
) -> None:
    """R01a: 1 ms synthetic step timeout stops all 4 groups, grades Step 1, and gives Step 2 full budget."""
    bin_dir = _patch_host_only_runtimes(monkeypatch, tmp_path)
    seed_dir = tmp_path / "seed"
    _seed_tree(seed_dir, {"README.md": "seed\n"})
    task_dir = _create_timed_2step_task(
        tmp_path,
        slug="synth-1ms-step1",
        step1_timeout_sec=0.001,
        step2_timeout_sec=5.0,
        task_timeout_sec=60.0,
    )
    run_dir = tmp_path / f"run-1ms-n{workers_count}-{arm}"
    run_id = f"TB4-R3-7.1-1ms-n{workers_count}-{str(arm).upper()}-001"
    clk = FakeClock(1000.0)

    def _verifier(ws_dir: Path, step_name: str | None) -> VerificationResult:
        if step_name == "01-alpha":
            has_s1 = (ws_dir / "step1.txt").is_file()
            return VerificationResult(reward=1.0 if has_s1 else 0.0, verified=True, exit_code=0 if has_s1 else 1)
        has_s2 = (ws_dir / "step2.txt").is_file()
        return VerificationResult(reward=1.0 if has_s2 else 0.0, verified=True, exit_code=0 if has_s2 else 1)

    adapter = _SyntheticMultiStepAdapter(seed_dir, step_verifier=_verifier)

    if workers_count == 1:
        step2_done = {"written": False}

        def _n1_transport(
            prov: Provider,
            _sid: str,
            body: str,
            obs: dict[str, Any],
            *,
            should_cancel: Callable[[], bool] | None = None,
        ) -> dict[str, Any]:
            step = _step_from_body(body)
            if step == 1:
                # 1 ms step budget must cap provider timeout to <= 0.001s and expire on return!
                assert prov.max_request_seconds <= 0.001 + 1e-9
                clk.advance(0.002)
                if should_cancel is not None and should_cancel():
                    raise RequestCancelled("step_timeout during 1ms step")
                obs.update(done=True, finish="stop", model=prov.model, usage={"input_tokens": 50, "output_tokens": 10})
                return _final_text_msg("attempted completion past 1ms")
            # Step 2: full 5s budget available!
            assert prov.max_request_seconds >= 4.0
            clk.advance(0.5)
            obs.update(done=True, finish="stop", model=prov.model, usage={"input_tokens": 60, "output_tokens": 15})
            if not step2_done["written"]:
                step2_done["written"] = True
                return _tool_call_msg("c_s2", "write_file", {"path": "step2.txt", "content": "s2-done\n"})
            return _final_text_msg("step 2 completed cleanly")

        cfg = SingleAgentConfig(
            task_dir=task_dir,
            arm=arm,
            run_dir=run_dir,
            run_id=run_id,
            provider=_dummy_provider(),
            wall_timeout_sec=60.0,
            native_bin_dir=bin_dir,
            use_local_workspace=True,
            transport=_n1_transport,
            wait=lambda _s: None,
            clock=clk.monotonic,
            utc_now_fn=clk.utc_now_iso,
        )
        res = _SingleAgentRunner(cfg, adapter=adapter).run()
    else:
        orch_ref: list[MultiWorkerOrchestrator] = []
        s2_stage = {"step": 0}
        s2_ready: set[str] = set()
        lock = threading.Lock()

        def _factory(wid: str) -> Callable[..., dict[str, Any]]:
            def _t(
                prov: Provider,
                _sid: str,
                body: str,
                obs: dict[str, Any],
                *,
                should_cancel: Callable[[], bool] | None = None,
            ) -> dict[str, Any]:
                step = _step_from_body(body)
                if step == 1:
                    clk.advance(0.002)
                    if should_cancel is not None and should_cancel():
                        raise RequestCancelled("step_timeout during 1ms step")
                    obs.update(done=True, finish="stop", model=prov.model, usage={"input_tokens": 40, "output_tokens": 10})
                    return _final_text_msg("late reply")
                # Step 2: w1 writes & publishes, all 3 ready, verifier finalizes.
                obs.update(done=True, finish="stop", model=prov.model, usage={"input_tokens": 50, "output_tokens": 15})
                with lock:
                    if wid == "w1" and s2_stage["step"] == 0:
                        s2_stage["step"] = 1 if arm == Arm.PF else 2
                        clk.advance(0.5)
                        return _tool_call_msg(
                            f"c_{wid}_s2_pub",
                            "bash",
                            {"command": _n3_publish_cmd(arm, "step2.txt", "s2-done", "step2")},
                        )
                    if wid == "w1" and arm == Arm.PF and s2_stage["step"] == 1:
                        s2_stage["step"] = 2
                        return _tool_call_msg(
                            f"c_{wid}_s2_pub_commit",
                            "bash",
                            {"command": "pf_test_publish step2"},
                        )
                    if s2_stage["step"] >= 2 and wid not in s2_ready:
                        s2_ready.add(wid)
                        return _tool_call_msg(
                            f"c_{wid}_s2_ready",
                            "bash",
                            {"command": f"board ready -m '{wid} ready s2'"},
                        )
                board = orch_ref[0]._board
                assert isinstance(board, FreeCollabBoardService)
                bs = board.summary()
                if bs.verifier_id == wid and bs.acceptance_epoch > 0:
                    return _tool_call_msg(
                        f"c_{wid}_s2_fin",
                        "bash",
                        {"command": f"board finalize --epoch {bs.acceptance_epoch} -m 'step2 ok'"},
                    )
                return _tool_call_msg(f"c_{wid}_s2_wait", "bash", {"command": "board wait -m 'wait fin'"})

            return _t

        cfg3 = RunConfig(
            run_id=run_id,
            task_dir=task_dir,
            run_dir=run_dir,
            arm=arm,
            provider=_dummy_provider(),
            mode=RunMode.FREE_COLLAB,
            workers_count=3,
            wall_timeout_sec=60,
            native_bin_dir=bin_dir,
            watchdog_interval_sec=0.01,
            shutdown_grace_sec=5.0,
            transport_factory=_factory,
            wait=lambda _s: None,
            clock=clk.monotonic,
            utc_now_fn=clk.utc_now_iso,
        )
        orch = MultiWorkerOrchestrator(cfg3, adapter=adapter)
        orch_ref.append(orch)
        res = orch.run()

    assert res.run_state.status == RunStatus.COMPLETED
    ms = res.summary.multi_step
    assert ms is not None
    assert len(ms["steps"]) == 2
    s1, s2 = ms["steps"]
    assert s1["status"] == "step_timeout"
    assert s1["closure_reason"] == "step_timeout"
    assert s1["step_timeout_reached"] is True
    assert s1["cap_reached"] is False
    assert s1["verified"] is True
    assert s1["reward"] == pytest.approx(0.0)
    if workers_count == 3:
        assert s1["finalized_by"] is None
        assert s1["acceptance_epoch"] is None

    assert s2["status"] == "completed"
    assert s2["step_timeout_reached"] is False
    assert s2["verified"] is True
    assert s2["reward"] == pytest.approx(1.0)
    assert s2["step_budget"]["timeout_sec"] == pytest.approx(5.0)
    assert s2["step_budget"]["consumed_ms"] <= 1000


@pytest.mark.parametrize("workers_count", [1, 3])
@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_l2_r01_adjacent_2s_5s_steps_slow_verifier_and_draft_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workers_count: int,
    arm: Arm,
) -> None:
    """R01b: Adjacent 2s/5s steps + 20s slow verifier excluded + N=3 seals last confirmed trunk only."""
    bin_dir = _patch_host_only_runtimes(monkeypatch, tmp_path)
    seed_dir = tmp_path / "seed"
    _seed_tree(seed_dir, {"README.md": "seed\n"})
    task_dir = _create_timed_2step_task(
        tmp_path,
        slug="synth-2s-5s-slow-ver",
        step1_timeout_sec=2.0,
        step2_timeout_sec=5.0,
        task_timeout_sec=60.0,
    )
    run_dir = tmp_path / f"run-2s5s-n{workers_count}-{arm}"
    run_id = f"TB4-R3-7.1-2s5s-n{workers_count}-{str(arm).upper()}-001"
    clk = FakeClock(2000.0)
    graded_snapshots: dict[str, dict[str, bool]] = {}

    def _slow_verifier(ws_dir: Path, step_name: str | None) -> VerificationResult:
        # Advance clock by 20s inside verifier: MUST NOT deduct from Step 1, Step 2, or segment budget!
        clk.advance(20.0)
        assert step_name is not None
        graded_snapshots[step_name] = {
            "confirmed": (ws_dir / "confirmed_s1.txt").is_file(),
            "private_draft": (ws_dir / "private_draft.txt").is_file(),
            "step2": (ws_dir / "step2.txt").is_file(),
        }
        if step_name == "01-alpha":
            ok = graded_snapshots[step_name]["confirmed"]
            return VerificationResult(reward=1.0 if ok else 0.0, verified=True, exit_code=0 if ok else 1, duration_ms=20000)
        ok2 = graded_snapshots[step_name]["step2"]
        return VerificationResult(reward=1.0 if ok2 else 0.0, verified=True, exit_code=0 if ok2 else 1, duration_ms=20000)

    adapter = _SyntheticMultiStepAdapter(seed_dir, step_verifier=_slow_verifier)

    if workers_count == 1:
        phase_state = {"s1_written": False, "s2_written": False}

        def _n1_transport(
            prov: Provider,
            _sid: str,
            body: str,
            obs: dict[str, Any],
            *,
            should_cancel: Callable[[], bool] | None = None,
        ) -> dict[str, Any]:
            step = _step_from_body(body)
            obs.update(done=True, finish="stop", model=prov.model, usage={"input_tokens": 50, "output_tokens": 10})
            if step == 1:
                if not phase_state["s1_written"]:
                    phase_state["s1_written"] = True
                    clk.advance(1.0)
                    return _tool_call_msg("c_s1_w", "write_file", {"path": "confirmed_s1.txt", "content": "ok\n"})
                # Consume the remaining 1.0s of Step 1 -> triggers STEP_TIMEOUT at 2.0s!
                clk.advance(1.0)
                if should_cancel is not None and should_cancel():
                    raise RequestCancelled("step 1 timeout at 2.0s")
                return _final_text_msg("past 2s")
            # Step 2 has full 5.0s budget despite 20s slow verifier!
            if not phase_state["s2_written"]:
                phase_state["s2_written"] = True
                clk.advance(3.5)
                return _tool_call_msg("c_s2_w", "write_file", {"path": "step2.txt", "content": "s2\n"})
            clk.advance(1.5)
            if should_cancel is not None and should_cancel():
                raise RequestCancelled("step 2 timeout at 5.0s")
            return _final_text_msg("past 5s")

        cfg = SingleAgentConfig(
            task_dir=task_dir,
            arm=arm,
            run_dir=run_dir,
            run_id=run_id,
            provider=_dummy_provider(),
            wall_timeout_sec=10.0,  # Notice: 10s segment wall < 20s slow verifier! Verifier MUST be excluded!
            native_bin_dir=bin_dir,
            use_local_workspace=True,
            transport=_n1_transport,
            wait=lambda _s: None,
            clock=clk.monotonic,
            utc_now_fn=clk.utc_now_iso,
        )
        res = _SingleAgentRunner(cfg, adapter=adapter).run()
    else:
        orch_ref: list[MultiWorkerOrchestrator] = []
        s1_stage = {"step": 0}
        s1_draft_written = threading.Event()
        s2_stage = {"step": 0}
        s2_clk_done = {"s1_adv": False, "s2_adv": False}
        state_lock = threading.Lock()

        def _factory(wid: str) -> Callable[..., dict[str, Any]]:
            def _t(
                prov: Provider,
                _sid: str,
                body: str,
                obs: dict[str, Any],
                *,
                should_cancel: Callable[[], bool] | None = None,
            ) -> dict[str, Any]:
                step = _step_from_body(body)
                obs.update(done=True, finish="stop", model=prov.model, usage={"input_tokens": 50, "output_tokens": 10})
                if step == 1:
                    if wid == "w1":
                        with state_lock:
                            st = s1_stage["step"]
                            if st == 0:
                                s1_stage["step"] = 1 if arm == Arm.PF else 2
                            elif st == 1 and arm == Arm.PF:
                                s1_stage["step"] = 2
                        if st == 0:
                            return _tool_call_msg(
                                "c_w1_pub",
                                "bash",
                                {"command": _n3_publish_cmd(arm, "confirmed_s1.txt", "ok", "s1 trunk")},
                            )
                        if st == 1 and arm == Arm.PF:
                            return _tool_call_msg(
                                "c_w1_pub_commit",
                                "bash",
                                {"command": "pf_test_publish s1 trunk"},
                            )
                    if wid == "w2" and not s1_draft_written.is_set():
                        s1_draft_written.set()
                        # Write unpublished private draft on w2 — MUST NOT be merged into Step 1 trunk!
                        cmd_draft = (
                            "pf_test_write private_draft.txt secret-unpublished"
                            if arm == Arm.PF
                            else _n3_draft_only_cmd("private_draft.txt", "secret-unpublished")
                        )
                        return _tool_call_msg(
                            "c_w2_draft",
                            "bash",
                            {"command": cmd_draft},
                        )
                    if wid == "w1":
                        # Wait until both w1 publish and w2 draft are done, then advance clock to 2.0s!
                        s1_draft_written.wait(timeout=2.0)
                        time.sleep(0.05)
                        with state_lock:
                            if not s2_clk_done["s1_adv"]:
                                s2_clk_done["s1_adv"] = True
                                clk.advance(2.0)
                        if should_cancel is not None and should_cancel():
                            raise RequestCancelled("step 1 timeout")
                    return _tool_call_msg(f"c_{wid}_wait1", "bash", {"command": "board wait -m 'waiting s1'"})

                # Step 2: w1 publishes step2.txt, then consumes 5.0s -> Step 2 closes at 5.0s!
                if wid == "w1":
                    with state_lock:
                        st2 = s2_stage["step"]
                        if st2 == 0:
                            s2_stage["step"] = 1 if arm == Arm.PF else 2
                        elif st2 == 1 and arm == Arm.PF:
                            s2_stage["step"] = 2
                    if st2 == 0:
                        clk.advance(1.5)
                        return _tool_call_msg(
                            "c_w1_s2_pub",
                            "bash",
                            {"command": _n3_publish_cmd(arm, "step2.txt", "s2", "s2 trunk")},
                        )
                    if st2 == 1 and arm == Arm.PF:
                        return _tool_call_msg(
                            "c_w1_s2_pub_commit",
                            "bash",
                            {"command": "pf_test_publish s2 trunk"},
                        )
                    time.sleep(0.05)
                    with state_lock:
                        if not s2_clk_done["s2_adv"]:
                            s2_clk_done["s2_adv"] = True
                            clk.advance(3.5)
                    if should_cancel is not None and should_cancel():
                        raise RequestCancelled("step 2 timeout")
                return _tool_call_msg(f"c_{wid}_wait2", "bash", {"command": "board wait -m 'waiting s2'"})

            return _t

        cfg3 = RunConfig(
            run_id=run_id,
            task_dir=task_dir,
            run_dir=run_dir,
            arm=arm,
            provider=_dummy_provider(),
            mode=RunMode.FREE_COLLAB,
            workers_count=3,
            wall_timeout_sec=10,  # 10s operator segment < 20s slow verifier!
            native_bin_dir=bin_dir,
            watchdog_interval_sec=0.01,
            shutdown_grace_sec=5.0,
            transport_factory=_factory,
            wait=lambda _s: None,
            clock=clk.monotonic,
            utc_now_fn=clk.utc_now_iso,
        )
        orch = MultiWorkerOrchestrator(cfg3, adapter=adapter)
        orch_ref.append(orch)
        res = orch.run()

    assert res.run_state.status == RunStatus.COMPLETED
    ms = res.summary.multi_step
    assert ms is not None
    assert len(ms["steps"]) == 2
    s1, s2 = ms["steps"]
    assert s1["status"] == "step_timeout"
    assert s1["agent_wall_clock_ms"] == 2000
    assert s1["step_budget"]["remaining_ms"] == 0
    assert s1["reward"] == pytest.approx(1.0)
    assert s2["status"] == "step_timeout"
    assert s2["agent_wall_clock_ms"] == 5000
    assert s2["step_budget"]["timeout_sec"] == pytest.approx(5.0)
    assert s2["step_budget"]["remaining_ms"] == 0
    assert s2["reward"] == pytest.approx(1.0)
    # Slow verifier's 2x20s = 40s MUST NOT bleed into team active wall_clock_ms (2000 + 5000 = 7000ms)!
    assert res.summary.cost_timing.wall_clock_ms == 7000
    if workers_count == 3:
        # N=3 sealed ONLY last confirmed shared trunk — w2's private_draft.txt MUST NOT be present!
        assert graded_snapshots["01-alpha"]["confirmed"] is True
        assert graded_snapshots["01-alpha"]["private_draft"] is False
        assert s1["finalized_by"] is None
        assert s1["trunk_version"]


@pytest.mark.parametrize("workers_count", [1, 3])
@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
@pytest.mark.parametrize("responses", [False, True])
def test_l2_r02_hold_10s_segment_cut_crash_and_resume_preserves_remaining_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workers_count: int,
    arm: Arm,
    responses: bool,
) -> None:
    """R02: 5s Step 1 -> 2s + HOLD (10s downtime excluded) -> 1s segment cap -> crash gap -> 1.5s remainder -> Step 2 full 3s."""
    bin_dir = _patch_host_only_runtimes(monkeypatch, tmp_path)
    seed_dir = tmp_path / "seed"
    _seed_tree(seed_dir, {"README.md": "seed\n"})
    task_dir = _create_timed_2step_task(
        tmp_path,
        slug="synth-r02-hold-crash",
        step1_timeout_sec=5.0,
        step2_timeout_sec=3.0,
        task_timeout_sec=60.0,
    )
    run_dir = tmp_path / f"run-r02-n{workers_count}-{arm}"
    run_id = f"TB4-R3-7.1-r02-n{workers_count}-{str(arm).upper()}-001"
    clk = FakeClock(3000.0)

    def _verifier(ws_dir: Path, step_name: str | None) -> VerificationResult:
        _ = ws_dir, step_name
        return VerificationResult(reward=1.0, verified=True, exit_code=0)

    adapter = _SyntheticMultiStepAdapter(seed_dir, step_verifier=_verifier)

    def _run_seg(
        *,
        resume: bool,
        wall_timeout_sec: float,
        mode_tag: str,
    ) -> Any:
        def check_clock(body: str, step: int) -> None:
            # The operator cap may be shorter and a resume may replay an old board carrier.
            payload = json.loads(body)
            if responses:
                content = payload["instructions"]
                assert "budget remaining at dispatch" not in json.dumps(payload["input"])
            else:
                content = payload["messages"][-1]["content"]
            assert body.count("budget remaining at dispatch") == 1
            expected = {"hold": 5.0, "seg_cap": 3.0, "finish_remainder": 1.5}[mode_tag] if step == 1 else 3.0
            assert content.startswith(f"Step {step} budget remaining at dispatch: {expected:.3f} s.")

        if workers_count == 1:
            def _t1(
                prov: Provider,
                _sid: str,
                body: str,
                obs: dict[str, Any],
                *,
                should_cancel: Callable[[], bool] | None = None,
            ) -> dict[str, Any]:
                step = _step_from_body(body)
                check_clock(body, step)
                if step == 1:
                    if mode_tag == "hold":
                        clk.advance(2.0)
                        raise GoUsageLimitError("quota hold after 2.0s")
                    if mode_tag == "seg_cap":
                        clk.advance(1.0)
                        if should_cancel is not None and should_cancel():
                            raise RequestCancelled("operator segment 1s cap")
                        obs.update(done=True, finish="stop", model=prov.model, usage={"input_tokens": 10, "output_tokens": 5})
                        return _final_text_msg("past seg cap")
                    if mode_tag == "finish_remainder":
                        # Only 1.5s remains (5.0 - 2.0 - 1.0 - 0.5 crash heartbeat = 1.5s)!
                        assert prov.max_request_seconds <= 1.5 + 1e-6
                        clk.advance(1.5)
                        if should_cancel is not None and should_cancel():
                            raise RequestCancelled("step 1 timeout at 5.0s")
                        obs.update(done=True, finish="stop", model=prov.model, usage={"input_tokens": 10, "output_tokens": 5})
                        return _final_text_msg("past 5s")
                # Step 2 gets fresh 3.0s budget!
                assert prov.max_request_seconds >= 2.5
                clk.advance(0.5)
                obs.update(done=True, finish="stop", model=prov.model, usage={"input_tokens": 20, "output_tokens": 5})
                return _final_text_msg("step 2 finished")

            cfg = SingleAgentConfig(
                task_dir=task_dir,
                arm=arm,
                run_dir=run_dir,
                run_id=run_id,
                provider=Provider.openai_gpt_62_sol() if responses else _dummy_provider(),
                wall_timeout_sec=wall_timeout_sec,
                native_bin_dir=bin_dir,
                resume=resume,
                acknowledge_uncertain=resume,
                use_local_workspace=True,
                transport=_t1,
                wait=lambda _s: None,
                clock=clk.monotonic,
                utc_now_fn=clk.utc_now_iso,
            )
            return _SingleAgentRunner(cfg, adapter=adapter).run()

        orch_ref: list[MultiWorkerOrchestrator] = []
        once = {"fired": False}
        s2_ready: set[str] = set()
        lock = threading.Lock()

        def _factory(wid: str) -> Callable[..., dict[str, Any]]:
            def _t(
                prov: Provider,
                _sid: str,
                body: str,
                obs: dict[str, Any],
                *,
                should_cancel: Callable[[], bool] | None = None,
            ) -> dict[str, Any]:
                step = _step_from_body(body)
                obs.update(done=True, finish="stop", model=prov.model, usage={"input_tokens": 20, "output_tokens": 5})
                if step == 1:
                    if wid == "w1":
                        with lock:
                            first = not once["fired"]
                            once["fired"] = True
                        if first:
                            check_clock(body, step)
                            if mode_tag == "hold":
                                clk.advance(2.0)
                                raise GoUsageLimitError("quota hold after 2.0s")
                            if mode_tag == "seg_cap":
                                clk.advance(1.0)
                                if should_cancel is not None and should_cancel():
                                    raise RequestCancelled("operator segment 1s cap")
                            if mode_tag == "finish_remainder":
                                assert prov.max_request_seconds <= 1.5 + 1e-6
                                clk.advance(1.5)
                                if should_cancel is not None and should_cancel():
                                    raise RequestCancelled("step 1 timeout at 5.0s")
                    return _tool_call_msg(f"c_{wid}_w1", "bash", {"command": "board wait -m 'wait'"})
                # Step 2: verify full 3.0s budget and finalize cleanly!
                assert prov.max_request_seconds >= 2.5
                with lock:
                    if wid not in s2_ready:
                        s2_ready.add(wid)
                        if wid == "w1":
                            clk.advance(0.5)
                        return _tool_call_msg(f"c_{wid}_r2", "bash", {"command": f"board ready -m '{wid} r2'"})
                board = orch_ref[0]._board
                assert isinstance(board, FreeCollabBoardService)
                bs = board.summary()
                if bs.verifier_id == wid and bs.acceptance_epoch > 0:
                    return _tool_call_msg(
                        f"c_{wid}_f2",
                        "bash",
                        {"command": f"board finalize --epoch {bs.acceptance_epoch} -m 's2 done'"},
                    )
                return _tool_call_msg(f"c_{wid}_wait2", "bash", {"command": "board wait -m 'wait fin'"})

            return _t

        cfg3 = RunConfig(
            run_id=run_id,
            task_dir=task_dir,
            run_dir=run_dir,
            arm=arm,
            provider=Provider.openai_gpt_62_sol() if responses else _dummy_provider(),
            mode=RunMode.FREE_COLLAB,
            workers_count=3,
            wall_timeout_sec=wall_timeout_sec,
            native_bin_dir=bin_dir,
            resume=resume,
            watchdog_interval_sec=0.01,
            shutdown_grace_sec=5.0,
            transport_factory=_factory,
            wait=lambda _s: None,
            clock=clk.monotonic,
            utc_now_fn=clk.utc_now_iso,
        )
        orch = MultiWorkerOrchestrator(cfg3, adapter=adapter)
        orch_ref.append(orch)
        return orch.run()

    # Segment 1: 2.0s active -> HOLD (usage_limit).
    r1 = _run_seg(resume=False, wall_timeout_sec=60.0, mode_tag="hold")
    assert r1.run_state.status == RunStatus.HOLD
    assert r1.run_state.pause_reason == PauseReason.USAGE_LIMIT
    cs1 = ChainStateStore(run_dir, total_steps=2, selected_steps=2, resume=True).get_step(1)
    assert cs1["budget"]["consumed_ms"] == 2000
    assert cs1["budget"]["remaining_ms"] == 3000

    # 10s HOLD downtime passes — MUST NOT be deducted!
    clk.advance(10.0)

    # Segment 2: `--resume` with operator segment cap 1.0s -> CAP_REACHED (WALL_TIMEOUT, NOT step_timeout!).
    r2 = _run_seg(resume=True, wall_timeout_sec=1.0, mode_tag="seg_cap")
    assert r2.run_state.status == RunStatus.CAP_REACHED
    assert r2.run_state.pause_reason == PauseReason.WALL_TIMEOUT
    cs2 = ChainStateStore(run_dir, total_steps=2, selected_steps=2, resume=True).get_step(1)
    assert cs2["budget"]["consumed_ms"] == 3000
    assert cs2["budget"]["remaining_ms"] == 2000

    # Inject simulated hard crash (`unsettled active_segment` with +500ms heartbeat at current UTC, then +4s crash gap).
    cs_store = ChainStateStore(run_dir, total_steps=2, selected_steps=2, resume=True)
    bdoc = dict(cs_store.get_step(1)["budget"])
    hb_iso = clk.utc_now_iso()
    bdoc["active_segment"] = {
        "segment_id": "seg-crashed-sim",
        "started_at": hb_iso,
        "last_heartbeat_at": hb_iso,
        "base_consumed_ms": 3000,
        "last_heartbeat_consumed_ms": 3500,
        "settled": False,
    }
    cs_store.update_step(1, step_name="01-alpha", budget=bdoc)
    clk.advance(4.0)

    # Segment 3: `--resume` with 60s operator wall -> recovers 3500ms + warns crash gap + hits STEP_TIMEOUT after 1.5s -> Step 2 finishes!
    r3 = _run_seg(resume=True, wall_timeout_sec=60.0, mode_tag="finish_remainder")
    assert r3.run_state.status == RunStatus.COMPLETED
    assert "step_budget_crash_gap_detected" in {w.code for w in r3.warnings}

    ms = r3.summary.multi_step
    assert ms is not None
    assert len(ms["steps"]) == 2
    s1, s2 = ms["steps"]
    assert s1["status"] == "step_timeout"
    assert s1["agent_wall_clock_ms"] == 5000
    assert s1["step_budget"]["has_crash_uncertainty"] is True
    assert s1["step_budget"]["unrecovered_crash_ms_max"] == 4000
    assert s2["status"] == "completed"
    assert s2["agent_wall_clock_ms"] == 500
    assert s2["step_budget"]["timeout_sec"] == pytest.approx(3.0)
    assert s2["step_budget"]["remaining_ms"] == 2500


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_l2_r01_three_members_simultaneously_waiting_counts_team_time_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arm: Arm,
) -> None:
    """R01c: All 3 workers WAITING simultaneously; team clock counts ONCE and wakes all 3 on STEP_TIMEOUT."""
    bin_dir = _patch_host_only_runtimes(monkeypatch, tmp_path)
    seed_dir = tmp_path / "seed"
    _seed_tree(seed_dir, {"README.md": "seed\n"})
    task_dir = _create_timed_2step_task(
        tmp_path,
        slug="synth-3waiting",
        step1_timeout_sec=2.0,
        step2_timeout_sec=5.0,
        task_timeout_sec=60.0,
    )
    run_dir = tmp_path / f"run-3waiting-{arm}"
    run_id = f"TB4-R3-7.1-3wait-n3-{str(arm).upper()}-001"
    clk = FakeClock(4000.0)
    adapter = _SyntheticMultiStepAdapter(
        seed_dir,
        step_verifier=lambda _ws, _sn: VerificationResult(reward=1.0, verified=True, exit_code=0),
    )

    orch_ref: list[MultiWorkerOrchestrator] = []
    waited_s1: set[str] = set()
    s2_ready: set[str] = set()
    lock = threading.Lock()
    s1_wait_calls = {"count": 0}
    clock_bumped = threading.Event()

    def _factory(wid: str) -> Callable[..., dict[str, Any]]:
        def _t(
            prov: Provider,
            _sid: str,
            body: str,
            obs: dict[str, Any],
            *,
            should_cancel: Callable[[], bool] | None = None,
        ) -> dict[str, Any]:
            step = _step_from_body(body)
            obs.update(done=True, finish="stop", model=prov.model, usage={"input_tokens": 25, "output_tokens": 5})
            if step == 1:
                with lock:
                    waited_s1.add(wid)
                    s1_wait_calls["count"] += 1
                    # Once all 3 members have entered WAITING and the board wakes a member
                    # (4th call = post-all-waiting nudge), advance FakeClock by +2.0s once.
                    if len(waited_s1) == 3 and s1_wait_calls["count"] >= 4 and not clock_bumped.is_set():
                        clk.advance(2.0)
                        clock_bumped.set()
                if clock_bumped.is_set() and should_cancel is not None and should_cancel():
                    raise RequestCancelled("step 1 timeout during mutual wait")
                return _tool_call_msg(f"c_{wid}_wait_s1", "bash", {"command": f"board wait -m '{wid} wait'"})
            # Step 2: finalize normally.
            with lock:
                if wid not in s2_ready:
                    s2_ready.add(wid)
                    return _tool_call_msg(f"c_{wid}_ready_s2", "bash", {"command": f"board ready -m '{wid} s2'"})
            board = orch_ref[0]._board
            assert isinstance(board, FreeCollabBoardService)
            bs = board.summary()
            if bs.verifier_id == wid and bs.acceptance_epoch > 0:
                return _tool_call_msg(
                    f"c_{wid}_fin_s2",
                    "bash",
                    {"command": f"board finalize --epoch {bs.acceptance_epoch} -m 's2 ok'"},
                )
            return _tool_call_msg(f"c_{wid}_wait_s2", "bash", {"command": "board wait -m 'wait fin'"})

        return _t

    cfg3 = RunConfig(
        run_id=run_id,
        task_dir=task_dir,
        run_dir=run_dir,
        arm=arm,
        provider=_dummy_provider(),
        mode=RunMode.FREE_COLLAB,
        workers_count=3,
        wall_timeout_sec=60,
        max_all_waiting_nudges=10,
        native_bin_dir=bin_dir,
        watchdog_interval_sec=0.01,
        shutdown_grace_sec=5.0,
        transport_factory=_factory,
        wait=lambda _s: None,
        clock=clk.monotonic,
        utc_now_fn=clk.utc_now_iso,
    )
    orch = MultiWorkerOrchestrator(cfg3, adapter=adapter)
    orch_ref.append(orch)
    res = orch.run()

    assert clock_bumped.is_set()
    assert waited_s1 == {"w1", "w2", "w3"}
    assert res.run_state.status == RunStatus.COMPLETED
    ms = res.summary.multi_step
    assert ms is not None
    s1, s2 = ms["steps"]
    assert s1["status"] == "step_timeout"
    assert s1["agent_wall_clock_ms"] == 2000  # Team clock counted ONCE (not 6000ms!)
    assert s1["finalized_by"] is None
    assert s2["status"] == "completed"
    assert s2["step_budget"]["timeout_sec"] == pytest.approx(5.0)


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
@pytest.mark.parametrize("winner", ["timeout_wins", "finalize_wins"])
def test_l2_r03_deadline_vs_finalize_single_commit_race(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arm: Arm,
    winner: str,
) -> None:
    """R03: Concurrent Step 1 deadline vs `board finalize` produces exactly one atomic closure."""
    bin_dir = _patch_host_only_runtimes(monkeypatch, tmp_path)
    seed_dir = tmp_path / "seed"
    _seed_tree(seed_dir, {"README.md": "seed\n"})
    task_dir = _create_timed_2step_task(
        tmp_path,
        slug=f"synth-race-{winner}",
        step1_timeout_sec=2.0,
        step2_timeout_sec=5.0,
        task_timeout_sec=60.0,
    )
    run_dir = tmp_path / f"run-race-{winner}-{arm}"
    run_id = f"TB4-R3-7.1-race-{winner[:3]}-n3-{str(arm).upper()}-001"
    clk = FakeClock(5000.0)
    adapter = _SyntheticMultiStepAdapter(
        seed_dir,
        step_verifier=lambda _ws, _sn: VerificationResult(reward=1.0, verified=True, exit_code=0),
    )

    orch_ref: list[MultiWorkerOrchestrator] = []
    ready_by_step: dict[int, set[str]] = {1: set(), 2: set()}
    lock = threading.Lock()
    race_injected = {"done": False}

    def _factory(wid: str) -> Callable[..., dict[str, Any]]:
        def _t(
            prov: Provider,
            _sid: str,
            body: str,
            obs: dict[str, Any],
            *,
            should_cancel: Callable[[], bool] | None = None,
        ) -> dict[str, Any]:
            _ = should_cancel
            step = _step_from_body(body)
            obs.update(done=True, finish="stop", model=prov.model, usage={"input_tokens": 25, "output_tokens": 5})
            with lock:
                if wid not in ready_by_step[step]:
                    ready_by_step[step].add(wid)
                    return _tool_call_msg(f"c_{wid}_r{step}", "bash", {"command": f"board ready -m '{wid} s{step}'"})
            board = orch_ref[0]._board
            assert isinstance(board, FreeCollabBoardService)
            bs = board.summary()
            if bs.verifier_id == wid and bs.acceptance_epoch > 0:
                if step == 1:
                    with lock:
                        do_race = not race_injected["done"]
                        race_injected["done"] = True
                    if do_race:
                        if winner == "timeout_wins":
                            # Advance clock & commit STEP_TIMEOUT right as verifier attempts finalize!
                            clk.advance(2.0)
                            orch_ref[0]._trigger_step_timeout(summary="raced ahead of finalize")
                            # Attempt finalize directly on the board to prove atomic rejection.
                            with pytest.raises(FreeBoardError) as exc_info:
                                board.finalize(wid, expected_epoch=bs.acceptance_epoch, summary="late finalize")
                            assert exc_info.value.code == "step_already_closed"
                            assert board.is_finalized() is False
                            raise RequestCancelled("step closed by timeout")
                        else:
                            # Finalize commits FIRST, then deadline fires simultaneously!
                            board.finalize(wid, expected_epoch=bs.acceptance_epoch, summary="won race")
                            clk.advance(2.0)
                            won_to, dec_to = orch_ref[0]._trigger_step_timeout(summary="late timeout")
                            assert won_to is False
                            assert dec_to is not None and dec_to.kind == StepClosureKind.FINALIZED
                            return _final_text_msg("finalized before timeout")
                return _tool_call_msg(
                    f"c_{wid}_f{step}",
                    "bash",
                    {"command": f"board finalize --epoch {bs.acceptance_epoch} -m 's{step} ok'"},
                )
            return _tool_call_msg(f"c_{wid}_w{step}", "bash", {"command": "board wait -m 'wait fin'"})

        return _t

    cfg3 = RunConfig(
        run_id=run_id,
        task_dir=task_dir,
        run_dir=run_dir,
        arm=arm,
        provider=_dummy_provider(),
        mode=RunMode.FREE_COLLAB,
        workers_count=3,
        wall_timeout_sec=60,
        native_bin_dir=bin_dir,
        watchdog_interval_sec=0.01,
        shutdown_grace_sec=5.0,
        transport_factory=_factory,
        wait=lambda _s: None,
        clock=clk.monotonic,
        utc_now_fn=clk.utc_now_iso,
    )
    orch = MultiWorkerOrchestrator(cfg3, adapter=adapter)
    orch_ref.append(orch)
    res = orch.run()

    assert res.run_state.status == RunStatus.COMPLETED
    ms = res.summary.multi_step
    assert ms is not None
    assert len(ms["steps"]) == 2
    s1, s2 = ms["steps"]
    if winner == "timeout_wins":
        assert s1["status"] == "step_timeout"
        assert s1["closure_reason"] == "step_timeout"
        assert s1["step_timeout_reached"] is True
        assert s1["finalized_by"] is None
        assert s1["acceptance_epoch"] is None
    else:
        assert s1["status"] == "completed"
        assert s1["closure_reason"] == "finalized"
        assert s1["step_timeout_reached"] is False
        assert s1["finalized_by"] is not None
        assert s1["acceptance_epoch"] is not None
    assert s2["status"] == "completed"
    # Verify board.sqlite3 never recorded duplicate FINALIZED events for Step 1.
    conn = sqlite3.connect(str(run_dir / BOARD_DB_FILENAME))
    try:
        fin_s1 = conn.execute(
            "SELECT COUNT(*) FROM events WHERE step_index = 1 AND action = 'finalized'"
        ).fetchone()[0]
    finally:
        conn.close()
    assert fin_s1 == (0 if winner == "timeout_wins" else 1)


@pytest.mark.parametrize("workers_count", [1, 3])
@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_l2_r01_step_timeout_honors_min_reward_early_stop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workers_count: int,
    arm: Arm,
) -> None:
    """Harbor official rule: after STEP_TIMEOUT grading, reward < min_reward aborts Step 2."""
    bin_dir = _patch_host_only_runtimes(monkeypatch, tmp_path)
    seed_dir = tmp_path / "seed"
    _seed_tree(seed_dir, {"README.md": "seed\n"})
    task_dir = _create_timed_2step_task(
        tmp_path,
        slug="synth-to-minreward",
        step1_timeout_sec=0.001,
        step2_timeout_sec=5.0,
        task_timeout_sec=60.0,
        step1_min_reward=1.0,
    )
    run_dir = tmp_path / f"run-tomin-n{workers_count}-{arm}"
    run_id = f"TB4-R3-7.1-tomin-n{workers_count}-{str(arm).upper()}-001"
    clk = FakeClock(6000.0)
    adapter = _SyntheticMultiStepAdapter(
        seed_dir,
        step_verifier=lambda _ws, _sn: VerificationResult(reward=0.0, verified=True, exit_code=1),
    )

    if workers_count == 1:
        def _t(prov: Provider, _sid: str, _body: str, _obs: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            clk.advance(0.005)
            raise RequestCancelled("1ms timeout")

        cfg = SingleAgentConfig(
            task_dir=task_dir,
            arm=arm,
            run_dir=run_dir,
            run_id=run_id,
            provider=_dummy_provider(),
            wall_timeout_sec=60.0,
            native_bin_dir=bin_dir,
            use_local_workspace=True,
            transport=_t,
            wait=lambda _s: None,
            clock=clk.monotonic,
            utc_now_fn=clk.utc_now_iso,
        )
        res = _SingleAgentRunner(cfg, adapter=adapter).run()
    else:
        def _factory(_wid: str) -> Callable[..., dict[str, Any]]:
            def _t(prov: Provider, _sid: str, _body: str, _obs: dict[str, Any], **_kw: Any) -> dict[str, Any]:
                clk.advance(0.005)
                raise RequestCancelled("1ms timeout")

            return _t

        cfg3 = RunConfig(
            run_id=run_id,
            task_dir=task_dir,
            run_dir=run_dir,
            arm=arm,
            provider=_dummy_provider(),
            mode=RunMode.FREE_COLLAB,
            workers_count=3,
            wall_timeout_sec=60,
            native_bin_dir=bin_dir,
            watchdog_interval_sec=0.01,
            shutdown_grace_sec=5.0,
            transport_factory=_factory,
            wait=lambda _s: None,
            clock=clk.monotonic,
            utc_now_fn=clk.utc_now_iso,
        )
        res = MultiWorkerOrchestrator(cfg3, adapter=adapter).run()

    assert res.run_state.status == RunStatus.COMPLETED
    ms = res.summary.multi_step
    assert ms is not None
    assert ms["stopped_by_min_reward"] is True
    assert ms["stopped_early"] is True
    assert ms["full_chain_pass"] is False
    assert len(ms["steps"]) == 1
    assert ms["steps"][0]["status"] == "min_reward_failed"
    assert ms["steps"][0]["step_timeout_reached"] is True
    assert ms["steps"][0]["closure_reason"] == "step_timeout"
    assert len(adapter.verify_calls) == 1
    assert adapter.verify_calls[0]["step_name"] == "01-alpha"
    # Confirm chain_state.json kept Step 1 closure reason and never opened Step 2.
    cs = json.loads((run_dir / STEPS_DIRNAME / "chain_state.json").read_text(encoding="utf-8"))
    assert "2" not in cs["steps"]
    assert cs["steps"]["1"]["closure_reason"] == "step_timeout"
