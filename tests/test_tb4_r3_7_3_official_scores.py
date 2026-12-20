"""R03/R04/R07/R12: official scoring and independent operator-cutoff evidence."""

import json
from pathlib import Path

import pytest

from pf_plugins.harbor.results import VerificationResult
from pf_runner.contracts import Arm, RunMode, RunStatus, build_multi_step_summary, chain_progress
from pf_runner.metrics import collect_summary_metrics
from pf_runner.orchestrator import MultiWorkerOrchestrator, RunConfig
from pf_runner.single_agent import SingleAgentConfig, _SingleAgentRunner
from pf_runner.step_lifecycle import StepClosureKind, evaluate_harbor_step_progression
from tests.test_tb4_r3_4_5_multistep_progression import _dummy_provider, _make_host_only_bin_dir, _tool_call_msg
from tests.test_tb4_r3_7_1_step_budget_and_timeout import FakeClock
from tests.test_tb4_r3_7_2_snapshot_verification import _setup_4arm_harness


@pytest.mark.parametrize("diagnostic", [0.0, 1.0])
def test_r04_and_r07_legacy_cap_never_settles(diagnostic):
    rows = [dict(step_index=i, status="completed", verified=True, reward=1.0) for i in range(1, 8)]
    last = dict(
        step_index=8,
        status="cap_reached",
        cap_reached=True,
        verified=True,
        reward=diagnostic,
        passed=True,
        min_reward=0.5,
        min_reward_failed=True,
        cost_timing={"billed_cost_usd": None},
    )
    ms = build_multi_step_summary([*rows, last], total_steps=8, stopped_by_min_reward=True)
    assert ms["completed_steps"] == ms["verified_steps"] == ms["passed_steps"] == 7
    assert ms["partial_mean_reward"] == 1.0
    assert ms["full_chain_pass"] is ms["chain_mean_reward"] is None
    assert not ms["stopped_by_min_reward"]
    rec = ms["steps"][-1]
    assert rec["reward"] is None and rec["diagnostic_reward"] == diagnostic
    assert rec["cost_timing"]["billed_cost_usd"] is None
    assert not rec["min_reward_failed"] and not rec["passed"]
    assert build_multi_step_summary(rows + [rows[0]], total_steps=8)["full_chain_pass"] is None
    unknown = build_multi_step_summary([{"verified": True, "reward": 1.0}], total_steps=1)
    assert unknown["score_integrity"] == "legacy_unknown" and unknown["completed_steps"] == 0


@pytest.mark.parametrize("floor", [None, 0.5])
@pytest.mark.parametrize("reward", [None, 0.0, 1.0, float("nan")])
@pytest.mark.parametrize(
    "kind", [StepClosureKind.FINALIZED, StepClosureKind.STEP_TIMEOUT, StepClosureKind.SEGMENT_WALL_TIMEOUT]
)
def test_r07_only_valid_official_scores_advance_or_fail(kind, reward, floor):
    decision = evaluate_harbor_step_progression(
        closure_kind=kind,
        step_index=1,
        step_name="alpha",
        min_reward=floor,
        skip_verifier=False,
        verified=reward is not None,
        reward=reward,
        has_next_step=True,
    )
    valid = kind != StepClosureKind.SEGMENT_WALL_TIMEOUT and reward in (0.0, 1.0)
    assert decision.min_reward_failed == (valid and floor is not None and reward < floor)
    assert decision.should_advance == (valid and not decision.min_reward_failed)


def _compare(root, result):
    ms = result.summary.multi_step
    offline = collect_summary_metrics(root)
    expected = chain_progress(ms)
    top = json.loads((root / "verifier/verification.json").read_text())
    assert top["outcome_metrics"]["reward"] == ms["chain_mean_reward"]
    assert result.run_state.chain_progress == expected
    assert result.run_state.completed_steps == ms["completed_steps"]
    assert json.loads((root / "run_state.json").read_text())["chain_progress"] == expected
    assert chain_progress(json.loads((root / "steps/chain_report.json").read_text())) == expected
    assert chain_progress(offline.multi_step) == expected
    assert offline.outcome.reward == result.summary.outcome.reward == ms["chain_mean_reward"]
    for key in ("total_tokens", "billed_cost_usd", "estimated_cost_usd"):
        assert (
            getattr(offline.cost_timing, key)
            == getattr(result.summary.cost_timing, key)
            == result.run_state.chain_cost[key]
        )


@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_r03_fresh_snapshot_then_official_resume(tmp_path, monkeypatch, workers, arm):
    h = _setup_4arm_harness(tmp_path, monkeypatch, workers_count=workers, arm=arm, label="cap")
    root = h["run_dir"]
    task = h["task_dir"] / "task.toml"
    task.write_text(task.read_text().replace('name = "01-init"', 'name = "01-init"\nmin_reward = 0.75'))
    clock = FakeClock(1000)
    versions = []
    orch = None

    def cut(segment):
        nonlocal orch
        marker = f"unique{segment}"
        commands = [f"echo {marker} > {marker}"]
        if workers == 3:
            if arm == Arm.GIT:
                commands = [
                    f"echo {marker} > {marker} && git add {marker} && git commit -m share && git push origin HEAD:main",
                    f"echo private > draft{segment}",
                ]
            else:
                commands = [
                    f"pf_test_write {marker} {marker}",
                    "pf_test_publish share",
                    f"pf_test_write draft{segment} private",
                ]

        def factory(wid):
            def send(_p, _sid, _body, obs, **kwargs):
                obs.update(
                    done=True, finish="tool_calls", usage={"prompt_tokens": 20, "completion_tokens": 5, "cost": 0.01}
                )
                if wid != "w1":
                    return _tool_call_msg(f"wait-{wid}-{segment}", "board wait -m waiting")
                if commands:
                    return _tool_call_msg(f"write-{segment}-{len(commands)}", commands.pop(0))
                if orch:
                    versions.append(orch._runtime.current_trunk_version())
                clock.advance(1.0)
                return _tool_call_msg(f"late-{segment}", f"echo late > after{segment}")

            return send

        common = dict(
            task_dir=h["task_dir"],
            run_id=h["run_id"],
            run_dir=root,
            arm=arm,
            provider=_dummy_provider(),
            wall_timeout_sec=1.0,
            resume=segment > 1,
            native_bin_dir=_make_host_only_bin_dir(tmp_path),
            wait=lambda _: None,
            clock=clock.monotonic,
            utc_now_fn=clock.utc_now_iso,
        )
        if workers == 1:
            cfg = SingleAgentConfig(
                **common, transport=factory("w1"), use_local_workspace=True, acknowledge_uncertain=segment > 1
            )
            return _SingleAgentRunner(cfg, adapter=h["adapter"]).run()
        cfg = RunConfig(
            **common,
            mode=RunMode.FREE_COLLAB,
            workers_count=3,
            watchdog_interval_sec=0.01,
            transport_factory=factory,
            shutdown_grace_sec=5.0,
        )
        orch = MultiWorkerOrchestrator(cfg, adapter=h["adapter"])
        return orch.run()

    step = root / "steps/01-init"
    for n in (1, 2):
        res = cut(n)
        assert res.run_state.status == RunStatus.CAP_REACHED
        _compare(root, res)
        assert res.run_state.completed_steps == 0
        rec = res.summary.multi_step["steps"][0]
        assert rec["verification_status"] == "not_requested" and rec["reward"] is None
        ws = step / f"diagnostics/submissions/{n:03d}/workspace"
        assert Path(rec["export_dir"]) == ws
        assert (ws / f"unique{n}").read_text().strip() == f"unique{n}"
        assert not (ws / f"after{n}").exists() and not (ws / f"draft{n}").exists()
        if workers == 3:
            assert rec["trunk_version"] == versions[-1] and versions[-1]
        assert not (step / "workspace").exists() and not (step / "verifier/current.json").exists()
        assert not h["adapter"].verify_calls
    prior = res.summary.multi_step["steps"][0]["cost_timing"]
    assert not (step / "diagnostics/submissions/001/workspace/unique2").exists()
    final = h["run"](resume=True, max_steps=3)
    _compare(root, final)
    assert final.summary.multi_step["full_chain_pass"] is True
    assert len(h["adapter"].verify_calls) == 3
    assert (step / "submissions/001/workspace/out_step1.txt").exists()
    assert final.summary.multi_step["steps"][0]["cost_timing"]["attempts_total"] > prior["attempts_total"]
    assert final.summary.cost_timing.total_tokens > res.summary.cost_timing.total_tokens


@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_r07_missing_receipt_and_floor(tmp_path, monkeypatch, workers, arm):
    def grade(ws, name):
        return VerificationResult(verified=True, reward=0.0, exit_code=1)

    h = _setup_4arm_harness(
        tmp_path, monkeypatch, workers_count=workers, arm=arm, label="floor", verifier_fn_override=grade
    )
    root = h["run_dir"]
    task = h["task_dir"] / "task.toml"
    task.write_text(task.read_text().replace('name = "02-feature"', 'name = "02-feature"\nmin_reward = 0.5'))
    res = h["run"](resume=False, max_steps=3)
    _compare(root, res)
    assert res.run_state.completed_steps == 2
    assert res.summary.multi_step["stopped_by_min_reward"]
    assert res.summary.multi_step["full_chain_pass"] is False
    (root / "steps/02-feature/verifier/attempts/001/receipt.json").unlink()
    missing = collect_summary_metrics(root)
    assert missing.multi_step["completed_steps"] == 1
    assert missing.multi_step["full_chain_pass"] is None
    assert not missing.multi_step["stopped_by_min_reward"]
    assert missing.outcome.reward is None
    recovered = h["run"](resume=True, max_steps=3)
    _compare(root, recovered)
    assert recovered.run_state.completed_steps == 2
    assert len(h["adapter"].verify_calls) == 3


@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_unverified_submission_retries_before_next_reveal(tmp_path, monkeypatch, workers, arm):
    calls = []

    def grade(ws, name):
        calls.append(name)
        if len(calls) == 1:
            return VerificationResult(verified=False, reward=None, exit_code=1)
        return VerificationResult(verified=True, reward=1.0, exit_code=0)

    h = _setup_4arm_harness(
        tmp_path, monkeypatch, workers_count=workers, arm=arm, label="pending", verifier_fn_override=grade
    )
    root = h["run_dir"]
    pending = h["run"](resume=False, max_steps=3)
    _compare(root, pending)
    assert calls == ["01-init"]
    assert not (root / "steps/02-feature").exists()
    assert pending.run_state.completed_steps == 0
    assert pending.summary.multi_step["pending_steps"] == 1
    assert pending.summary.outcome.reward is None
    final = h["run"](resume=True, max_steps=3)
    _compare(root, final)
    assert calls == ["01-init", "01-init", "02-feature", "03-finalize"]
    assert final.summary.multi_step["full_chain_pass"] is True
