"""Unit & integration tests for role-aware runner network policy across N=1, N=3 (Git/PF),
multi-step, Track B fork, `--resume` legacy/new reconstruction, `summary.json`, and `swe-watch` replay.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import pf_runner.cli as cli_mod
import pf_runner.fork_protocol as fork_mod
import pf_runner.orchestrator as orch_mod
import pf_runner.single_agent as single_mod
from pf_core.mount import MountedSession
from pf_plugins.harbor.adapter import HarborAdapter
from pf_plugins.harbor.results import VerificationResult
from pf_plugins.harbor.spec import (
    DEFAULT_NETWORK_POLICY,
    HarborTaskSpec,
    load_task_spec,
)
from pf_runner.board import FreeCollabBoardService, dispatch_board_cli
from pf_runner.contracts import (
    RUN_CONFIG_NETWORK_FIELDS,
    RUN_CONFIG_WP6_FIELDS,
    RUN_STATE_FILENAME,
    Arm,
    MemberLogicalState,
    RunMode,
    RunState,
    RunStatus,
    SummaryMetrics,
    WorkerStateSnapshot,
    WorkerStatus,
    load_run_config,
    resolve_runner_network,
    write_run_config,
)
from pf_runner.git_runtime import GitRuntime
from pf_runner.host_provider import Provider
from pf_runner.ledger import compute_workspace_manifest_digest
from pf_runner.metrics import collect_summary_metrics
from pf_runner.orchestrator import MultiWorkerOrchestrator, RunConfig, RunResult
from pf_runner.pf_runtime import PFRuntime
from pf_runner.single_agent import SingleAgentResult, run_single_agent

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[2]
WATCH_REPO = REPO_ROOT.parent / "swe-milestone-watch"


def _dummy_provider() -> Provider:
    return Provider(
        provider="mock",
        model="gpt-6.2-sol",
        endpoint="http://127.0.0.1:9/v1/chat/completions",
        api_key_env="MOCK_KEY",
        protocol="chat_completions",
        token_fuse=50_000_000,
        allow_insecure_local=True,
    )


def _make_harbor_task(
    base: Path,
    slug: str,
    *,
    env_network_mode: str | None = None,
    env_allow_internet: bool | None = None,
    agent_network_mode: str | None = None,
    verifier_network_mode: str | None = None,
    verifier_allow_internet: bool | None = None,
) -> tuple[Path, HarborTaskSpec]:
    task_dir = base / slug
    task_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        'version = "1.0"',
        "artifacts = []",
        "[metadata]",
        f'name = "{slug}"',
        "[agent]",
        "timeout_sec = 60",
    ]
    if agent_network_mode is not None:
        lines.append(f'network_mode = "{agent_network_mode}"')
    lines.append("[environment]")
    lines.append("cpus = 1")
    lines.append("memory_mb = 512")
    if env_network_mode is not None:
        lines.append(f'network_mode = "{env_network_mode}"')
    if env_allow_internet is not None:
        lines.append(f"allow_internet = {'true' if env_allow_internet else 'false'}")
    lines.append("[verifier]")
    lines.append("timeout_sec = 60")
    lines.append('environment_mode = "separate"')
    if verifier_network_mode is not None or verifier_allow_internet is not None:
        lines.append("[verifier.environment]")
        if verifier_network_mode is not None:
            lines.append(f'network_mode = "{verifier_network_mode}"')
        if verifier_allow_internet is not None:
            lines.append(f"allow_internet = {'true' if verifier_allow_internet else 'false'}")
    (task_dir / "task.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (task_dir / "instruction.md").write_text(f"Solve {slug}.\n", encoding="utf-8")
    env_dir = task_dir / "environment"
    env_dir.mkdir(exist_ok=True)
    (env_dir / "Dockerfile").write_text("FROM scratch\nWORKDIR /app\n", encoding="utf-8")
    tests_dir = task_dir / "tests"
    tests_dir.mkdir(exist_ok=True)
    (tests_dir / "Dockerfile").write_text("FROM scratch\nWORKDIR /app\n", encoding="utf-8")
    return task_dir, load_task_spec(task_dir)


# ---------------------------------------------------------------------------
# 1. `resolve_runner_network` truth table
# ---------------------------------------------------------------------------


def test_resolve_runner_network_truth_table(tmp_path: Path) -> None:
    _, tb4_omitted = _make_harbor_task(tmp_path, "satb-like")
    _, tb4_ver_off = _make_harbor_task(tmp_path, "lake-like", verifier_allow_internet=False)
    _, mss_allowlist = _make_harbor_task(
        tmp_path,
        "mss-allowlist",
        env_network_mode="public",
        agent_network_mode="allowlist",
        verifier_network_mode="public",
    )
    _, mss_nonet = _make_harbor_task(
        tmp_path,
        "mss-nonet",
        env_network_mode="public",
        agent_network_mode="no-network",
        verifier_network_mode="no-network",
    )

    # TB4 omitted (Harbor native default: True / True under "task", independently overridable)
    r1 = resolve_runner_network(tb4_omitted)
    assert r1.network_policy == DEFAULT_NETWORK_POLICY == "task"
    assert r1.agent_allow_internet is True
    assert r1.verifier_allow_internet is True
    assert r1.allow_internet_override is None
    assert r1.verifier_allow_internet_override is None

    r1_ver_off = resolve_runner_network(tb4_omitted, verifier_allow_internet=False)
    assert r1_ver_off.agent_allow_internet is True
    assert r1_ver_off.verifier_allow_internet is False

    # Agent override under "none" MUST NOT leak to verifier.
    r1_none_agent_on = resolve_runner_network(tb4_omitted, network_policy="none", allow_internet=True)
    assert r1_none_agent_on.agent_allow_internet is True
    assert r1_none_agent_on.verifier_allow_internet is False

    # TB4 verifier offline (lake-temp-glm / batched-eval-parity)
    r2 = resolve_runner_network(tb4_ver_off)
    assert r2.agent_allow_internet is True
    assert r2.verifier_allow_internet is False
    r2_ver_on = resolve_runner_network(tb4_ver_off, verifier_allow_internet=True)
    assert r2_ver_on.agent_allow_internet is True
    assert r2_ver_on.verifier_allow_internet is True

    # Multi-step-SWE allowlist (agent=False, verifier=True under host LLM runner)
    r3 = resolve_runner_network(mss_allowlist)
    assert r3.agent_network_mode == "allowlist"
    assert r3.verifier_network_mode == "public"
    assert r3.agent_allow_internet is False
    assert r3.verifier_allow_internet is True

    # Multi-step-SWE no-network / no-network
    r4 = resolve_runner_network(mss_nonet)
    assert r4.agent_allow_internet is False
    assert r4.verifier_allow_internet is False

    # Plain non-Harbor container (`spec=None`) fails closed unless overridden or "public"
    r_plain_task = resolve_runner_network(None, network_policy="task")
    assert r_plain_task.agent_allow_internet is False
    assert r_plain_task.verifier_allow_internet is False
    r_plain_pub = resolve_runner_network(None, network_policy="public")
    assert r_plain_pub.agent_allow_internet is True
    assert r_plain_pub.verifier_allow_internet is True
    r_plain_prefix = resolve_runner_network(None, network_policy="task", allow_internet=True, include_verifier=False)
    assert r_plain_prefix.agent_allow_internet is True
    assert r_plain_prefix.verifier_allow_internet is None

    with pytest.raises(ValueError, match="unsupported network_policy"):
        resolve_runner_network(tb4_omitted, network_policy="allowlist")


# ---------------------------------------------------------------------------
# 2. CLI fresh & `--resume` legacy/modern network flag reconstruction
# ---------------------------------------------------------------------------


def _fake_track_a_result(cfg: RunConfig) -> RunResult:
    state = RunState(
        run_id=cfg.run_id,
        task_slug=cfg.task_dir.name,
        arm=cfg.arm,
        mode=cfg.mode,
        status=RunStatus.COMPLETED,
        workers_count=cfg.workers_count,
        model=cfg.provider.model,
        provider=cfg.provider.provider,
        git_commit_short="abc1234",
    )
    summary = SummaryMetrics(
        run_id=cfg.run_id,
        task_slug=cfg.task_dir.name,
        arm=cfg.arm,
        mode=cfg.mode,
        status=RunStatus.COMPLETED,
        workers_count=cfg.workers_count,
        model=cfg.provider.model,
        provider=cfg.provider.provider,
        git_commit_short="abc1234",
        started_at="2026-12-18T00:00:00Z",
    )
    return RunResult(run_dir=cfg.run_dir, run_state=state, summary=summary, summary_path=cfg.run_dir / "summary.json")


def _fake_single_result(**kwargs: Any) -> SingleAgentResult:
    state = RunState(
        run_id=kwargs["run_id"],
        task_slug=Path(kwargs["task_dir"]).name,
        arm=kwargs["arm"],
        mode=RunMode.SINGLE,
        status=RunStatus.COMPLETED,
        workers_count=1,
        model=kwargs["provider"].model,
        provider=kwargs["provider"].provider,
        git_commit_short="abc1234",
    )
    summary = SummaryMetrics(
        run_id=kwargs["run_id"],
        task_slug=Path(kwargs["task_dir"]).name,
        arm=kwargs["arm"],
        mode=RunMode.SINGLE,
        status=RunStatus.COMPLETED,
        workers_count=1,
        model=kwargs["provider"].model,
        provider=kwargs["provider"].provider,
        git_commit_short="abc1234",
        started_at="2026-12-18T00:00:00Z",
    )
    return SingleAgentResult(
        run_id=kwargs["run_id"],
        task_slug=Path(kwargs["task_dir"]).name,
        arm=kwargs["arm"],
        run_dir=Path(kwargs["run_dir"]),
        run_state=state,
        summary=summary,
        summary_path=Path(kwargs["run_dir"]) / "summary.json",
        final_workspace_dir=None,
        verification=None,
        warnings=(),
        turns=1,
        total_tokens=10,
        wall_clock_ms=10,
    )


def test_cli_network_flags_fresh_and_resume_compatibility(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    task_dir, _ = _make_harbor_task(tmp_path, "demo-net")
    multi_captured: list[RunConfig] = []
    single_captured: list[dict[str, Any]] = []

    def _cap_multi(cfg: RunConfig) -> RunResult:
        multi_captured.append(cfg)
        return _fake_track_a_result(cfg)

    def _cap_single(**kwargs: Any) -> SingleAgentResult:
        single_captured.append(kwargs)
        return _fake_single_result(**kwargs)

    monkeypatch.setattr(cli_mod, "run_multi_worker", _cap_multi)
    monkeypatch.setattr(cli_mod, "run_single_agent", _cap_single)

    # 1. Fresh run defaults to network_policy="task", overrides=None.
    rc = cli_mod.main(
        [
            "--mode",
            "free-collab",
            "--task",
            str(task_dir),
            "--arm",
            "pf",
            "--run-dir",
            str(tmp_path / "fresh-default"),
            "--json",
        ]
    )
    assert rc == 0
    cfg = multi_captured[-1]
    assert cfg.network_policy == "task"
    assert cfg.allow_internet is None
    assert cfg.verifier_allow_internet is None

    # 2. Fresh run with explicit policy & role overrides (`--no-allow-internet`, `--no-verifier-allow-internet`).
    rc = cli_mod.main(
        [
            "--mode",
            "single",
            "--task",
            str(task_dir),
            "--arm",
            "git",
            "--run-dir",
            str(tmp_path / "fresh-overrides"),
            "--network-policy",
            "public",
            "--no-allow-internet",
            "--no-verifier-allow-internet",
            "--json",
        ]
    )
    assert rc == 0
    kw = single_captured[-1]
    assert kw["network_policy"] == "public"
    assert kw["allow_internet"] is False
    assert kw["verifier_allow_internet"] is False

    # 3. Legacy `--resume` (no `network_policy` key, `allow_internet: false`) stays offline!
    legacy_offline = tmp_path / "legacy-offline"
    write_run_config(
        legacy_offline,
        {
            "mode": "single",
            "run_id": "TB4-R2-1.1-Git-001",
            "task_dir": str(task_dir),
            "arm": "git",
            "workers_count": 1,
            "model": "gpt-6.2-sol",
            "allow_internet": False,
        },
    )
    assert cli_mod.main(["--resume", str(legacy_offline), "--json"]) == 0
    kw_leg_off = single_captured[-1]
    assert kw_leg_off["network_policy"] == "none"
    assert kw_leg_off["allow_internet"] is False
    assert kw_leg_off["verifier_allow_internet"] is None

    # 4. Legacy `--resume` with explicit `--network-policy task` clears stale legacy `allow_internet: false`!
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert cli_mod.main(["--resume", str(legacy_offline), "--network-policy", "task", "--json"]) == 0
    kw_leg_switch = single_captured[-1]
    assert kw_leg_switch["network_policy"] == "task"
    assert kw_leg_switch["allow_internet"] is None
    assert kw_leg_switch["verifier_allow_internet"] is None
    assert any("network_policy" in rec.message for rec in caplog.records)

    # 5. Modern `--resume` restores saved policy & overrides, and explicit `--network-policy` clears stale overrides.
    modern_dir = tmp_path / "modern-run"
    write_run_config(
        modern_dir,
        {
            "mode": "free-collab",
            "run_id": "TB4-R3-6.2-demo-n3-PF-001",
            "task_dir": str(task_dir),
            "arm": "pf",
            "workers_count": 3,
            "model": "gpt-6.2-sol",
            "network_policy": "task",
            "allow_internet": True,
            "allow_internet_override": True,
            "verifier_allow_internet_override": False,
            "agent_allow_internet": True,
            "verifier_allow_internet": False,
        },
    )
    assert cli_mod.main(["--resume", str(modern_dir), "--json"]) == 0
    cfg_mod = multi_captured[-1]
    assert cfg_mod.network_policy == "task"
    assert cfg_mod.allow_internet is True
    assert cfg_mod.verifier_allow_internet is False

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert cli_mod.main(["--resume", str(modern_dir), "--network-policy", "none", "--json"]) == 0
    cfg_mod_sw = multi_captured[-1]
    assert cfg_mod_sw.network_policy == "none"
    assert cfg_mod_sw.allow_internet is None
    assert cfg_mod_sw.verifier_allow_internet is None
    assert any("network_policy" in rec.message for rec in caplog.records)


# ---------------------------------------------------------------------------
# 3. `single_agent` Git/PF symmetric role-aware wiring + `summary.json`
# ---------------------------------------------------------------------------


class _NetworkRecordingAdapter(HarborAdapter):
    def __init__(self, spec: HarborTaskSpec) -> None:
        super().__init__()
        self._spec = spec
        self.verify_calls: list[dict[str, Any]] = []

    def load_task(self, task_dir: Path | str) -> HarborTaskSpec:
        _ = task_dir
        return self._spec

    def verify_workspace(self, spec: HarborTaskSpec, workspace_dir: Path, **kwargs: Any) -> VerificationResult:
        _ = spec, workspace_dir
        self.verify_calls.append(dict(kwargs))
        return VerificationResult(reward=1.0, verified=True, exit_code=0, ctrf_passed=1, ctrf_total=1)


def _make_stub_bins(base: Path) -> Path:
    bdir = base / "stub-bins"
    bdir.mkdir(parents=True, exist_ok=True)
    for name in ("pf", "board", "pf-fsop", "pf-trace"):
        p = bdir / name
        p.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        p.chmod(0o755)
    return bdir


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_single_agent_role_aware_network_and_summary_symmetry(
    arm: Arm,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Lake-style task: agent omitted (-> True), verifier explicit allow_internet=false (-> False).
    task_dir, spec = _make_harbor_task(tmp_path, "lake-net-sym", verifier_allow_internet=False)
    seed_dir = tmp_path / "seed"
    seed_dir.mkdir()
    (seed_dir / "main.py").write_text("x = 1\n", encoding="utf-8")
    stub_bins = _make_stub_bins(tmp_path)
    run_dir = tmp_path / f"single-{arm.value}"
    adapter = _NetworkRecordingAdapter(spec)

    if arm == Arm.PF:
        # Avoid requiring real FUSE in unit test by subclassing MountedSession cleanly.
        class _DummyMounted(MountedSession):
            def __init__(self, _store_db: Path, _sid: str, mountpoint: Path, **kw: Any) -> None:
                self.mountpoint = Path(mountpoint)
                self.control_sock = kw.get("control_sock")

            def start(self) -> None:
                self.mountpoint.mkdir(parents=True, exist_ok=True)
                (self.mountpoint / "main.py").write_text("x = 1\n", encoding="utf-8")

            def freeze(self) -> None:
                return None

            def stop(self) -> None:
                return None

            def flush_boundary(self) -> None:
                return None

        monkeypatch.setattr(single_mod, "MountedSession", _DummyMounted)

    def _done_transport(_prov: Provider, _sid: str, _body: str, obs: dict[str, Any]) -> dict[str, Any]:
        obs["done"] = True
        obs["usage"] = {"input_tokens": 20, "output_tokens": 10, "total_tokens": 30}
        return {"role": "assistant", "content": "Done.", "tool_calls": []}

    res = run_single_agent(
        task_dir=task_dir,
        arm=arm,
        run_dir=run_dir,
        run_id=f"TB4-R3-6.2-lake-n1-{arm.value.upper()}-001",
        provider=_dummy_provider(),
        native_bin_dir=stub_bins,
        use_local_workspace=True,
        seed_dir_override=seed_dir,
        transport=_done_transport,
        adapter=adapter,
        spec=spec,
    )
    assert res.run_state.status == RunStatus.COMPLETED
    assert len(adapter.verify_calls) == 1
    assert adapter.verify_calls[0]["allow_internet"] is False
    assert adapter.verify_calls[0]["network_policy"] == "task"

    cfg = load_run_config(run_dir)
    assert cfg is not None
    for field_name in (*RUN_CONFIG_WP6_FIELDS, *RUN_CONFIG_NETWORK_FIELDS):
        assert field_name in cfg, f"Missing {field_name} in run_config.json"
    assert cfg["network_policy"] == "task"
    assert cfg["allow_internet"] is True
    assert cfg["agent_allow_internet"] is True
    assert cfg["verifier_allow_internet"] is False
    assert cfg["allow_internet_override"] is None
    assert cfg["verifier_allow_internet_override"] is None

    # SummaryMetrics persisted in summary.json round-trips cleanly.
    summary_raw = (run_dir / "summary.json").read_text(encoding="utf-8")
    loaded_summary = SummaryMetrics.from_json(summary_raw)
    assert loaded_summary.network_policy == "task"
    assert loaded_summary.agent_allow_internet is True
    assert loaded_summary.verifier_allow_internet is False

    # Resuming with changed network_policy="none" emits warn-only drift warnings and never blocks.
    res_resume = run_single_agent(
        task_dir=task_dir,
        arm=arm,
        run_dir=run_dir,
        run_id=f"TB4-R3-6.2-lake-n1-{arm.value.upper()}-001",
        provider=_dummy_provider(),
        network_policy="none",
        resume=True,
        acknowledge_uncertain=True,
        native_bin_dir=stub_bins,
        use_local_workspace=True,
        seed_dir_override=seed_dir,
        transport=_done_transport,
        adapter=adapter,
        spec=spec,
    )
    assert res_resume.run_state.status == RunStatus.COMPLETED
    warn_codes = {w.code for w in res_resume.warnings}
    assert "network_policy_drift" in warn_codes
    assert "network_override_drift" in warn_codes
    cfg_after = load_run_config(run_dir)
    assert cfg_after is not None
    assert cfg_after["network_policy"] == "none"
    assert cfg_after["agent_allow_internet"] is False
    assert cfg_after["verifier_allow_internet"] is False


# ---------------------------------------------------------------------------
# 4. `orchestrator` + `GitRuntime` / `PFRuntime` role-aware symmetry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_orchestrator_passes_role_aware_network_symmetrically(
    arm: Arm,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Multi-step allowlist task: agent -> False, verifier -> True (unless overridden!).
    task_dir, spec = _make_harbor_task(
        tmp_path,
        "mss-orch-sym",
        env_network_mode="public",
        agent_network_mode="allowlist",
        verifier_network_mode="public",
    )
    adapter = _NetworkRecordingAdapter(spec)
    runtime_init_kwargs: list[dict[str, Any]] = []

    class _BoardWS:
        def __init__(self, board: Any, worker_id: str) -> None:
            self._board = board
            self._worker_id = worker_id

        def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
            if name == "bash":
                cmd = str(arguments.get("command") or "").strip()
                if cmd.startswith("board "):
                    res = dispatch_board_cli(self._board, shlex.split(cmd)[1:], worker_id=self._worker_id)
                    out = (res.stdout or "") + (res.stderr or "")
                    return {
                        "exit_code": res.exit_code,
                        "output": out,
                        "bytes": len(out.encode("utf-8")),
                        "truncated": False,
                        "duration_ms": 1,
                    }
            return {"exit_code": 0, "output": "ok\n", "bytes": 3, "truncated": False, "duration_ms": 1}

    runtime_holder: list[Any] = []

    class _FakeRuntime:
        def __init__(self, **kwargs: Any) -> None:
            runtime_init_kwargs.append(dict(kwargs))
            self.board = kwargs["board"]
            self.run_dir = Path(kwargs["run_dir"])
            self.trunk_version = "pub:1" if arm == Arm.PF else "a" * 40
            self.review_root = self.run_dir / "runtime" / "review"
            self.trunk_src = self.run_dir / "runtime" / "fake-trunk"
            self.trunk_src.mkdir(parents=True, exist_ok=True)
            (self.trunk_src / "out.txt").write_text("ok\n", encoding="utf-8")
            self.policy_warnings: tuple[Any, ...] = ()
            runtime_holder.append(self)

        def prepare(self, _worker_ids: Any) -> None:
            return None

        def start_worker(self, wid: str) -> Any:
            return SimpleNamespace(
                worker_id=wid,
                session_id=wid,
                container_name=f"fake-{wid}",
                workspace=_BoardWS(self.board, wid),
                is_container_alive=lambda: True,
                compaction_snapshot=lambda: "clean",
                extra_env={},
            )

        def workspace_prompt(self) -> str:
            return "Workspace"

        def current_trunk_version(self) -> str:
            return self.trunk_version

        def in_flight_trunk_writes(self) -> list[dict[str, Any]]:
            return []

        def acquire_finalize_gate(self) -> Any:
            return SimpleNamespace(acquired=True, trunk_version=self.trunk_version, in_flight=())

        def release_finalize_gate(self) -> None:
            return None

        def freeze_trunk(self, _reason: str, pinned_version: str = "") -> None:
            _ = pinned_version

        def unfreeze_trunk(self) -> None:
            return None

        def host_review_dir_for_epoch(self, epoch: int) -> Path:
            return self.review_root / f"epoch-{epoch}"

        def prepare_review_view(self, epoch: int, trunk_version: str) -> tuple[str, str]:
            _ = trunk_version
            rdir = self.host_review_dir_for_epoch(epoch)
            if rdir.exists():
                shutil.rmtree(rdir)
            shutil.copytree(self.trunk_src, rdir)
            digest = compute_workspace_manifest_digest(rdir) or ""
            return (str(rdir), digest)

        def discard_review_view(self, epoch: int) -> None:
            shutil.rmtree(self.host_review_dir_for_epoch(epoch), ignore_errors=True)

        def verify_review_view(self, epoch: int, expected_digest: str) -> tuple[bool, str]:
            rdir = self.host_review_dir_for_epoch(epoch)
            if not rdir.is_dir():
                return (False, "missing")
            actual = compute_workspace_manifest_digest(rdir) or ""
            return (actual == expected_digest, actual)

        def set_worker_idle(self, _wid: str, _idle: bool) -> None:
            return None

        def stop_worker(self, _wid: str, **_kw: Any) -> None:
            return None

        def stop_all_workers(self) -> None:
            return None

        def stop_worker_containers(self, _wids: Any) -> None:
            return None

        def checkpoint_state(self) -> None:
            return None

        def close(self) -> None:
            return None

        def export_trunk(self, dest: Path, **_kw: Any) -> None:
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(self.trunk_src, dest)

    monkeypatch.setattr(orch_mod, "GitRuntime" if arm == Arm.GIT else "PFRuntime", _FakeRuntime)

    turns = {"w1": 0, "w2": 0}

    def _transport_factory(wid: str) -> Any:
        def _tx(_prov: Provider, _sid: str, _body: str, obs: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            obs["done"] = True
            obs["usage"] = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
            turns[wid] += 1
            step = turns[wid]
            board = runtime_holder[0].board
            assert isinstance(board, FreeCollabBoardService)
            if wid == "w1":
                if step == 1:
                    return {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "w1-ready",
                                "type": "function",
                                "function": {"name": "bash", "arguments": json.dumps({"command": 'board ready -m "ok"'})},
                            }
                        ],
                    }
                return {"role": "assistant", "content": "w1 done", "tool_calls": []}

            if step == 1:
                for _ in range(100):
                    if any(m.worker_id == "w1" and m.state == MemberLogicalState.READY for m in board.list_members()):
                        break
                    time.sleep(0.01)
                return {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "w2-ready",
                            "type": "function",
                            "function": {"name": "bash", "arguments": json.dumps({"command": 'board ready -m "ok"'})},
                        }
                    ],
                }
            if step == 2:
                ep = board.summary().acceptance_epoch
                return {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "w2-fin",
                            "type": "function",
                            "function": {
                                "name": "bash",
                                "arguments": json.dumps({"command": f'board finalize --epoch {ep} -m "ok"'}),
                            },
                        }
                    ],
                }
            return {"role": "assistant", "content": "w2 done", "tool_calls": []}

        return _tx

    run_dir = tmp_path / f"orch-{arm.value}"
    res = MultiWorkerOrchestrator(
        RunConfig(
            run_id=f"TB4-R3-6.2-mss-n2-{arm.value.upper()}-001",
            task_dir=task_dir,
            run_dir=run_dir,
            arm=arm,
            provider=_dummy_provider(),
            mode=RunMode.FREE_COLLAB,
            workers_count=2,
            wall_timeout_sec=30,
            network_policy="task",
            transport_factory=_transport_factory,
            watchdog_interval_sec=0.05,
            shutdown_grace_sec=2.0,
        ),
        adapter=adapter,
    ).run()

    assert res.run_state.status == RunStatus.COMPLETED
    assert len(runtime_init_kwargs) == 1
    assert runtime_init_kwargs[0]["allow_internet"] is False  # allowlist -> offline agent!
    assert len(adapter.verify_calls) == 1
    assert adapter.verify_calls[0]["allow_internet"] is True  # verifier.network_mode=public!
    assert adapter.verify_calls[0]["network_policy"] == "task"

    cfg = load_run_config(run_dir)
    assert cfg is not None
    assert cfg["network_policy"] == "task"
    assert cfg["agent_network_mode"] == "allowlist"
    assert cfg["verifier_network_mode"] == "public"
    assert cfg["agent_allow_internet"] is False
    assert cfg["verifier_allow_internet"] is True
    assert cfg["allow_internet"] is False

    summary = SummaryMetrics.from_json((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary.network_policy == "task"
    assert summary.agent_network_mode == "allowlist"
    assert summary.verifier_network_mode == "public"
    assert summary.agent_allow_internet is False
    assert summary.verifier_allow_internet is True


def test_git_and_pf_runtime_resolve_agent_network_directly(tmp_path: Path) -> None:
    _, spec_lake = _make_harbor_task(tmp_path, "rt-lake", verifier_allow_internet=False)
    _, spec_allowlist = _make_harbor_task(
        tmp_path,
        "rt-allowlist",
        env_network_mode="public",
        agent_network_mode="allowlist",
        verifier_network_mode="public",
    )
    adapter = HarborAdapter()
    board = FreeCollabBoardService(tmp_path / "board.sqlite3", worker_ids=("w1",))
    rpc_dir = tmp_path / "board-rpc"
    rpc_dir.mkdir()
    try:
        git_lake = GitRuntime(
            run_dir=tmp_path / "g1",
            run_id="r1",
            spec=spec_lake,
            adapter=adapter,
            board=board,
            board_rpc_dir=rpc_dir,
        )
        pf_lake = PFRuntime(
            run_dir=tmp_path / "p1",
            run_id="r1",
            spec=spec_lake,
            adapter=adapter,
            board=board,
            board_rpc_dir=rpc_dir,
        )
        assert git_lake.allow_internet is True
        assert pf_lake.allow_internet is True

        git_al = GitRuntime(
            run_dir=tmp_path / "g2",
            run_id="r2",
            spec=spec_allowlist,
            adapter=adapter,
            board=board,
            board_rpc_dir=rpc_dir,
        )
        pf_al = PFRuntime(
            run_dir=tmp_path / "p2",
            run_id="r2",
            spec=spec_allowlist,
            adapter=adapter,
            board=board,
            board_rpc_dir=rpc_dir,
        )
        assert git_al.allow_internet is False
        assert pf_al.allow_internet is False

        # Explicit allow_internet override always wins symmetrically.
        git_ov = GitRuntime(
            run_dir=tmp_path / "g3",
            run_id="r3",
            spec=spec_lake,
            adapter=adapter,
            board=board,
            board_rpc_dir=rpc_dir,
            allow_internet=False,
        )
        pf_ov = PFRuntime(
            run_dir=tmp_path / "p3",
            run_id="r3",
            spec=spec_lake,
            adapter=adapter,
            board=board,
            board_rpc_dir=rpc_dir,
            allow_internet=False,
        )
        assert git_ov.allow_internet is False
        assert pf_ov.allow_internet is False
    finally:
        board.close()


# ---------------------------------------------------------------------------
# 5. Track B plain-container `--network=none` fix
# ---------------------------------------------------------------------------


def test_fork_plain_container_helpers_enforce_network_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cmds: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="cid-123\n", stderr="")

    monkeypatch.setattr(fork_mod.subprocess, "run", _fake_run)

    fork_mod._start_silent_prefix_container(
        image="alpine:3",
        mountpoint=tmp_path / "mnt",
        bin_dir=tmp_path / "bin",
        trace_dir=tmp_path / "trace",
        workdir="/workspace",
        run_id="r-prefix",
        session_id="s1",
        allow_internet=False,
    )
    fork_mod._start_silent_prefix_container(
        image="alpine:3",
        mountpoint=tmp_path / "mnt",
        bin_dir=tmp_path / "bin",
        trace_dir=tmp_path / "trace",
        workdir="/workspace",
        run_id="r-prefix",
        session_id="s1",
        allow_internet=True,
    )
    fork_mod._start_plain_fork_container(
        arm=Arm.GIT,
        image="alpine:3",
        workspace_mount=tmp_path / "wt",
        bin_dir=tmp_path / "bin",
        rpc_dir=tmp_path / "rpc",
        rpc_target_dir="/run/pf-git",
        workdir="/workspace",
        run_id="r-fork",
        worker_id="w1",
        session_id="s1",
        extra_env={},
        allow_internet=False,
    )
    fork_mod._start_plain_fork_container(
        arm=Arm.PF,
        image="alpine:3",
        workspace_mount=tmp_path / "mnt",
        bin_dir=tmp_path / "bin",
        rpc_dir=tmp_path / "rpc",
        rpc_target_dir="/run/pf-rpc",
        workdir="/workspace",
        run_id="r-fork",
        worker_id="w1",
        session_id="s1",
        extra_env={},
        allow_internet=True,
    )

    assert len(cmds) == 4
    assert "--network" in cmds[0] and cmds[0][cmds[0].index("--network") + 1] == "none"
    assert "--network" not in cmds[1]
    assert "--network" in cmds[2] and cmds[2][cmds[2].index("--network") + 1] == "none"
    assert "--network" not in cmds[3]


# ---------------------------------------------------------------------------
# 6. `metrics.py` legacy fallback & `swe-milestone-watch` read-only replay
# ---------------------------------------------------------------------------


def test_metrics_legacy_fallback_and_swe_watch_forward_compatibility(tmp_path: Path) -> None:
    # A. Legacy run_config.json with only boolean `allow_internet`.
    leg_dir = tmp_path / "legacy-metrics"
    leg_dir.mkdir()
    write_run_config(leg_dir, {"mode": "single", "allow_internet": True})
    leg_state = RunState(
        run_id="TB4-R2-1.1-Git-001",
        task_slug="demo",
        arm=Arm.GIT,
        mode=RunMode.SINGLE,
        status=RunStatus.COMPLETED,
        workers_count=1,
        model="gpt-6.2-sol",
        provider="openai",
        git_commit_short="abc1234",
        workers=(WorkerStateSnapshot(worker_id="w1", session_id="w1", status=WorkerStatus.DONE),),
    )
    (leg_dir / RUN_STATE_FILENAME).write_text(leg_state.to_json(), encoding="utf-8")
    leg_summary = collect_summary_metrics(leg_dir, run_state=leg_state)
    assert leg_summary.network_policy is None
    assert leg_summary.agent_allow_internet is True
    assert leg_summary.verifier_allow_internet is None

    # B. Modern run_config.json + summary.json replayed through sibling `swe-milestone-watch` (zero schema_drift).
    if not WATCH_REPO.is_dir():
        pytest.skip(f"swe-milestone-watch repo missing at {WATCH_REPO}")

    mod_dir = tmp_path / "modern-watch-replay"
    mod_dir.mkdir()
    write_run_config(
        mod_dir,
        {
            "mode": "single",
            "run_id": "TB4-R3-6.2-satb-n1-PF-001",
            "task_slug": "satb-audio-transcription",
            "arm": "pf",
            "workers_count": 1,
            "model": "gpt-6.2-sol",
            "provider": "openai",
            "git_commit_short": "6b34672",
            "git_dirty": False,
            "network_policy": "task",
            "allow_internet": True,
            "allow_internet_override": None,
            "verifier_allow_internet_override": False,
            "agent_network_mode": None,
            "verifier_network_mode": None,
            "agent_allow_internet": True,
            "verifier_allow_internet": False,
        },
    )
    mod_state = RunState(
        run_id="TB4-R3-6.2-satb-n1-PF-001",
        task_slug="satb-audio-transcription",
        arm=Arm.PF,
        mode=RunMode.SINGLE,
        status=RunStatus.COMPLETED,
        workers_count=1,
        model="gpt-6.2-sol",
        provider="openai",
        git_commit_short="6b34672",
        workers=(WorkerStateSnapshot(worker_id="w1", session_id="w1", status=WorkerStatus.DONE),),
    )
    (mod_dir / RUN_STATE_FILENAME).write_text(mod_state.to_json(), encoding="utf-8")
    mod_summary = collect_summary_metrics(mod_dir, run_state=mod_state)
    (mod_dir / "summary.json").write_text(mod_summary.to_json(), encoding="utf-8")

    # Import sibling watch modules in isolated sys.modules restoration block.
    watch_str = str(WATCH_REPO)
    added = False
    if watch_str not in sys.path:
        sys.path.insert(0, watch_str)
        added = True
    saved_mods = {k: sys.modules.get(k) for k in ("contracts", "probes", "swe_watch", "wake")}
    try:
        for k in ("swe_watch", "probes", "wake", "contracts"):
            sys.modules.pop(k, None)

        def _load(name: str, path: Path) -> Any:
            sp = importlib.util.spec_from_file_location(name, path)
            assert sp is not None and sp.loader is not None
            m = importlib.util.module_from_spec(sp)
            sys.modules[name] = m
            sp.loader.exec_module(m)
            return m

        w_contracts = _load("contracts", WATCH_REPO / "contracts.py")
        w_probes = _load("probes", WATCH_REPO / "probes.py")

        snap, alerts = w_probes._inspect_tb4_target(
            {"name": "satb-n1-pf", "trial_dir": str(mod_dir), "arm": "pf", "layout": "tb4"},
            {},
            now=1_800_000_000.0,
            th=dict(w_contracts.DEFAULT_THRESHOLDS),
            replay=True,
            replay_session=None,
            replay_cutoff_ts=None,
            ps_rows=[],
            docker_containers=[],
            fuse_mounts=[],
        )
        drift_alerts = [a for a in alerts if a.event_type == "schema_drift"]
        assert drift_alerts == [], f"Unexpected schema_drift alerts: {drift_alerts}"
        assert snap["run_config"]["mode"] == "single"
        assert snap["summary"]["status"] == "completed"
    finally:
        for k, old in saved_mods.items():
            if old is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = old
        if added and watch_str in sys.path:
            sys.path.remove(watch_str)
