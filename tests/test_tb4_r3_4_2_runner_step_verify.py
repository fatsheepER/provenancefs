"""TB4-R3-4.2 unit tests for runner `step_name` passthrough to `HarborAdapter.verify_workspace()` (GAP-4.1-04 part 2).

Covers strictly model-free, Docker-free verification of:
- `pf_runner/single_agent.py`:
  * Passes `step_name` symmetrically on both Git and PF arms when configured.
  * Passes `step_name=None` (and omits `step_name` from `verification.json`) on single-step tasks
    (including empty/whitespace `step_name` values) across both Git and PF arms.
  * Resolves `step_name` from `spec.multi_step` + `step_index` when `step_name` is omitted.
  * Recovers persisted `step_name` across `--resume` when the caller omits `step_name`.
- `pf_runner/orchestrator.py`:
  * Passes `step_name` symmetrically across Git and PF arms on BOTH verification code paths:
    1. Finalized `FreeCollabBoardService` (`RunStatus.COMPLETED`) trunk-export path.
    2. Fallback / `CAP_REACHED` (wall-timeout / token-fuse) and Track A (`BoardService`) path.
  * Passes `step_name=None` on single-step tasks (including empty/whitespace `step_name`).
  * Respects live `FreeCollabBoardService.open_next_step(...)` step transitions over initial config.
  * Recovers persisted `step_name` on `--resume` and validates `step_name` in `_load_saved_verification`.
  * Preserves backward compatibility with narrow legacy test adapter stubs when `step_name=None`.
"""

from __future__ import annotations

import json
import shutil
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import pf_runner.orchestrator as orch_mod
import pf_runner.single_agent as single_mod
from pf_core.mount import MountedSession
from pf_plugins.harbor.adapter import HarborAdapter
from pf_plugins.harbor.results import VerificationResult
from pf_plugins.harbor.spec import MultiStepConfig, MultiStepSpec
from pf_runner.board import FreeCollabBoardService, dispatch_board_cli
from pf_runner.contracts import (
    VERIFIER_DIRNAME,
    Arm,
    MemberLogicalState,
    RunMode,
    RunStatus,
    load_run_config,
)
from pf_runner.host_provider import GoUsageLimitError, Provider
from pf_runner.ledger import compute_workspace_manifest_digest
from pf_runner.orchestrator import MultiWorkerOrchestrator, RunConfig, _load_saved_verification
from pf_runner.single_agent import run_single_agent

pytestmark = pytest.mark.real_stack

# ---------------------------------------------------------------------------
# Shared lightweight fixtures (zero Docker, zero paid LLM calls)
# ---------------------------------------------------------------------------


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


def _make_dummy_spec(
    tmp_path: Path,
    *,
    slug: str = "tb4-r3-42-step-fixture",
    step_names: Sequence[str] | None = None,
) -> Any:
    task_dir = tmp_path / f"task-{slug}"
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "task.toml").write_text('version = "1.0"\n', encoding="utf-8")
    instr = task_dir / "instruction.md"
    instr.write_text("Complete the requested step.\n", encoding="utf-8")
    multi_step: MultiStepConfig | None = None
    if step_names:
        steps = tuple(
            MultiStepSpec(
                index=idx,
                name=name,
                step_dir=task_dir / "steps" / name,
            )
            for idx, name in enumerate(step_names, start=1)
        )
        multi_step = MultiStepConfig(reward_strategy="mean", steps=steps)
    return SimpleNamespace(
        task_dir=task_dir,
        slug=slug,
        instruction_path=instr,
        instruction_text=instr.read_text(encoding="utf-8"),
        workdir="/app",
        artifacts=(),
        multi_step=multi_step,
    )


def _usage(inp: int = 100, out: int = 40) -> dict[str, Any]:
    return {"input_tokens": inp, "output_tokens": out, "total_tokens": inp + out}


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


def _text_msg(text: str) -> dict[str, Any]:
    return {"role": "assistant", "content": text, "tool_calls": []}


class _StepRecordingAdapter(HarborAdapter):
    """Test adapter recording every `verify_workspace(...)` call and its exact kwargs."""

    def __init__(self, spec: Any) -> None:
        super().__init__()
        self._spec = spec
        self.verify_calls: list[dict[str, Any]] = []

    def load_task(self, task_dir: Path | str) -> Any:
        _ = task_dir
        return self._spec

    def verify_workspace(
        self,
        spec: Any,
        workspace_dir: Path,
        **kwargs: Any,
    ) -> VerificationResult:
        self.verify_calls.append(
            {
                "spec": spec,
                "workspace_dir": Path(workspace_dir),
                "kwargs": dict(kwargs),
                "has_step_name_kwarg": "step_name" in kwargs,
                "step_name": kwargs.get("step_name"),
            }
        )
        return VerificationResult(
            reward=1.0,
            verified=True,
            exit_code=0,
            ctrf_passed=2,
            ctrf_total=2,
            reward_source="test",
        )


def _install_fake_pf_mounted_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub `MountedSession` in `single_agent.py` so PF arm runs without FUSE daemon."""

    class _FakeMountedSession(MountedSession):
        def __init__(
            self,
            store_db_path: Path,
            session_id: str,
            mountpoint: Path,
            **kwargs: Any,
        ) -> None:
            self.store_db_path = Path(store_db_path)
            self.session_id = session_id
            self.mountpoint = Path(mountpoint)
            self.kwargs = kwargs
            self.control_sock = kwargs.get("control_sock")

        def start(self) -> None:
            self.mountpoint.mkdir(parents=True, exist_ok=True)
            (self.mountpoint / "app.py").write_text("VALUE = 1\n", encoding="utf-8")

        def freeze(self) -> None:
            pass

        def stop(self) -> None:
            pass

    monkeypatch.setattr(single_mod, "MountedSession", _FakeMountedSession)


class _LightweightBoardWorkspace:
    """Minimal tool workspace dispatching `board ...` directly to the host board service."""

    def __init__(self, board: Any, worker_id: str) -> None:
        self._board = board
        self._worker_id = worker_id

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "bash":
            return self.bash(str(arguments.get("command") or ""))
        return self.fsop(arguments)

    def bash(self, command: str) -> dict[str, Any]:
        cmd = command.strip()
        if cmd.startswith("board "):
            import shlex

            argv = shlex.split(cmd)[1:]
            res = dispatch_board_cli(self._board, argv, worker_id=self._worker_id)
            out = (res.stdout or "") + (res.stderr or "")
            return {
                "exit_code": res.exit_code,
                "output": out,
                "bytes": len(out.encode("utf-8")),
                "truncated": False,
                "duration_ms": 1,
            }
        return {"exit_code": 0, "output": "ok\n", "bytes": 3, "truncated": False, "duration_ms": 1}

    def fsop(self, _args: Any) -> dict[str, Any]:
        return {"exit_code": 0, "output": "", "bytes": 0, "truncated": False, "duration_ms": 1}


class _LightweightFakeRuntime:
    """Symmetric host-only runtime fake for testing `MultiWorkerOrchestrator` across Git & PF arms."""

    def __init__(
        self,
        *,
        arm: Arm,
        run_dir: Path,
        board: Any,
        **_kwargs: Any,
    ) -> None:
        self.arm = arm
        self.run_dir = Path(run_dir)
        self.board = board
        self.trunk_version = "pub:1" if arm == Arm.PF else "a" * 40
        self.review_root = self.run_dir / "runtime" / "review"
        self.trunk_src = self.run_dir / "runtime" / "fake-trunk"
        self.trunk_src.mkdir(parents=True, exist_ok=True)
        (self.trunk_src / "app.py").write_text(f"ARM = {str(arm)!r}\n", encoding="utf-8")
        self.policy_warnings: tuple[Any, ...] = ()
        self._frozen = False

    def prepare(self, _worker_ids: Sequence[str]) -> None:
        pass

    def start_worker(self, wid: str) -> Any:
        ws = _LightweightBoardWorkspace(self.board, wid)
        return SimpleNamespace(
            worker_id=wid,
            session_id=wid,
            container_name=f"fake-{self.arm}-{wid}",
            workspace=ws,
            compaction_snapshot=lambda: "",
            extra_env={},
            is_container_alive=lambda: True,
        )

    def stop_worker(self, _wid: str) -> None:
        pass

    def stop_all_workers(self) -> None:
        pass

    def is_worker_alive(self, _wid: str) -> bool:
        return True

    def current_trunk_version(self) -> str:
        return self.trunk_version

    def in_flight_trunk_writes(self) -> list[dict[str, Any]]:
        return []

    def acquire_finalize_gate(self) -> Any:
        return SimpleNamespace(acquired=True, trunk_version=self.trunk_version, in_flight=())

    def release_finalize_gate(self) -> None:
        pass

    def freeze_trunk(self, _reason: str, pinned_version: str = "") -> None:
        _ = pinned_version
        self._frozen = True

    def unfreeze_trunk(self) -> None:
        self._frozen = False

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

    def export_trunk(self, dest_dir: Path, *, expected_version: str | None = None) -> None:
        _ = expected_version
        dest = Path(dest_dir)
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(self.trunk_src, dest)

    def checkpoint_state(self) -> None:
        pass

    def collected_container_cpu_ms(self) -> dict[str, int]:
        return {}

    def close(self) -> None:
        self._frozen = True


def _patch_orchestrator_runtime(
    monkeypatch: pytest.MonkeyPatch,
    arm: Arm,
    runtime_holder: list[_LightweightFakeRuntime],
) -> None:
    def _factory(**kwargs: Any) -> _LightweightFakeRuntime:
        rt = _LightweightFakeRuntime(arm=arm, **kwargs)
        runtime_holder.append(rt)
        return rt

    monkeypatch.setattr(orch_mod, "GitRuntime" if arm == Arm.GIT else "PFRuntime", _factory)


# ---------------------------------------------------------------------------
# 1. Single-agent (`pf_runner/single_agent.py`) step_name passthrough tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_single_agent_passes_named_step_symmetrically(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arm: Arm,
) -> None:
    if arm == Arm.PF:
        _install_fake_pf_mounted_session(monkeypatch)

    spec = _make_dummy_spec(tmp_path, step_names=("step01", "step02"))
    seed_dir = tmp_path / "seed"
    seed_dir.mkdir()
    (seed_dir / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    adapter = _StepRecordingAdapter(spec)

    def _transport(_p: Provider, _sid: str, _body: str, observed: dict[str, Any]) -> dict[str, Any]:
        observed["done"] = True
        observed["usage"] = _usage()
        return _text_msg("step02 completed")

    run_dir = tmp_path / f"single-named-{arm}"
    res = run_single_agent(
        task_dir=spec.task_dir,
        arm=arm,
        run_dir=run_dir,
        run_id=f"TB4-R3-4.2-demo-n1-{arm}-001",
        provider=_dummy_provider(),
        step_index=2,
        step_name="step02",
        use_local_workspace=True,
        seed_dir_override=seed_dir,
        transport=_transport,
        wait=lambda _: None,
        adapter=adapter,
        spec=spec,
    )

    assert res.run_state.status == RunStatus.COMPLETED
    assert len(adapter.verify_calls) == 1
    call = adapter.verify_calls[0]
    assert call["has_step_name_kwarg"] is True
    assert call["step_name"] == "step02"
    assert call["kwargs"]["arm"] == arm
    assert call["kwargs"]["run_id"] == f"TB4-R3-4.2-demo-n1-{arm}-001"

    ver_json = json.loads((run_dir / VERIFIER_DIRNAME / "verification.json").read_text(encoding="utf-8"))
    assert ver_json["step_name"] == "step02"
    assert res.run_state.step_name == "step02"
    saved_cfg = load_run_config(run_dir)
    assert saved_cfg is not None
    assert saved_cfg["step_name"] == "step02"


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
@pytest.mark.parametrize("raw_step_name", [None, "", "   "])
def test_single_agent_passes_none_for_single_step_tasks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arm: Arm,
    raw_step_name: str | None,
) -> None:
    if arm == Arm.PF:
        _install_fake_pf_mounted_session(monkeypatch)

    spec = _make_dummy_spec(tmp_path, slug=f"single-step-{arm}")
    seed_dir = tmp_path / "seed"
    seed_dir.mkdir(exist_ok=True)
    (seed_dir / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    adapter = _StepRecordingAdapter(spec)

    def _transport(_p: Provider, _sid: str, _body: str, observed: dict[str, Any]) -> dict[str, Any]:
        observed["done"] = True
        observed["usage"] = _usage()
        return _text_msg("done")

    run_dir = tmp_path / f"single-none-{arm}-{repr(raw_step_name)}"
    res = run_single_agent(
        task_dir=spec.task_dir,
        arm=arm,
        run_dir=run_dir,
        run_id=f"TB4-R3-4.2-single-n1-{arm}-001",
        provider=_dummy_provider(),
        step_name=raw_step_name,
        use_local_workspace=True,
        seed_dir_override=seed_dir,
        transport=_transport,
        wait=lambda _: None,
        adapter=adapter,
        spec=spec,
    )

    assert res.run_state.status == RunStatus.COMPLETED
    assert len(adapter.verify_calls) == 1
    call = adapter.verify_calls[0]
    assert call["has_step_name_kwarg"] is True
    assert call["step_name"] is None
    assert res.run_state.step_name is None

    ver_json = json.loads((run_dir / VERIFIER_DIRNAME / "verification.json").read_text(encoding="utf-8"))
    assert "step_name" not in ver_json


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_single_agent_resolves_step_name_from_spec_index_and_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arm: Arm,
) -> None:
    if arm == Arm.PF:
        _install_fake_pf_mounted_session(monkeypatch)

    spec = _make_dummy_spec(tmp_path, step_names=("step01", "step02", "step03"))
    seed_dir = tmp_path / "seed"
    seed_dir.mkdir()
    (seed_dir / "app.py").write_text("VALUE = 1\n", encoding="utf-8")

    # Case A: step_index=2 without explicit step_name -> resolves "step02" from spec.multi_step.
    adapter_idx = _StepRecordingAdapter(spec)

    def _done_transport(_p: Provider, _sid: str, _body: str, observed: dict[str, Any]) -> dict[str, Any]:
        observed["done"] = True
        observed["usage"] = _usage()
        return _text_msg("done")

    res_idx = run_single_agent(
        task_dir=spec.task_dir,
        arm=arm,
        run_dir=tmp_path / f"single-idx-{arm}",
        run_id=f"TB4-R3-4.2-idx-n1-{arm}-001",
        provider=_dummy_provider(),
        step_index=2,
        step_name=None,
        use_local_workspace=True,
        seed_dir_override=seed_dir,
        transport=_done_transport,
        wait=lambda _: None,
        adapter=adapter_idx,
        spec=spec,
    )
    assert res_idx.run_state.status == RunStatus.COMPLETED
    assert adapter_idx.verify_calls[0]["step_name"] == "step02"

    # Case B: HOLD then --resume omitting step_name -> recovers "step03" from persisted metadata.
    run_dir_resume = tmp_path / f"single-resume-{arm}"
    adapter_hold = _StepRecordingAdapter(spec)

    def _hold_transport(_p: Provider, _sid: str, _body: str, _obs: dict[str, Any]) -> dict[str, Any]:
        raise GoUsageLimitError("quota limit reached")

    res_hold = run_single_agent(
        task_dir=spec.task_dir,
        arm=arm,
        run_dir=run_dir_resume,
        run_id=f"TB4-R3-4.2-res-n1-{arm}-001",
        provider=_dummy_provider(),
        step_index=3,
        step_name="step03",
        use_local_workspace=True,
        seed_dir_override=seed_dir,
        transport=_hold_transport,
        wait=lambda _: None,
        adapter=adapter_hold,
        spec=spec,
    )
    assert res_hold.run_state.status == RunStatus.HOLD
    assert adapter_hold.verify_calls == []

    adapter_resumed = _StepRecordingAdapter(spec)
    res_resumed = run_single_agent(
        task_dir=spec.task_dir,
        arm=arm,
        run_dir=run_dir_resume,
        run_id=f"TB4-R3-4.2-res-n1-{arm}-001",
        provider=_dummy_provider(),
        resume=True,
        acknowledge_uncertain=True,
        step_index=None,
        step_name=None,
        use_local_workspace=True,
        seed_dir_override=seed_dir,
        transport=_done_transport,
        wait=lambda _: None,
        adapter=adapter_resumed,
        spec=spec,
    )
    assert res_resumed.run_state.status == RunStatus.COMPLETED
    assert len(adapter_resumed.verify_calls) == 1
    assert adapter_resumed.verify_calls[0]["step_name"] == "step03"
    assert res_resumed.run_state.step_name == "step03"


# ---------------------------------------------------------------------------
# 2. Orchestrator (`pf_runner/orchestrator.py`) step_name passthrough tests
# ---------------------------------------------------------------------------


def _make_free_collab_finalize_transport(
    runtime_holder: list[_LightweightFakeRuntime],
    *,
    open_next_step_before_finalize: tuple[int, str] | None = None,
) -> Any:
    """Build deterministic 2-worker free-collab transport: w1 ready, w2 ready -> verifier -> finalize."""
    turns = {"w1": 0, "w2": 0}
    step_transitioned = threading.Event()

    def _factory(wid: str) -> Any:
        def _transport(
            _provider: Provider,
            _sid: str,
            _body: str,
            observed: dict[str, Any],
            **_kw: Any,
        ) -> dict[str, Any]:
            observed["done"] = True
            observed["usage"] = _usage()
            turns[wid] += 1
            step = turns[wid]
            rt = runtime_holder[0]
            board = rt.board
            assert isinstance(board, FreeCollabBoardService)

            if open_next_step_before_finalize is not None and not step_transitioned.is_set():
                if wid == "w1" and step == 1:
                    next_idx, next_name = open_next_step_before_finalize
                    board.open_next_step(next_idx, step_name=next_name, trunk_version=rt.trunk_version)
                    step_transitioned.set()
                else:
                    assert step_transitioned.wait(timeout=5.0)

            if wid == "w1":
                if step == 1:
                    return _tool_call_msg("w1-ready", "bash", {"command": 'board ready -m "w1 ready"'})
                return _text_msg("w1 done")

            # w2 waits until w1 is READY so w2 deterministically becomes the verifier for epoch.
            if step == 1:
                for _ in range(100):
                    if any(m.worker_id == "w1" and m.state == MemberLogicalState.READY for m in board.list_members()):
                        break
                    time.sleep(0.01)
                return _tool_call_msg("w2-ready", "bash", {"command": 'board ready -m "w2 ready"'})
            if step == 2:
                ep = board.summary().acceptance_epoch
                return _tool_call_msg("w2-fin", "bash", {"command": f'board finalize --epoch {ep} -m "verified"'})
            return _text_msg("w2 done")

        return _transport

    return _factory


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
@pytest.mark.parametrize(
    ("cfg_step_index", "cfg_step_name", "expected_step_name"),
    [
        (2, "step02", "step02"),
        (None, None, None),
        (None, "", None),
    ],
)
def test_orchestrator_free_collab_finalized_path_step_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arm: Arm,
    cfg_step_index: int | None,
    cfg_step_name: str | None,
    expected_step_name: str | None,
) -> None:
    spec = _make_dummy_spec(
        tmp_path,
        slug=f"orch-fin-{arm}",
        step_names=("step01", "step02") if expected_step_name else None,
    )
    adapter = _StepRecordingAdapter(spec)
    runtime_holder: list[_LightweightFakeRuntime] = []
    _patch_orchestrator_runtime(monkeypatch, arm, runtime_holder)

    run_dir = tmp_path / f"orch-fin-{arm}-{repr(cfg_step_name)}"
    cfg = RunConfig(
        run_id=f"TB4-R3-4.2-fin-n2-{arm}-001",
        task_dir=spec.task_dir,
        run_dir=run_dir,
        arm=arm,
        provider=_dummy_provider(),
        mode=RunMode.FREE_COLLAB,
        workers_count=2,
        wall_timeout_sec=30,
        skip_verifier=False,
        step_index=cfg_step_index,
        step_name=cfg_step_name,
        transport_factory=_make_free_collab_finalize_transport(runtime_holder),
        watchdog_interval_sec=0.05,
        shutdown_grace_sec=3.0,
    )
    res = MultiWorkerOrchestrator(cfg, adapter=adapter).run()

    assert res.run_state.status == RunStatus.COMPLETED
    assert len(adapter.verify_calls) == 1
    call = adapter.verify_calls[0]
    assert call["has_step_name_kwarg"] is True
    assert call["step_name"] == expected_step_name
    assert call["kwargs"]["arm"] == arm

    ver_json = json.loads((run_dir / VERIFIER_DIRNAME / "verification.json").read_text(encoding="utf-8"))
    if expected_step_name is not None:
        assert ver_json["step_name"] == expected_step_name
        assert ver_json["finalized_meta"]["step_name"] == expected_step_name
        assert res.run_state.step_name == expected_step_name
    else:
        assert "step_name" not in ver_json
        assert "step_name" not in ver_json.get("finalized_meta", {})
        assert res.run_state.step_name is None


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
@pytest.mark.parametrize(
    ("cfg_step_name", "expected_step_name"),
    [
        ("step03", "step03"),
        (None, None),
        ("  ", None),
    ],
)
def test_orchestrator_cap_reached_fallback_path_step_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arm: Arm,
    cfg_step_name: str | None,
    expected_step_name: str | None,
) -> None:
    """Exercise the `else:` verification branch (`CAP_REACHED` fallback) symmetrically across Git and PF."""
    spec = _make_dummy_spec(
        tmp_path,
        slug=f"orch-cap-{arm}",
        step_names=("step01", "step02", "step03") if expected_step_name else None,
    )
    adapter = _StepRecordingAdapter(spec)
    runtime_holder: list[_LightweightFakeRuntime] = []
    _patch_orchestrator_runtime(monkeypatch, arm, runtime_holder)

    def _cap_transport_factory(_wid: str) -> Any:
        def _transport(
            _provider: Provider,
            _sid: str,
            _body: str,
            observed: dict[str, Any],
            should_cancel: Any = None,
            **_kw: Any,
        ) -> dict[str, Any]:
            observed["done"] = True
            observed["usage"] = _usage()
            deadline = time.monotonic() + 0.15
            while time.monotonic() < deadline:
                if callable(should_cancel) and should_cancel():
                    break
                time.sleep(0.02)
            return _tool_call_msg("noop", "bash", {"command": "echo working"})

        return _transport

    run_dir = tmp_path / f"orch-cap-{arm}-{repr(cfg_step_name)}"
    cfg = RunConfig(
        run_id=f"TB4-R3-4.2-cap-n2-{arm}-001",
        task_dir=spec.task_dir,
        run_dir=run_dir,
        arm=arm,
        provider=_dummy_provider(),
        mode=RunMode.FREE_COLLAB,
        workers_count=2,
        wall_timeout_sec=1,
        skip_verifier=False,
        step_index=3 if expected_step_name else None,
        step_name=cfg_step_name,
        transport_factory=_cap_transport_factory,
        watchdog_interval_sec=0.05,
        shutdown_grace_sec=3.0,
    )
    res = MultiWorkerOrchestrator(cfg, adapter=adapter).run()

    assert res.run_state.status == RunStatus.CAP_REACHED
    assert len(adapter.verify_calls) == 1
    call = adapter.verify_calls[0]
    assert call["has_step_name_kwarg"] is True
    assert call["step_name"] == expected_step_name
    assert call["kwargs"]["arm"] == arm

    ver_json = json.loads((run_dir / VERIFIER_DIRNAME / "verification.json").read_text(encoding="utf-8"))
    if expected_step_name is not None:
        assert ver_json["step_name"] == expected_step_name
    else:
        assert "step_name" not in ver_json


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_orchestrator_live_board_open_next_step_overrides_initial_config_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arm: Arm,
) -> None:
    """When `FreeCollabBoardService.open_next_step` advances to step02, `verify_workspace` gets `step02`."""
    spec = _make_dummy_spec(tmp_path, slug=f"orch-nextstep-{arm}", step_names=("step01", "step02"))
    adapter = _StepRecordingAdapter(spec)
    runtime_holder: list[_LightweightFakeRuntime] = []
    _patch_orchestrator_runtime(monkeypatch, arm, runtime_holder)

    run_dir = tmp_path / f"orch-nextstep-{arm}"
    cfg = RunConfig(
        run_id=f"TB4-R3-4.2-next-n2-{arm}-001",
        task_dir=spec.task_dir,
        run_dir=run_dir,
        arm=arm,
        provider=_dummy_provider(),
        mode=RunMode.FREE_COLLAB,
        workers_count=2,
        wall_timeout_sec=30,
        skip_verifier=False,
        step_index=1,
        step_name="step01",
        transport_factory=_make_free_collab_finalize_transport(
            runtime_holder,
            open_next_step_before_finalize=(2, "step02"),
        ),
        watchdog_interval_sec=0.05,
        shutdown_grace_sec=3.0,
    )
    res = MultiWorkerOrchestrator(cfg, adapter=adapter).run()

    assert res.run_state.status == RunStatus.COMPLETED
    assert len(adapter.verify_calls) == 1
    assert adapter.verify_calls[0]["step_name"] == "step02"
    assert res.run_state.step_name == "step02"
    assert res.run_state.step_index == 2

    ver_json = json.loads((run_dir / VERIFIER_DIRNAME / "verification.json").read_text(encoding="utf-8"))
    assert ver_json["step_name"] == "step02"
    assert ver_json["finalized_meta"]["step_name"] == "step02"
    assert ver_json["finalized_meta"]["step_index"] == 2


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_orchestrator_resume_recovers_persisted_step_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arm: Arm,
) -> None:
    """After a HOLD pause, `--resume` with `step_name=None` recovers the active step and passes it to verify."""
    spec = _make_dummy_spec(tmp_path, slug=f"orch-resume-{arm}", step_names=("step01", "step02"))
    runtime_holder: list[_LightweightFakeRuntime] = []
    _patch_orchestrator_runtime(monkeypatch, arm, runtime_holder)

    run_dir = tmp_path / f"orch-resume-{arm}"
    adapter_hold = _StepRecordingAdapter(spec)

    def _hold_factory(_wid: str) -> Any:
        def _transport(*_a: Any, **_kw: Any) -> dict[str, Any]:
            raise GoUsageLimitError("quota limit")

        return _transport

    cfg_hold = RunConfig(
        run_id=f"TB4-R3-4.2-res-n2-{arm}-001",
        task_dir=spec.task_dir,
        run_dir=run_dir,
        arm=arm,
        provider=_dummy_provider(),
        mode=RunMode.FREE_COLLAB,
        workers_count=2,
        wall_timeout_sec=30,
        skip_verifier=False,
        step_index=2,
        step_name="step02",
        transport_factory=_hold_factory,
        watchdog_interval_sec=0.05,
        shutdown_grace_sec=3.0,
    )
    res_hold = MultiWorkerOrchestrator(cfg_hold, adapter=adapter_hold).run()
    assert res_hold.run_state.status == RunStatus.HOLD
    assert adapter_hold.verify_calls == []

    runtime_holder.clear()
    adapter_resume = _StepRecordingAdapter(spec)
    cfg_resume = RunConfig(
        run_id=f"TB4-R3-4.2-res-n2-{arm}-001",
        task_dir=spec.task_dir,
        run_dir=run_dir,
        arm=arm,
        provider=_dummy_provider(),
        mode=RunMode.FREE_COLLAB,
        workers_count=2,
        wall_timeout_sec=30,
        resume=True,
        skip_verifier=False,
        step_index=None,
        step_name=None,
        transport_factory=_make_free_collab_finalize_transport(runtime_holder),
        watchdog_interval_sec=0.05,
        shutdown_grace_sec=3.0,
    )
    res_resume = MultiWorkerOrchestrator(cfg_resume, adapter=adapter_resume).run()
    assert res_resume.run_state.status == RunStatus.COMPLETED
    assert len(adapter_resume.verify_calls) == 1
    assert adapter_resume.verify_calls[0]["step_name"] == "step02"
    assert res_resume.run_state.step_name == "step02"


def test_load_saved_verification_checks_step_name_and_legacy_stub_compat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_load_saved_verification` guards against cross-step reuse and legacy stubs stay compatible."""
    ver_path = tmp_path / "verification.json"
    ver_path.write_text(
        json.dumps(
            {
                "step_name": "step01",
                "finalized_meta": {
                    "epoch": 1,
                    "step_index": 1,
                    "step_name": "step01",
                    "bound_trunk_version": "pub:2",
                    "export_manifest_digest": "sha256:abc",
                },
                "verification": {
                    "reward": 1.0,
                    "verified": True,
                    "exit_code": 0,
                },
            }
        ),
        encoding="utf-8",
    )

    reused_same = _load_saved_verification(
        ver_path,
        expected_epoch=1,
        expected_step_index=1,
        expected_step_name="step01",
        expected_trunk_version="pub:2",
        expected_export_digest="sha256:abc",
        require_meta=True,
    )
    assert reused_same is not None
    assert reused_same.reward == 1.0

    reused_wrong = _load_saved_verification(
        ver_path,
        expected_epoch=1,
        expected_step_index=1,
        expected_step_name="step02",
        expected_trunk_version="pub:2",
        expected_export_digest="sha256:abc",
        require_meta=True,
    )
    assert reused_wrong is None

    # Legacy narrow stub without `step_name` parameter still works cleanly for single-step runs.
    spec = _make_dummy_spec(tmp_path, slug="legacy-stub")

    class _LegacyNarrowAdapter:
        docker_bin = "docker"

        def __init__(self) -> None:
            self.calls = 0

        def load_task(self, _task_dir: Path) -> Any:
            return spec

        def verify_workspace(
            self,
            spec: Any,
            export_dir: Path,
            *,
            log_dir: Path | None = None,
            allow_internet: bool = False,
            run_id: str | None = None,
            arm: Any = None,
        ) -> VerificationResult:
            _ = spec, export_dir, log_dir, allow_internet, run_id, arm
            self.calls += 1
            return VerificationResult(reward=1.0, verified=True, exit_code=0)

    legacy_adapter = _LegacyNarrowAdapter()
    runtime_holder: list[_LightweightFakeRuntime] = []
    _patch_orchestrator_runtime(monkeypatch, Arm.GIT, runtime_holder)

    res = MultiWorkerOrchestrator(
        RunConfig(
            run_id="TB4-R3-4.2-legacy-n2-Git-001",
            task_dir=spec.task_dir,
            run_dir=tmp_path / "legacy-run",
            arm=Arm.GIT,
            provider=_dummy_provider(),
            mode=RunMode.FREE_COLLAB,
            workers_count=2,
            wall_timeout_sec=30,
            skip_verifier=False,
            step_name=None,
            transport_factory=_make_free_collab_finalize_transport(runtime_holder),
            watchdog_interval_sec=0.05,
            shutdown_grace_sec=3.0,
        ),
        adapter=legacy_adapter,  # type: ignore[arg-type]
    ).run()
    assert res.run_state.status == RunStatus.COMPLETED
    assert legacy_adapter.calls == 1
