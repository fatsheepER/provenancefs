"""Unit and integration tests for WP-1 (symmetric single-agent mode) and WP-6 (`orchestrator.py` run_config)."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any

import pytest

import pf_runner.single_agent as single_mod
from pf_core.contracts import (
    BOARD_RPC_DIR,
    BOARD_RPC_SOCK_ENV,
    PF_SHARED_DIR,
    PF_SHARED_DIR_ENV,
    STORE_DB_FILENAME,
)
from pf_core.mount import MountedSession
from pf_core.store import Store
from pf_plugins.harbor.adapter import SeedWorkspaceInfo
from pf_plugins.harbor.docker import ExecResult, ImageRuntimeInfo, MountSpec
from pf_plugins.harbor.results import VerificationResult
from pf_plugins.harbor.spec import HarborTaskSpec, load_task_spec
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    PF_STATE_DIRNAME,
    RUN_CONFIG_FILENAME,
    RUN_CONFIG_WP6_FIELDS,
    RUN_STATE_FILENAME,
    SESSION_DB_FILENAME,
    SUMMARY_FILENAME,
    WORKERS_DIRNAME,
    Arm,
    PauseReason,
    RunMode,
    RunStatus,
    WorkerStatus,
)
from pf_runner.host_provider import GoUsageLimitError, Provider
from pf_runner.orchestrator import MultiWorkerOrchestrator, RunConfig
from pf_runner.single_agent import (
    FINAL_WORKSPACE_DIRNAME,
    SINGLE_AGENT_WORKER_ID,
    SingleAgentConfig,
    SingleAgentResult,
    run_single_agent,
)
from pf_runner.single_prompts import ORIGINAL_TASK_HEADER

pytestmark = pytest.mark.real_stack

REAL_NATIVE_BIN_DIR = Path("/home/feiyang/codes/provenancefs/native/build")


def _make_task_dir(base: Path, *, slug: str = "demo-single-task") -> Path:
    task_dir = base / slug
    (task_dir / "environment").mkdir(parents=True, exist_ok=True)
    (task_dir / "tests").mkdir(parents=True, exist_ok=True)
    (task_dir / "task.toml").write_text(
        'version = "1.0"\n'
        'artifacts = ["/app/answer.txt"]\n'
        "[metadata]\n"
        f'name = "{slug}"\n'
        "[environment]\n"
        "build_timeout_sec = 60.0\n"
        "[verifier]\n"
        "timeout_sec = 60.0\n",
        encoding="utf-8",
    )
    (task_dir / "instruction.md").write_text(
        "Implement `answer.txt` containing `solved` in `/app`.\n",
        encoding="utf-8",
    )
    (task_dir / "environment" / "Dockerfile").write_text(
        "FROM alpine:3.20\nWORKDIR /app\n",
        encoding="utf-8",
    )
    return task_dir


def _make_spec(task_dir: Path, *, slug: str = "demo-single-task", workdir: str = "/app") -> HarborTaskSpec:
    _ = slug, workdir
    return load_task_spec(task_dir)


def _make_stub_native_bins(base: Path) -> Path:
    bin_dir = base / "stub-native-bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    for name in ("pf", "board", "pf-fsop", "pf-trace"):
        p = bin_dir / name
        p.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        os.chmod(p, 0o755)
    return bin_dir


def _make_seed_dir(base: Path, *, with_node_modules: bool = False) -> Path:
    seed = base / "seed-src"
    seed.mkdir(parents=True, exist_ok=True)
    (seed / "README.md").write_text("initial seed\n", encoding="utf-8")
    (seed / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    if with_node_modules:
        nm = seed / "node_modules" / "pkg"
        nm.mkdir(parents=True, exist_ok=True)
        (nm / "index.js").write_text("module.exports = 42;\n", encoding="utf-8")
    return seed


def _mock_provider(*, model: str = "deepseek-v4.1-flash", provider: str = "opencode") -> Provider:
    return Provider(
        provider=provider,
        endpoint="https://example.invalid/v1/chat/completions",
        api_key_env="DUMMY_API_KEY",
        model=model,
        protocol="chat_completions",
        context_window=64_000,
        max_output_tokens=4_096,
        token_fuse=10_000_000,
    )


def _chat_text_response(
    observed: dict[str, Any],
    text: str,
    *,
    prompt_tokens: int = 100,
    completion_tokens: int = 20,
) -> dict[str, Any]:
    observed["http_status"] = 200
    observed["done"] = True
    observed["finish"] = "stop"
    observed["usage"] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    return {"role": "assistant", "content": text}


def _chat_tool_response(
    observed: dict[str, Any],
    tool_id: str,
    name: str,
    arguments: dict[str, Any],
    *,
    prompt_tokens: int = 120,
    completion_tokens: int = 30,
) -> dict[str, Any]:
    observed["http_status"] = 200
    observed["done"] = True
    observed["finish"] = "tool_calls"
    observed["usage"] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": tool_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        ],
    }


class _DirectLocalFileWorkspace:
    """Lightweight deterministic tool workspace editing a real host workspace root directly."""

    def __init__(self, root: Path, *, snapshot_fn: Any = None) -> None:
        self.root = Path(root).resolve()
        self._snapshot_fn = snapshot_fn
        self.identity = {"kind": "direct_local", "workdir": str(self.root)}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def compaction_status(self) -> str:
        return self._snapshot_fn() if callable(self._snapshot_fn) else ""

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, dict(arguments)))
        if name == "write_file":
            rel = str(arguments["path"]).lstrip("/")
            target = self.root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(str(arguments["content"]), encoding="utf-8")
            return {"outcome": "ok", "path": rel}
        if name == "read_file":
            rel = str(arguments["path"]).lstrip("/")
            target = self.root / rel
            return {"outcome": "ok", "content": target.read_text(encoding="utf-8")}
        return {"outcome": "ok"}


class _FakeAgentContainer:
    """Fake container recording exec/remove calls for Docker wiring tests."""

    def __init__(self, container_id: str, name: str) -> None:
        self.container_id = container_id
        self.name = name
        self.exec_calls: list[tuple[list[str], str | None]] = []
        self.removed = False

    def exec(
        self,
        argv: list[str],
        *,
        user: str | None = None,
        timeout_sec: float | None = None,
    ) -> ExecResult:
        _ = timeout_sec
        self.exec_calls.append((list(argv), user))
        return ExecResult(exit_code=0, stdout="", stderr="", timed_out=False, duration_ms=1)

    def remove(self, *, force: bool = True) -> None:
        _ = force
        self.removed = True


class _FakeHarborAdapter:
    """Fake HarborAdapter capturing container launch kwargs & verifier calls without Docker."""

    def __init__(self, spec: HarborTaskSpec, seed_src: Path, *, uid: int = 0, gid: int = 0) -> None:
        self.spec = spec
        self.seed_src = seed_src
        self.docker_bin = "docker"
        self.runtime_info = ImageRuntimeInfo(
            image="fake-agent:latest",
            workdir=spec.workdir,
            user_spec="0:0" if uid == 0 else f"{uid}:{gid}",
            uid=uid,
            gid=gid,
            username="root" if uid == 0 else "agent",
            workdir_mode=0o755,
            workdir_uid=uid,
            workdir_gid=gid,
            protected_paths=(),
        )
        self.started_containers: list[dict[str, Any]] = []
        self.verified_dirs: list[Path] = []
        self.containers: list[_FakeAgentContainer] = []

    def load_task(self, _task_dir: Path | str) -> HarborTaskSpec:
        return self.spec

    def ensure_agent_image(self, _spec: HarborTaskSpec, *, rebuild: bool = False) -> str:
        _ = rebuild
        return "fake-agent:latest"

    def inspect_agent_runtime(self, _image: str, *, workdir: str) -> ImageRuntimeInfo:
        _ = workdir
        return self.runtime_info

    def prepare_anti_cheat_mounts(self, _runtime_info: ImageRuntimeInfo) -> tuple[MountSpec, ...]:
        return ()

    def extract_seed_workspace(
        self,
        spec: HarborTaskSpec,
        dest_dir: Path,
        *,
        image: str | None = None,
    ) -> SeedWorkspaceInfo:
        single_mod._copy_workspace_tree(self.seed_src, dest_dir)
        return SeedWorkspaceInfo(
            dest_dir=dest_dir,
            image=image or "fake-agent:latest",
            workdir=spec.workdir,
            runtime_info=self.runtime_info,
            extracted_entries=2,
            skipped_protected_relpaths=(),
            anti_cheat_mounts=(),
        )

    def start_agent_container(
        self,
        spec: HarborTaskSpec,
        workspace_dir: Path,
        **kwargs: Any,
    ) -> _FakeAgentContainer:
        ctr = _FakeAgentContainer(
            container_id=f"fake-cid-{len(self.containers) + 1}",
            name=str(kwargs.get("container_name") or "fake-ctr"),
        )
        self.containers.append(ctr)
        self.started_containers.append(
            {
                "spec": spec,
                "workspace_dir": Path(workspace_dir),
                "container": ctr,
                **kwargs,
            }
        )
        return ctr

    def verify_workspace(
        self,
        spec: HarborTaskSpec,
        workspace_dir: Path,
        **kwargs: Any,
    ) -> VerificationResult:
        _ = spec, kwargs
        self.verified_dirs.append(Path(workspace_dir))
        answer_path = Path(workspace_dir) / "answer.txt"
        ok = answer_path.is_file() and answer_path.read_text(encoding="utf-8").strip() == "solved"
        return VerificationResult(
            reward=1.0 if ok else 0.0,
            verified=True,
            exit_code=0 if ok else 1,
        )


# ---------------------------------------------------------------------------
# 1. Git arm: zero board, direct live export (0 git commits), WP-6 artifacts
# ---------------------------------------------------------------------------


def test_single_agent_git_arm_direct_export_and_wp6_metadata(tmp_path: Path) -> None:
    task_dir = _make_task_dir(tmp_path)
    spec = _make_spec(task_dir)
    seed_src = _make_seed_dir(tmp_path)
    stub_bins = _make_stub_native_bins(tmp_path)
    run_dir = tmp_path / "run-single-git"

    observed_running_states: list[dict[str, Any]] = []
    call_idx = 0

    def _transport(provider: Provider, session_id: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal call_idx
        _ = provider, session_id, observed
        parsed_body = json.loads(body)
        # Verify strictly symmetric single-agent system prompt (zero board / [INTEGRATION] / forced commit).
        sys_content = parsed_body["messages"][0]["content"]
        assert "Workspace Tool Reference (Git)" in sys_content
        assert "board finalize" not in sys_content
        assert "[INTEGRATION]" not in sys_content
        assert "committing or pushing is optional" in sys_content

        call_idx += 1
        if call_idx == 1:
            return _chat_tool_response(observed, "tc1", "write_file", {"path": "answer.txt", "content": "solved\n"})
        # Capture live run_state.json written by on_progress during run_session!
        live_state_path = run_dir / RUN_STATE_FILENAME
        if live_state_path.is_file():
            observed_running_states.append(json.loads(live_state_path.read_text(encoding="utf-8")))
        return _chat_text_response(observed, "Done without committing.")

    # Use a workspace wired directly to the initialized Git worktree!
    wt_dir = run_dir / "git-state" / "worktrees" / SINGLE_AGENT_WORKER_ID
    ws = _DirectLocalFileWorkspace(wt_dir)

    result = run_single_agent(
        task_dir,
        Arm.GIT,
        run_dir,
        run_id="TB4-R1-5.1-Git-001",
        model="deepseek-v4.1-flash",
        provider=_mock_provider(),
        native_bin_dir=stub_bins,
        use_local_workspace=True,
        seed_dir_override=seed_src,
        workspace_override=ws,
        spec=spec,
        transport=_transport,
        verifier_fn=lambda d: VerificationResult(
            reward=1.0 if (d / "answer.txt").read_text(encoding="utf-8").strip() == "solved" else 0.0,
            verified=True,
            exit_code=0,
        ),
        git_commit_short="d61d2a6",
        git_dirty=False,
    )

    assert isinstance(result, SingleAgentResult)
    assert result.arm == Arm.GIT
    assert result.run_state.mode == RunMode.SINGLE
    assert result.run_state.status == RunStatus.COMPLETED
    assert result.run_state.workers_count == 1
    assert len(result.run_state.workers) == 1
    assert result.run_state.workers[0].worker_id == "w1"
    assert result.run_state.workers[0].status == WorkerStatus.DONE
    assert result.turns == 2
    assert result.verification is not None
    assert result.verification.reward == 1.0

    # Zero board artifacts anywhere!
    assert not (run_dir / BOARD_DB_FILENAME).exists()
    assert not (run_dir / "runtime" / "board-rpc").exists()
    assert not (run_dir / "runtime" / "bin" / "board").exists()
    assert not (run_dir / "runtime" / "bin" / "pf").exists()
    assert not (run_dir / "runtime" / "bin" / "pf-trace").exists()

    # Live uncommitted edit exported directly to final-workspace/ (with .git excluded).
    final_ws = run_dir / FINAL_WORKSPACE_DIRNAME
    assert result.final_workspace_dir == final_ws
    assert (final_ws / "README.md").read_text(encoding="utf-8") == "initial seed\n"
    assert (final_ws / "answer.txt").read_text(encoding="utf-8") == "solved\n"
    assert not (final_ws / ".git").exists()

    # Real-time run_state.json was updated during execution!
    assert observed_running_states
    assert observed_running_states[-1]["status"] == "running"
    assert observed_running_states[-1]["mode"] == "single"
    assert observed_running_states[-1]["workers"][0]["turns"] >= 1

    # WP-6 run_config.json schema & values.
    run_cfg = json.loads((run_dir / RUN_CONFIG_FILENAME).read_text(encoding="utf-8"))
    for field_name in RUN_CONFIG_WP6_FIELDS:
        assert field_name in run_cfg, f"Missing WP-6 run_config.json field: {field_name}"
    assert run_cfg["mode"] == "single"
    assert run_cfg["workers_count"] == 1
    assert run_cfg["checkpoint_dir"] is None
    assert run_cfg["arm"] == "git"
    assert run_cfg["git_commit_short"] == "d61d2a6"

    # verifier/verification.json & summary.json written cleanly.
    ver_json = json.loads((run_dir / "verifier" / "verification.json").read_text(encoding="utf-8"))
    assert ver_json["verification"]["reward"] == 1.0
    summary_json = json.loads((run_dir / SUMMARY_FILENAME).read_text(encoding="utf-8"))
    assert summary_json["mode"] == "single"
    assert summary_json["arm"] == "git"
    assert summary_json["workers_count"] == 1
    assert summary_json["outcome"]["reward"] == 1.0
    assert summary_json["collaboration"]["board_posts"] == 0

    # Pinned task context persisted in workers/w1/session.sqlite3!
    sdb = run_dir / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME
    conn = sqlite3.connect(str(sdb))
    try:
        saved_state = json.loads(conn.execute("SELECT state FROM checkpoint WHERE id=1").fetchone()[0])
    finally:
        conn.close()
    assert isinstance(saved_state.get("pinned_task_context"), str)
    assert saved_state["pinned_task_context"].startswith(ORIGINAL_TASK_HEADER)
    assert "answer.txt" in saved_state["pinned_task_context"]


# ---------------------------------------------------------------------------
# 2. PF arm Docker wiring: WP-3 at_base_runner, WP-4 passthrough & skip_prefixes,
#    zero board/shared mounts, live FUSE freeze export, root-owned chown cleanup
# ---------------------------------------------------------------------------


def test_single_agent_pf_arm_docker_wiring_wp3_wp4_and_direct_export(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_dir = _make_task_dir(tmp_path)
    spec = _make_spec(task_dir, workdir="/app")
    seed_src = _make_seed_dir(tmp_path, with_node_modules=True)
    stub_bins = _make_stub_native_bins(tmp_path)
    run_dir = tmp_path / "run-single-pf-docker"

    adapter = _FakeHarborAdapter(spec, seed_src, uid=0, gid=0)
    monkeypatch.setattr(single_mod, "is_user_allow_other_enabled", lambda: True)
    monkeypatch.setattr(single_mod, "inspect_image_default_path", lambda *_a, **_kw: "/usr/bin:/bin")

    # Fake MountedSession that populates mountpoint from publication #1 so direct export works without FUSE daemon.
    mounted_events: list[str] = []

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
            mounted_events.append("init")

        def start(self) -> None:
            mounted_events.append("start")
            self.mountpoint.mkdir(parents=True, exist_ok=True)
            # Materialize seed file into mountpoint so live edits & freeze export can be verified.
            (self.mountpoint / "README.md").write_text("initial seed\n", encoding="utf-8")

        def current_workspace(self, session, **params):
            assert session == self.session_id
            return {}  # This mount double never buffers writes.

        def freeze(self) -> None:
            mounted_events.append("freeze")

        def stop(self) -> None:
            mounted_events.append("stop")

    monkeypatch.setattr(single_mod, "MountedSession", _FakeMountedSession)

    # Capture ValidationRunner and ContainerToolWorkspace instantiations!
    created_runners: list[dict[str, Any]] = []
    real_vr = single_mod.ValidationRunner

    class _SpyValidationRunner(real_vr):  # type: ignore[misc]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            created_runners.append({"args": args, "kwargs": dict(kwargs), "instance": self})

    monkeypatch.setattr(single_mod, "ValidationRunner", _SpyValidationRunner)

    captured_ctw: list[dict[str, Any]] = []
    mountpoint_ref = run_dir / PF_STATE_DIRNAME / "mounts" / "w1"

    class _SpyContainerToolWorkspace:
        def __init__(self, container_id: str, **kwargs: Any) -> None:
            self.container_id = container_id
            self.kwargs = kwargs
            self.identity = {"kind": "container", "container_id": container_id, "workdir": kwargs["workdir"]}
            captured_ctw.append({"container_id": container_id, "kwargs": dict(kwargs)})

        def compaction_status(self) -> str:
            cb = self.kwargs.get("snapshot_callback")
            return cb() if callable(cb) else ""

        def configure_cancellation(self, **_kwargs: Any) -> None:
            return None

        def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
            if name == "write_file":
                rel = str(arguments["path"]).lstrip("/")
                target = mountpoint_ref / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(str(arguments["content"]), encoding="utf-8")
                return {"outcome": "ok", "path": rel}
            return {"outcome": "ok"}

    monkeypatch.setattr(single_mod, "ContainerToolWorkspace", _SpyContainerToolWorkspace)

    # Spy on _chown_root_owned_best_effort to verify WP-4 passthrough teardown cleanup!
    chown_calls: list[tuple[Any, tuple[str, ...], bool]] = []

    def _spy_chown_root(ctr: Any, targets: Any, *args: Any, **kwargs: Any) -> bool:
        _ = args
        chown_calls.append((ctr, tuple(targets), bool(kwargs.get("runs_as_root", False))))
        return True

    monkeypatch.setattr(single_mod, "_chown_root_owned_best_effort", _spy_chown_root)

    turn = 0

    def _transport(provider: Provider, session_id: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal turn
        _ = provider, session_id, observed
        parsed = json.loads(body)
        sys_msg = parsed["messages"][0]["content"]
        assert "Workspace Tool Reference (PF)" in sys_msg
        assert "board finalize" not in sys_msg
        assert "[INTEGRATION]" not in sys_msg
        assert "publishing is optional" in sys_msg

        turn += 1
        if turn == 1:
            return _chat_tool_response(observed, "tc-pf-1", "write_file", {"path": "answer.txt", "content": "solved\n"})
        return _chat_text_response(observed, "Finished PF single-agent run with 0 publishes.")

    captured_live_snapshots: list[str] = []

    def _on_ready(ws_obj: Any) -> None:
        captured_live_snapshots.append(ws_obj.compaction_status())

    result = run_single_agent(
        task_dir,
        Arm.PF,
        run_dir,
        run_id="TB4-R1-5.1-PF-001",
        model="deepseek-v4.1-flash",
        provider=_mock_provider(),
        native_bin_dir=stub_bins,
        adapter=adapter,  # type: ignore[arg-type]
        spec=spec,
        host_user_fallback=False,
        transport=_transport,
        on_workspace_ready=_on_ready,
        git_commit_short="d61d2a6",
        git_dirty=False,
    )

    assert result.run_state.status == RunStatus.COMPLETED
    assert result.run_state.mode == RunMode.SINGLE
    assert result.verification is not None
    assert result.verification.reward == 1.0
    assert result.final_workspace_dir == run_dir / FINAL_WORKSPACE_DIRNAME
    assert (run_dir / FINAL_WORKSPACE_DIRNAME / "answer.txt").read_text(encoding="utf-8") == "solved\n"

    # Zero board artifacts, zero PF_SHARED_DIR mount/env!
    assert not (run_dir / BOARD_DB_FILENAME).exists()
    assert not (run_dir / "runtime" / "bin" / "board").exists()
    assert (run_dir / "runtime" / "bin" / "pf").is_file()
    assert (run_dir / "runtime" / "bin" / "pf-fsop").is_file()
    assert (run_dir / "runtime" / "bin" / "pf-trace").is_file()

    assert len(adapter.started_containers) == 1
    ctr_call = adapter.started_containers[0]
    mount_targets = [m.target for m in ctr_call["extra_mounts"]]
    assert BOARD_RPC_DIR not in mount_targets
    assert PF_SHARED_DIR not in mount_targets
    assert "/app/node_modules" in mount_targets  # WP-4 passthrough dep mount!
    assert BOARD_RPC_SOCK_ENV not in ctr_call["extra_env"]
    assert PF_SHARED_DIR_ENV not in ctr_call["extra_env"]

    # WP-3: at_base_runner passed to BOTH rpc_runner and tool_runner!
    # WP-4: trace_skip_prefixes passed to BOTH ValidationRunners AND ContainerToolWorkspace!
    assert len(created_runners) == 2
    for vr_rec in created_runners:
        assert callable(vr_rec["kwargs"].get("at_base_runner"))
        assert "/app/node_modules" in vr_rec["kwargs"].get("trace_skip_prefixes", ())
    assert len(captured_ctw) == 1
    assert "/app/node_modules" in captured_ctw[0]["kwargs"].get("trace_skip_prefixes", ())
    assert captured_ctw[0]["kwargs"].get("trace_enabled") is True

    # WP-4 teardown: _chown_root_owned_best_effort called on passthrough target, container removed,
    # FUSE frozen BEFORE export and stopped cleanly!
    assert chown_calls
    assert "/app/node_modules" in chown_calls[0][1]
    assert chown_calls[0][2] is True
    assert adapter.containers[0].removed is True
    assert mounted_events[:2] == ["init", "start"]
    assert mounted_events[-2:] == ["freeze", "stop"]

    # PF store has publication #1 only (0 pf publish calls!) and session w1 exists.
    with Store(run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME) as st:
        pub_cnt = st.db.execute("SELECT COUNT(*) FROM publications").fetchone()[0]
        assert pub_cnt == 1
        sess_row = st.db.execute("SELECT id FROM sessions WHERE id = 'w1'").fetchone()
        assert sess_row is not None

    # Compaction snapshot captured while live works cleanly with board_list_fn=None.
    assert len(captured_live_snapshots) == 1
    snap = captured_live_snapshots[0]
    assert "PF" in snap or "status" in snap.lower()
    assert "board" not in snap.lower()


# ---------------------------------------------------------------------------
# 3. Git arm Docker wiring: GitRpcServer, NO pf/pf-trace/board, error teardown
# ---------------------------------------------------------------------------


def test_single_agent_git_arm_docker_wiring_and_error_teardown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_dir = _make_task_dir(tmp_path)
    spec = _make_spec(task_dir, workdir="/app")
    seed_src = _make_seed_dir(tmp_path)
    stub_bins = _make_stub_native_bins(tmp_path)
    run_dir = tmp_path / "run-single-git-docker-err"

    adapter = _FakeHarborAdapter(spec, seed_src, uid=0, gid=0)
    monkeypatch.setattr(single_mod, "inspect_image_default_path", lambda *_a, **_kw: "/usr/bin:/bin")

    class _StubCtw:
        def __init__(self, container_id: str, **kwargs: Any) -> None:
            self.container_id = container_id
            self.kwargs = kwargs
            self.identity = {"kind": "container", "container_id": container_id, "workdir": kwargs["workdir"]}

        def configure_cancellation(self, **_kwargs: Any) -> None:
            return None

    monkeypatch.setattr(single_mod, "ContainerToolWorkspace", _StubCtw)

    def _boom_run_session(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("simulated crash during session")

    monkeypatch.setattr(single_mod, "run_session", _boom_run_session)

    with pytest.raises(RuntimeError, match="simulated crash"):
        run_single_agent(
            task_dir,
            Arm.GIT,
            run_dir,
            run_id="TB4-R1-5.1-Git-002",
            model="deepseek-v4.1-flash",
            provider=_mock_provider(),
            native_bin_dir=stub_bins,
            adapter=adapter,  # type: ignore[arg-type]
            spec=spec,
            host_user_fallback=False,
        )

    # Strict bin hygiene on Git arm: pf-fsop + .git-rpc + git shim ONLY (NO board, NO pf, NO pf-trace).
    bin_dir = run_dir / "runtime" / "bin"
    assert (bin_dir / "pf-fsop").is_file()
    assert (bin_dir / ".git-rpc").is_file()
    assert (bin_dir / "git").is_file()
    assert not (bin_dir / "board").exists()
    assert not (bin_dir / "pf").exists()
    assert not (bin_dir / "pf-trace").exists()

    # Container mounts have NO board-rpc and container was force-removed in finally!
    assert len(adapter.started_containers) == 1
    mount_targets = [m.target for m in adapter.started_containers[0]["extra_mounts"]]
    assert BOARD_RPC_DIR not in mount_targets
    assert BOARD_RPC_SOCK_ENV not in adapter.started_containers[0]["extra_env"]
    assert adapter.containers[0].removed is True

    # Fatal error persisted FAILED in run_state.json!
    saved_state = json.loads((run_dir / RUN_STATE_FILENAME).read_text(encoding="utf-8"))
    assert saved_state["status"] == "failed"
    assert saved_state["mode"] == "single"
    assert saved_state["workers"][0]["status"] == "failed"


# ---------------------------------------------------------------------------
# 4. --resume in-place continuation after wall_timeout with drift warnings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_single_agent_resume_in_place_after_wall_timeout_and_drift_warnings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arm: Arm,
) -> None:
    task_dir = _make_task_dir(tmp_path)
    spec = _make_spec(task_dir)
    seed_src = _make_seed_dir(tmp_path)
    stub_bins = _make_stub_native_bins(tmp_path)
    run_dir = tmp_path / f"run-resume-{arm.value}"

    # For PF arm local test, stub MountedSession to back onto a persistent host dir in pf-state/
    # so we test in-place preservation without requiring FUSE daemon privileges.
    if arm == Arm.PF:
        live_backing = run_dir / PF_STATE_DIRNAME / "live-backing"

        class _PersistentMountedSession(MountedSession):
            def __init__(self, store_db_path: Path, session_id: str, mountpoint: Path, **kwargs: Any) -> None:
                self.mountpoint = Path(mountpoint)
                self.control_sock = kwargs.get("control_sock")
                self._store_db = Path(store_db_path)

            def start(self) -> None:
                live_backing.mkdir(parents=True, exist_ok=True)
                if not (live_backing / "README.md").exists():
                    (live_backing / "README.md").write_text("initial seed\n", encoding="utf-8")
                if self.mountpoint.exists() and not self.mountpoint.is_symlink():
                    self.mountpoint.rmdir()
                if not self.mountpoint.exists():
                    os.symlink(live_backing, self.mountpoint)

            def freeze(self) -> None:
                return None

            def stop(self) -> None:
                if self.mountpoint.is_symlink():
                    self.mountpoint.unlink()

        monkeypatch.setattr(single_mod, "MountedSession", _PersistentMountedSession)
        ws_root = live_backing
    else:
        ws_root = run_dir / "git-state" / "worktrees" / "w1"

    # Segment 1: turn 1 writes partial.txt, then hits wall_timeout before turn 2!
    seg1_calls = 0

    def _transport_seg1(provider: Provider, session_id: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal seg1_calls
        _ = provider, session_id, body, observed
        seg1_calls += 1
        if seg1_calls == 1:
            return _chat_tool_response(observed, "tc-r1", "write_file", {"path": "partial.txt", "content": "step1\n"})
        # Simulate slow tool turn exceeding tiny wall_timeout_sec so host_loop pauses cleanly at wall_timeout!
        import time

        time.sleep(0.15)
        return _chat_tool_response(observed, "tc-r1b", "read_file", {"path": "README.md"})

    ws1 = _DirectLocalFileWorkspace(ws_root)
    res1 = run_single_agent(
        task_dir,
        arm,
        run_dir,
        run_id=f"TB4-R1-5.2-{arm.value.upper()}-001",
        model="deepseek-v4.1-flash",
        provider=_mock_provider(model="deepseek-v4.1-flash"),
        native_bin_dir=stub_bins,
        use_local_workspace=True,
        seed_dir_override=seed_src,
        workspace_override=ws1,
        spec=spec,
        wall_timeout_sec=0.05,
        skip_verifier=True,
        transport=_transport_seg1,
        git_commit_short="1111111",
        git_dirty=False,
    )

    assert res1.run_state.status == RunStatus.CAP_REACHED
    assert res1.run_state.pause_reason == PauseReason.WALL_TIMEOUT
    assert (ws_root / "partial.txt").read_text(encoding="utf-8") == "step1\n"

    # Segment 2: resume with drifted git_commit_short AND drifted model -> warn-only (NEVER blocks!),
    # preserves partial.txt & session history (no duplicate task prompt!), completes with answer.txt!
    seg2_bodies: list[dict[str, Any]] = []
    seg2_calls = 0

    def _transport_seg2(provider: Provider, session_id: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal seg2_calls
        _ = provider, session_id, observed
        seg2_bodies.append(json.loads(body))
        seg2_calls += 1
        if seg2_calls == 1:
            return _chat_tool_response(observed, "tc-r2", "write_file", {"path": "answer.txt", "content": "solved\n"})
        return _chat_text_response(observed, "Completed on resume!")

    ws2 = _DirectLocalFileWorkspace(ws_root)
    res2 = run_single_agent(
        task_dir,
        arm,
        run_dir,
        run_id=f"TB4-R1-5.2-{arm.value.upper()}-001",
        model="deepseek-v4.1-alt",
        provider=_mock_provider(model="deepseek-v4.1-alt"),
        native_bin_dir=stub_bins,
        use_local_workspace=True,
        seed_dir_override=seed_src,
        workspace_override=ws2,
        spec=spec,
        wall_timeout_sec=30.0,
        resume=True,
        skip_verifier=False,
        verifier_fn=lambda d: VerificationResult(
            reward=1.0
            if (d / "partial.txt").is_file() and (d / "answer.txt").read_text(encoding="utf-8").strip() == "solved"
            else 0.0,
            verified=True,
            exit_code=0,
        ),
        transport=_transport_seg2,
        git_commit_short="2222222",
        git_dirty=False,
    )

    assert res2.run_state.status == RunStatus.COMPLETED
    assert res2.verification is not None
    assert res2.verification.reward == 1.0
    assert (run_dir / FINAL_WORKSPACE_DIRNAME / "partial.txt").read_text(encoding="utf-8") == "step1\n"
    assert (run_dir / FINAL_WORKSPACE_DIRNAME / "answer.txt").read_text(encoding="utf-8") == "solved\n"

    # Drift warnings recorded without blocking!
    warn_codes = {w.code for w in res2.warnings}
    assert "git_commit_drift" in warn_codes
    assert "model_config_drift" in warn_codes

    # Verify original task prompt was NOT duplicated on resume!
    first_resumed_msgs = seg2_bodies[0]["messages"]
    task_user_msgs = [
        m for m in first_resumed_msgs if m.get("role") == "user" and "# Task: demo-single-task" in str(m.get("content", ""))
    ]
    assert len(task_user_msgs) == 1

    # Original wall_timeout_sec preserved & last_resume_wall_timeout_sec recorded in run_config.json!
    cfg_after = json.loads((run_dir / RUN_CONFIG_FILENAME).read_text(encoding="utf-8"))
    assert cfg_after["mode"] == "single"
    assert cfg_after["wall_timeout_sec"] == 1  # ceil(0.05) from segment 1 preserved
    assert cfg_after["last_resume_wall_timeout_sec"] == 30


# ---------------------------------------------------------------------------
# 5. HOLD (usage_limit) & TOKEN_FUSE (max_total_tokens) clean flush
# ---------------------------------------------------------------------------


def test_single_agent_hold_on_usage_limit(tmp_path: Path) -> None:
    task_dir = _make_task_dir(tmp_path)
    spec = _make_spec(task_dir)
    seed_src = _make_seed_dir(tmp_path)
    stub_bins = _make_stub_native_bins(tmp_path)
    run_dir = tmp_path / "run-hold"

    def _usage_limit_transport(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise GoUsageLimitError("quota exhausted")

    wt_dir = run_dir / "git-state" / "worktrees" / "w1"
    res = run_single_agent(
        task_dir,
        Arm.GIT,
        run_dir,
        run_id="TB4-R1-5.3-Git-001",
        provider=_mock_provider(),
        native_bin_dir=stub_bins,
        use_local_workspace=True,
        seed_dir_override=seed_src,
        workspace_override=_DirectLocalFileWorkspace(wt_dir),
        spec=spec,
        transport=_usage_limit_transport,
    )

    assert res.run_state.status == RunStatus.HOLD
    assert res.run_state.pause_reason == PauseReason.USAGE_LIMIT
    assert res.run_state.workers[0].status == WorkerStatus.HOLD
    assert res.final_workspace_dir is None
    assert (run_dir / SUMMARY_FILENAME).is_file()
    assert (run_dir / RUN_CONFIG_FILENAME).is_file()


def test_single_agent_pauses_cleanly_on_max_total_tokens(tmp_path: Path) -> None:
    task_dir = _make_task_dir(tmp_path)
    spec = _make_spec(task_dir)
    seed_src = _make_seed_dir(tmp_path)
    stub_bins = _make_stub_native_bins(tmp_path)
    run_dir = tmp_path / "run-token-fuse"

    calls = 0

    def _big_token_transport(
        _provider: Provider,
        _session_id: str,
        _body: str,
        observed: dict[str, Any],
    ) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return _chat_tool_response(
            observed,
            f"tc-{calls}",
            "write_file",
            {"path": f"f{calls}.txt", "content": "hi\n"},
            prompt_tokens=400,
            completion_tokens=200,
        )

    wt_dir = run_dir / "git-state" / "worktrees" / "w1"
    res = run_single_agent(
        task_dir,
        Arm.GIT,
        run_dir,
        run_id="TB4-R1-5.3-Git-002",
        provider=_mock_provider(),
        native_bin_dir=stub_bins,
        use_local_workspace=True,
        seed_dir_override=seed_src,
        workspace_override=_DirectLocalFileWorkspace(wt_dir),
        spec=spec,
        max_total_tokens=500,
        transport=_big_token_transport,
    )

    assert calls == 1
    assert res.run_state.status == RunStatus.PAUSED
    assert res.run_state.pause_reason == PauseReason.TOKEN_FUSE
    assert res.total_tokens >= 500


# ---------------------------------------------------------------------------
# 6. WP-6: orchestrator.py persists mode="track-a" and checkpoint_dir=None
# ---------------------------------------------------------------------------


def test_orchestrator_run_config_persists_track_a_mode_and_wp6_fields(tmp_path: Path) -> None:
    task_dir = _make_task_dir(tmp_path)
    run_dir = tmp_path / "run-track-a-cfg"
    cfg = RunConfig(
        task_dir=task_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        run_id="TB4-R1-4.2-PF-001",
        provider=_mock_provider(),
        workers_count=3,
        repo_root=str(tmp_path),
        git_commit_short="d61d2a6",
        git_dirty=False,
    )
    orch = MultiWorkerOrchestrator(cfg)
    orch._persist_state(status=RunStatus.RUNNING)

    saved_cfg = json.loads((run_dir / RUN_CONFIG_FILENAME).read_text(encoding="utf-8"))
    for field_name in RUN_CONFIG_WP6_FIELDS:
        assert field_name in saved_cfg, f"Missing WP-6 field {field_name} in orchestrator run_config.json"
    assert saved_cfg["mode"] == RunMode.TRACK_A.value
    assert saved_cfg["checkpoint_dir"] is None
    assert saved_cfg["fork_at_turns"] is None
    assert saved_cfg["fork_at_tokens"] is None
    assert saved_cfg["workers_count"] == 3
    assert saved_cfg["arm"] == "pf"


def test_single_agent_config_validation() -> None:
    with pytest.raises(ValueError, match="wall_timeout_sec"):
        SingleAgentConfig(
            task_dir=Path("/tmp"),
            arm=Arm.GIT,
            run_dir=Path("/tmp/r"),
            run_id="r1",
            provider=_mock_provider(),
            wall_timeout_sec=0,
        )
    cfg_unlimited = SingleAgentConfig(
        task_dir=Path("/tmp"),
        arm=Arm.PF,
        run_dir=Path("/tmp/r"),
        run_id="r1",
        provider=_mock_provider(),
        max_total_tokens=0,
    )
    assert cfg_unlimited.max_total_tokens == 0
    with pytest.raises(ValueError, match="max_total_tokens"):
        SingleAgentConfig(
            task_dir=Path("/tmp"),
            arm=Arm.PF,
            run_dir=Path("/tmp/r"),
            run_id="r1",
            provider=_mock_provider(),
            max_total_tokens=-1,
        )


# ---------------------------------------------------------------------------
# 7. Real local FUSE + C11 binaries end-to-end single-agent test (PF & Git)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (REAL_NATIVE_BIN_DIR / "pf-fsop").is_file()
    or not (REAL_NATIVE_BIN_DIR / "pf").is_file()
    or not (REAL_NATIVE_BIN_DIR / "pf-trace").is_file(),
    reason="Compiled C11 native binaries not available",
)
@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_single_agent_real_local_fuse_and_c11_tools_symmetric(tmp_path: Path, arm: Arm) -> None:
    task_dir = _make_task_dir(tmp_path)
    spec = _make_spec(task_dir)
    seed_src = _make_seed_dir(tmp_path)
    run_dir = tmp_path / f"real-single-{arm.value}"

    live_snapshots: list[str] = []
    turn = 0

    def _transport(provider: Provider, session_id: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal turn
        _ = provider, session_id, body
        turn += 1
        if turn == 1:
            return _chat_tool_response(
                observed,
                "tc-real-1",
                "write_file",
                {"path": "answer.txt", "content": "solved\n"},
            )
        if turn == 2:
            cmd = "pf status" if arm == Arm.PF else "git status -s"
            return _chat_tool_response(observed, "tc-real-2", "bash", {"command": cmd})
        return _chat_text_response(observed, "Done.")

    result = run_single_agent(
        task_dir,
        arm,
        run_dir,
        run_id=f"TB4-R1-5.4-{arm.value.upper()}-001",
        provider=_mock_provider(),
        native_bin_dir=REAL_NATIVE_BIN_DIR,
        use_local_workspace=True,
        seed_dir_override=seed_src,
        spec=spec,
        transport=_transport,
        on_workspace_ready=lambda ws: live_snapshots.append(ws.compaction_status()),
        verifier_fn=lambda d: VerificationResult(
            reward=1.0
            if (d / "answer.txt").read_text(encoding="utf-8").strip() == "solved"
            and (d / "README.md").read_text(encoding="utf-8") == "initial seed\n"
            and not (d / ".git").exists()
            else 0.0,
            verified=True,
            exit_code=0,
        ),
        git_commit_short="d61d2a6",
        git_dirty=False,
    )

    assert result.run_state.status == RunStatus.COMPLETED
    assert result.verification is not None
    assert result.verification.reward == 1.0
    assert not (run_dir / BOARD_DB_FILENAME).exists()
    assert len(live_snapshots) == 1
    assert "board" not in live_snapshots[0].lower()

    # Ensure zero leftover FUSE mounts under run_dir!
    mount_dir = run_dir / PF_STATE_DIRNAME / "mounts" / "w1"
    if mount_dir.exists():
        assert not os.path.ismount(mount_dir)

