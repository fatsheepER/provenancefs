"""Unit tests for runner WP-C prompt updates, host_loop causal skip, and Git non-root permissions."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

import pf_runner.host_loop as host_loop
from pf_core.contracts import RpcRequestFrame
from pf_core.observer import CommandObservation, ObservedCommandResult, StdioWriteFrame
from pf_plugins.harbor.adapter import SeedWorkspaceInfo
from pf_plugins.harbor.docker import ExecResult, ImageRuntimeInfo, MountSpec
from pf_runner.git_runtime import (
    GIT_SHIM_MARKER,
    GitRpcServer,
    GitRuntime,
    _chown_worktree_owner_best_effort,
    _find_foreign_owned_relpaths,
    _run_host_git,
    _worker_git_env,
    build_git_workspace_prompt,
)
from pf_runner.pf_runtime import build_pf_workspace_prompt

# ---------------------------------------------------------------------------
# 1. WP-C Prompt: `pf run --check -- <cmd>` + `pf.toml` `[tests] include`
# ---------------------------------------------------------------------------


def test_pf_workspace_prompt_includes_run_check_and_tests_include_symmetrically() -> None:
    pf_prompt = build_pf_workspace_prompt()
    git_prompt = build_git_workspace_prompt()

    assert "`pf run --check -- <cmd>`" in pf_prompt
    assert "`pf run --at-base -- <cmd>`" in pf_prompt
    assert "`pf.toml` `[scratch] ignore`, `[tests] include`" in pf_prompt
    assert len(pf_prompt.splitlines()) == len(git_prompt.splitlines()) == 4
    assert pf_prompt.count("\n- ") == git_prompt.count("\n- ") == 3
    assert abs(len(pf_prompt) - len(git_prompt)) < 60


# ---------------------------------------------------------------------------
# 2. host_loop._run_traced_shell: `compute_causal=False` wiring
# ---------------------------------------------------------------------------


def _fake_obs_result(
    attempt_id: str,
    *,
    stdio_frames: tuple[StdioWriteFrame, ...] = (),
) -> ObservedCommandResult:
    return ObservedCommandResult(
        returncode=0,
        stdout=b"ok\n",
        stderr=b"",
        observation=CommandObservation(attempt_id=attempt_id, exit_code=0, duration_ms=4),
        events=(),
        stdio_frames=stdio_frames,
    )


def test_run_traced_shell_wires_compute_causal_false_only_with_activity_recorder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = StdioWriteFrame(unit_seq=1, fd=1, dev=10, ino=20, ts_ns=123, data=b"unit ok\n")
    captured: list[dict[str, Any]] = []

    def _obs_with_explicit_kwarg(
        argv: Any,
        *,
        host_trace_path: Any,
        container_trace_path: Any,
        trace_bin: Any,
        exec_prefix: Any,
        attempt_id: str,
        budget: Any,
        cmd_label: Any,
        cwd: Any,
        workspace_root: Any,
        cancel_event: Any,
        reap_fn: Any,
        fsop_bin: Any,
        skip_prefixes: Any,
        compute_causal: bool = True,
    ) -> ObservedCommandResult:
        _ = (
            argv,
            host_trace_path,
            container_trace_path,
            trace_bin,
            exec_prefix,
            budget,
            cmd_label,
            cwd,
            workspace_root,
            cancel_event,
            reap_fn,
            fsop_bin,
            skip_prefixes,
        )
        captured.append({"compute_causal": compute_causal})
        return _fake_obs_result(attempt_id, stdio_frames=(frame,))

    monkeypatch.setattr(host_loop, "run_observed_command", _obs_with_explicit_kwarg)

    # Without activity_recorder -> default compute_causal=True is preserved.
    host_loop._run_traced_shell(
        (),
        "/bin/sh",
        "echo hi",
        trace_bin="/bin/true",
        host_trace_dir=tmp_path / "t1",
        container_trace_dir=None,
        workspace_root=str(tmp_path),
        cwd=tmp_path,
        activity_recorder=None,
    )
    assert captured == [{"compute_causal": True}]

    # With activity_recorder -> compute_causal=False skips redundant pass 1.
    scope = SimpleNamespace(
        act_id="a1",
        session_id="w1",
        cmd="echo hi",
        cwd=".",
        pre_snapshot={},
        started_ns=1,
        finished=False,
    )
    recorder = MagicMock()
    recorder.store = None
    recorder.begin_activity.return_value = scope

    host_loop._run_traced_shell(
        (),
        "/bin/sh",
        "echo hi",
        trace_bin="/bin/true",
        host_trace_dir=tmp_path / "t2",
        container_trace_dir=None,
        workspace_root=str(tmp_path),
        cwd=tmp_path,
        activity_recorder=recorder,
    )
    assert captured == [{"compute_causal": True}, {"compute_causal": False}]
    recorder.finish_activity.assert_called_once()
    assert recorder.finish_activity.call_args.kwargs["stdio_frames"] == (frame,)


def test_run_traced_shell_safe_when_observer_lacks_compute_causal_kwarg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    called = False

    def _legacy_obs(
        argv: Any,
        *,
        host_trace_path: Any,
        container_trace_path: Any,
        trace_bin: Any,
        exec_prefix: Any,
        attempt_id: str,
        budget: Any,
        cmd_label: Any,
        cwd: Any,
        workspace_root: Any,
        cancel_event: Any,
        reap_fn: Any,
        fsop_bin: Any,
        skip_prefixes: Any,
    ) -> ObservedCommandResult:
        nonlocal called
        _ = (
            argv,
            host_trace_path,
            container_trace_path,
            trace_bin,
            exec_prefix,
            budget,
            cmd_label,
            cwd,
            workspace_root,
            cancel_event,
            reap_fn,
            fsop_bin,
            skip_prefixes,
        )
        called = True
        return _fake_obs_result(attempt_id)

    monkeypatch.setattr(host_loop, "run_observed_command", _legacy_obs)

    scope = SimpleNamespace(
        act_id="a2",
        session_id="w1",
        cmd="echo legacy",
        cwd=".",
        pre_snapshot={},
        started_ns=1,
        finished=False,
    )
    recorder = MagicMock()
    recorder.store = None
    recorder.begin_activity.return_value = scope

    res = host_loop._run_traced_shell(
        (),
        "/bin/sh",
        "echo legacy",
        trace_bin="/bin/true",
        host_trace_dir=tmp_path / "t3",
        container_trace_dir=None,
        workspace_root=str(tmp_path),
        cwd=tmp_path,
        activity_recorder=recorder,
    )
    assert called is True
    assert res["exit_code"] == 0


# ---------------------------------------------------------------------------
# 3. GitRuntime non-root non-host container UID worktree ownership fix
# ---------------------------------------------------------------------------


def test_chown_worktree_owner_best_effort_excludes_git_and_anticheat_and_falls_back() -> None:
    ctr = MagicMock()
    ctr.exec.return_value = ExecResult(exit_code=0, stdout="", stderr="", duration_ms=3)

    ok = _chown_worktree_owner_best_effort(
        ctr,
        "/app",
        10001,
        10001,
        exclude_paths=("/app/.git", "/app/artifacts", "/", "/app"),
        only_uid=1000,
        timeout_sec=4.0,
    )
    assert ok is True
    ctr.exec.assert_called_once_with(
        [
            "find",
            "/app",
            "-xdev",
            "(",
            "-path",
            "/app/.git",
            "-o",
            "-path",
            "/app/artifacts",
            ")",
            "-prune",
            "-o",
            "-uid",
            "1000",
            "-exec",
            "chown",
            "-h",
            "10001:10001",
            "{}",
            "+",
        ],
        user="0:0",
        timeout_sec=4.0,
    )

    # Rejects unsafe root/dot targets without invoking docker exec.
    ctr.reset_mock()
    assert _chown_worktree_owner_best_effort(ctr, "/", 10001, 10001) is False
    assert _chown_worktree_owner_best_effort(ctr, ".", 10001, 10001) is False
    ctr.exec.assert_not_called()

    # Falls back from `-uid` find -> unfiltered find -> `chown -Rh`.
    ctr.reset_mock()
    ctr.exec.side_effect = [
        ExecResult(exit_code=1, stdout="", stderr="unrecognized -uid", duration_ms=1),
        ExecResult(exit_code=1, stdout="", stderr="find missing", duration_ms=1),
        ExecResult(exit_code=0, stdout="", stderr="", duration_ms=2),
    ]
    assert (
        _chown_worktree_owner_best_effort(
            ctr,
            "/app",
            10001,
            10001,
            exclude_paths=("/app/.git",),
            only_uid=1000,
            timeout_sec=2.0,
        )
        is True
    )
    assert ctr.exec.call_count == 3
    assert ctr.exec.call_args_list[2].args[0] == ["chown", "-Rh", "10001:10001", "/app"]

    # Aborts immediately on timeout without retrying fallback commands.
    ctr.reset_mock()
    ctr.exec.side_effect = [ExecResult(exit_code=124, stdout="", stderr="", duration_ms=2000, timed_out=True)]
    assert _chown_worktree_owner_best_effort(ctr, "/app", 10001, 10001, only_uid=1000, timeout_sec=2.0) is False
    assert ctr.exec.call_count == 1


def test_find_foreign_owned_relpaths_skips_excluded_anticheat_mountpoints(tmp_path: Path) -> None:
    (tmp_path / ".git").write_text("gitdir: /tmp/x\n", encoding="utf-8")
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("print(1)\n", encoding="utf-8")

    fake_foreign_uid = os.getuid() + 9999
    # Everything is owned by os.getuid() != fake_foreign_uid, so excluding "artifacts" omits it cleanly.
    found = _find_foreign_owned_relpaths(
        tmp_path,
        fake_foreign_uid,
        exclude_relpaths=frozenset({"artifacts"}),
    )
    assert "artifacts" not in found
    assert ".git" not in found
    assert "src" in found


def test_git_rpc_server_reclaims_root_and_grants_back_after_worktree_mutating_ops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if os.getuid() == 0:
        pytest.skip("host UID must be non-zero for foreign-owner reclaim test")

    git_state = tmp_path / "git-state"
    git_state.mkdir()
    bare = git_state / "bare.git"
    wt_repo = git_state / "worktrees.git"
    wt = git_state / "worktrees" / "w1"

    _run_host_git(["init", "--quiet", "--bare", "--initial-branch=main", str(bare)], cwd=git_state)
    seed = tmp_path / "seed"
    seed.mkdir()
    _run_host_git(["init", "--quiet", "--initial-branch=main"], cwd=seed)
    (seed / "hello.txt").write_text("v1\n", encoding="utf-8")
    _run_host_git(["add", "-A"], cwd=seed, env=_worker_git_env("seed"))
    _run_host_git(["commit", "--quiet", "-m", "seed"], cwd=seed, env=_worker_git_env("seed"))
    _run_host_git(["remote", "add", "origin", str(bare)], cwd=seed)
    _run_host_git(["push", "--quiet", "-u", "origin", "main"], cwd=seed, env=_worker_git_env("seed"))

    _run_host_git(["clone", "--quiet", "--bare", str(bare), str(wt_repo)], cwd=git_state)
    _run_host_git(["config", "remote.origin.fetch", "+refs/heads/*:refs/remotes/origin/*"], cwd=wt_repo)
    _run_host_git(["fetch", "--quiet", "origin"], cwd=wt_repo)
    _run_host_git(["worktree", "add", "--quiet", "-b", "worker/w1", str(wt), "origin/main"], cwd=wt_repo)
    _run_host_git(["config", "branch.worker/w1.remote", "origin"], cwd=wt)
    _run_host_git(["config", "branch.worker/w1.merge", "refs/heads/main"], cwd=wt)

    events: list[str] = []
    orig_lstat = os.lstat
    wt_resolved_str = str(wt.resolve())

    # Simulate `wt` root owned by container UID 10001 != host UID.
    def _fake_lstat(path: Any, *args: Any, **kwargs: Any) -> Any:
        st = orig_lstat(path, *args, **kwargs)
        if os.fspath(path) == wt_resolved_str:
            return SimpleNamespace(st_uid=10001, st_mode=st.st_mode)
        return st

    monkeypatch.setattr(os, "lstat", _fake_lstat)

    srv = GitRpcServer(
        tmp_path / "git.sock",
        container_workdir="/app",
        events_log_path=git_state / "events.jsonl",
        bare_repo_dir=bare,
    )
    srv.register_worker(
        "w1",
        wt,
        reclaim_ownership=lambda paths: (events.append(f"reclaim:{list(paths)}"), True)[1],
        grant_ownership=lambda: (events.append("grant"), True)[1],
        exclude_relpaths=("artifacts",),
    )

    # 1. Mutating worktree command (`pull`) reclaims `/app` before host git AND grants back in finally.
    resp_pull = srv._execute_git(
        RpcRequestFrame(
            argv=(GIT_SHIM_MARKER, "pull"),
            cwd="/app",
            worker_id="w1",
            session_id="w1",
        )
    )
    assert resp_pull.exit_code == 0
    assert events == ["reclaim:['/app']", "grant"]

    # 2. Read-only `status` skips reclaim/grant dance.
    events.clear()
    resp_st = srv._execute_git(
        RpcRequestFrame(
            argv=(GIT_SHIM_MARKER, "status", "--short"),
            cwd="/app",
            worker_id="w1",
            session_id="w1",
        )
    )
    assert resp_st.exit_code == 0
    assert events == []

    # 3. Frozen trunk rejects `pull` without calling reclaim or grant.
    srv.freeze_trunk("frozen_for_test")
    resp_frozen = srv._execute_git(
        RpcRequestFrame(
            argv=(GIT_SHIM_MARKER, "pull"),
            cwd="/app",
            worker_id="w1",
            session_id="w1",
        )
    )
    assert resp_frozen.exit_code == 1
    assert "trunk is frozen" in resp_frozen.stderr
    assert events == []


def test_git_runtime_grants_and_reclaims_worktree_for_non_root_container_uid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if os.getuid() == 0:
        pytest.skip("host UID must be non-zero for non-root UID mismatch test")

    non_root_uid = 10001 if os.getuid() != 10001 else 10002
    wt_dir = tmp_path / "git-state" / "worktrees" / "w1"
    wt_dir.mkdir(parents=True)
    (wt_dir / ".git").write_text("gitdir: /tmp/fake\n", encoding="utf-8")

    ac_mount = MountSpec(source="pf-ac-vol", target="/app/artifacts", read_only=True, is_volume=True)
    runtime_info = ImageRuntimeInfo(
        image="fake:rs-archive-clone",
        workdir="/app",
        user_spec="agent",
        uid=non_root_uid,
        gid=non_root_uid,
        username="agent",
        workdir_mode=0o1777,
        workdir_uid=0,
        workdir_gid=0,
    )
    seed_info = SeedWorkspaceInfo(
        dest_dir=tmp_path / "git-state" / "seed",
        image="fake:rs-archive-clone",
        workdir="/app",
        runtime_info=runtime_info,
        extracted_entries=1,
        skipped_protected_relpaths=("artifacts/archive-tool",),
        anti_cheat_mounts=(ac_mount,),
    )

    exec_calls: list[tuple[list[str], str | None]] = []
    fake_ctr = MagicMock()
    fake_ctr.container_id = "cid-agent-1"
    fake_ctr.exec.side_effect = lambda cmd, **kw: (
        exec_calls.append((list(cmd), kw.get("user"))),
        ExecResult(exit_code=0, stdout="", stderr="", duration_ms=1),
    )[1]

    fake_adapter = MagicMock()
    fake_adapter.docker_bin = "docker"
    fake_adapter.start_agent_container.return_value = fake_ctr

    fake_rpc = MagicMock()

    monkeypatch.setattr("pf_runner.git_runtime.ContainerToolWorkspace", lambda *a, **kw: MagicMock())

    rt = GitRuntime(
        run_dir=tmp_path,
        run_id="TB4-R2-3.4-rs-Git-Test",
        spec=SimpleNamespace(slug="rs-archive-clone", workdir="/app"),  # type: ignore[arg-type]
        adapter=fake_adapter,
        board=MagicMock(),
        board_rpc_dir=tmp_path / "board-rpc",
        host_user_fallback=False,
        agent_image="fake:rs-archive-clone",
    )
    rt._seed_info = seed_info
    rt._rpc_server = fake_rpc

    handle = rt.start_worker("w1")
    assert handle.runs_as_root is False
    assert handle.container_uid == non_root_uid
    assert handle.reclaim_exclude_paths == ("/app/artifacts",)

    # 1. Startup immediately grants `/app` ownership to `10001:10001` skipping `.git` & `/app/artifacts`.
    assert len(exec_calls) == 1
    grant_cmd, grant_user = exec_calls[0]
    assert grant_user == "0:0"
    assert grant_cmd[:3] == ["find", "/app", "-xdev"]
    assert "/app/.git" in grant_cmd
    assert "/app/artifacts" in grant_cmd
    assert f"{non_root_uid}:{non_root_uid}" in grant_cmd

    # 2. GitRpcServer received both reclaim & grant callbacks plus excluded anti-cheat relpath.
    reg_call = fake_rpc.register_worker.call_args_list[-1]
    assert reg_call.kwargs["reclaim_ownership"] is not None
    assert reg_call.kwargs["grant_ownership"] is not None
    assert reg_call.kwargs["exclude_relpaths"] == ("artifacts",)

    # 3. Teardown reclaims `/app` back to host UID (excluding `/app/artifacts`) before container.remove().
    exec_calls.clear()
    rt.stop_worker("w1")
    assert len(exec_calls) == 1
    teardown_cmd, teardown_user = exec_calls[0]
    assert teardown_user == "0:0"
    assert teardown_cmd[:3] == ["find", "/app", "-xdev"]
    assert "/app/artifacts" in teardown_cmd
    assert f"{os.getuid()}:{os.getgid()}" in teardown_cmd
    fake_ctr.remove.assert_called_once_with(force=True)


def test_git_runtime_skips_grant_when_workdir_readonly_or_host_user_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if os.getuid() == 0:
        pytest.skip("host UID must be non-zero")

    non_root_uid = 10001 if os.getuid() != 10001 else 10002
    wt_dir = tmp_path / "git-state" / "worktrees" / "w1"
    wt_dir.mkdir(parents=True)
    (wt_dir / ".git").write_text("gitdir: /tmp/fake\n", encoding="utf-8")

    # Case A: WORKDIR in image is read-only (0555 root:root) for non-root agent -> do NOT grant.
    ro_info = ImageRuntimeInfo(
        image="fake:ro",
        workdir="/app",
        user_spec="agent",
        uid=non_root_uid,
        gid=non_root_uid,
        username="agent",
        workdir_mode=0o555,
        workdir_uid=0,
        workdir_gid=0,
    )
    seed_ro = SeedWorkspaceInfo(
        dest_dir=tmp_path / "git-state" / "seed",
        image="fake:ro",
        workdir="/app",
        runtime_info=ro_info,
        extracted_entries=0,
        skipped_protected_relpaths=(),
        anti_cheat_mounts=(),
    )
    fake_ctr = MagicMock()
    fake_ctr.container_id = "cid-ro"
    fake_adapter = MagicMock(docker_bin="docker")
    fake_adapter.start_agent_container.return_value = fake_ctr
    fake_rpc = MagicMock()
    monkeypatch.setattr("pf_runner.git_runtime.ContainerToolWorkspace", lambda *a, **kw: MagicMock())

    rt_ro = GitRuntime(
        run_dir=tmp_path,
        run_id="ro-test",
        spec=SimpleNamespace(slug="ro", workdir="/app"),  # type: ignore[arg-type]
        adapter=fake_adapter,
        board=MagicMock(),
        board_rpc_dir=tmp_path / "board-rpc",
        host_user_fallback=False,
        agent_image="fake:ro",
    )
    rt_ro._seed_info = seed_ro
    rt_ro._rpc_server = fake_rpc
    rt_ro.start_worker("w1")
    fake_ctr.exec.assert_not_called()
    assert fake_rpc.register_worker.call_args_list[-1].kwargs["grant_ownership"] is None

    # Case B: host_user_fallback=True -> container runs as host UID, so neither grant nor reclaim needed.
    fake_ctr2 = MagicMock()
    fake_ctr2.container_id = "cid-fb"
    fake_adapter.start_agent_container.return_value = fake_ctr2
    fake_rpc2 = MagicMock()

    rt_fb = GitRuntime(
        run_dir=tmp_path,
        run_id="fb-test",
        spec=SimpleNamespace(slug="fb", workdir="/app"),  # type: ignore[arg-type]
        adapter=fake_adapter,
        board=MagicMock(),
        board_rpc_dir=tmp_path / "board-rpc",
        host_user_fallback=True,
        agent_image="fake:ro",
    )
    rt_fb._seed_info = seed_ro
    rt_fb._rpc_server = fake_rpc2
    rt_fb.start_worker("w1")
    fake_ctr2.exec.assert_not_called()
    rt_fb.stop_worker("w1")
    fake_ctr2.exec.assert_not_called()
