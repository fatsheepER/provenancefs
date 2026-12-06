"""Unit and real-Git tests for Git-arm trunk-push normalization and publish telemetry (R2)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from pf_core.contracts import RpcRequestFrame
from pf_runner.git_runtime import (
    GIT_EVENTS_FILENAME,
    GIT_STATE_DIRNAME,
    GitRpcServer,
    _rev_parse_bare_ref,
    _rewrite_push_main_refspec,
    _run_host_git,
    _worker_git_env,
    build_git_workspace_prompt,
)
from pf_runner.pf_runtime import build_pf_workspace_prompt


def _setup_git_runtime_repos(run_dir: Path) -> tuple[Path, Path, Path, Path]:
    """Initialize real `bare.git`, `worktrees.git`, and two worker worktrees (`w1`, `w2`).

    Mirrors `GitRuntime._init_bare_and_worktrees_repo` and `_ensure_worker_worktree`.
    """
    git_state = run_dir / GIT_STATE_DIRNAME
    bare = git_state / "bare.git"
    wt_repo = git_state / "worktrees.git"
    wt_root = git_state / "worktrees"
    wt_root.mkdir(parents=True, exist_ok=True)

    _run_host_git(["init", "--quiet", "--bare", "--initial-branch=main", str(bare)], cwd=git_state)

    seed_tmp = git_state / "seed_tmp"
    seed_tmp.mkdir()
    _run_host_git(["init", "--quiet", "--initial-branch=main"], cwd=seed_tmp)
    (seed_tmp / "base.txt").write_text("seed\n", encoding="utf-8")
    _run_host_git(["add", "-A"], cwd=seed_tmp, env=_worker_git_env("seed"))
    _run_host_git(["commit", "--quiet", "-m", "seed"], cwd=seed_tmp, env=_worker_git_env("seed"))
    _run_host_git(["remote", "add", "origin", str(bare)], cwd=seed_tmp)
    _run_host_git(["push", "--quiet", "-u", "origin", "main"], cwd=seed_tmp, env=_worker_git_env("seed"))

    _run_host_git(["clone", "--quiet", "--bare", str(bare), str(wt_repo)], cwd=git_state)
    _run_host_git(["config", "remote.origin.fetch", "+refs/heads/*:refs/remotes/origin/*"], cwd=wt_repo)
    _run_host_git(["fetch", "--quiet", "origin"], cwd=wt_repo)
    _run_host_git(["branch", "-f", "_worktree_base", "origin/main"], cwd=wt_repo)
    _run_host_git(["symbolic-ref", "HEAD", "refs/heads/_worktree_base"], cwd=wt_repo)
    _run_host_git(["branch", "-D", "main"], cwd=wt_repo, check=False)
    _run_host_git(["config", "pull.rebase", "false"], cwd=wt_repo)
    _run_host_git(["config", "push.default", "upstream"], cwd=wt_repo)

    w1 = wt_root / "w1"
    w2 = wt_root / "w2"
    for wid, wt in (("w1", w1), ("w2", w2)):
        branch_name = f"worker/{wid}"
        _run_host_git(
            ["worktree", "add", "--quiet", "-b", branch_name, str(wt), "origin/main"],
            cwd=wt_repo,
            env=_worker_git_env(wid),
        )
        _run_host_git(["config", f"branch.{branch_name}.remote", "origin"], cwd=wt)
        _run_host_git(["config", f"branch.{branch_name}.merge", "refs/heads/main"], cwd=wt)
        _run_host_git(["config", "pull.rebase", "false"], cwd=wt)
        _run_host_git(["config", "push.default", "upstream"], cwd=wt)

    return git_state, bare, w1, w2


def _bare_heads(bare: Path) -> set[str]:
    proc = _run_host_git(
        ["--git-dir", str(bare), "for-each-ref", "--format=%(refname:short)", "refs/heads"],
        cwd=bare,
    )
    return {line.strip() for line in proc.stdout.splitlines() if line.strip()}


def _bare_file_text(bare: Path, relpath: str, ref: str = "refs/heads/main") -> str:
    proc = _run_host_git(["--git-dir", str(bare), "show", f"{ref}:{relpath}"], cwd=bare)
    return proc.stdout


def _read_events(events_path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _commit_file(srv: GitRpcServer, wt: Path, worker_id: str, relpath: str, content: str, msg: str) -> None:
    target = wt / relpath
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    assert srv._execute_git(RpcRequestFrame(argv=("add", relpath), cwd="/app", worker_id=worker_id)).exit_code == 0
    assert (
        srv._execute_git(RpcRequestFrame(argv=("commit", "-m", msg), cwd="/app", worker_id=worker_id)).exit_code == 0
    )


# ---------------------------------------------------------------------------
# 1. Pure unit tests for `_rewrite_push_main_refspec`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("argv", "worker_id", "expected"),
    [
        (["push", "origin", "main"], "w2", ["push", "origin", "HEAD:main"]),
        (["push", "-u", "origin", "main"], "w2", ["push", "-u", "origin", "HEAD:main"]),
        (["push", "-q", "origin", "HEAD"], "w2", ["push", "-q", "origin", "HEAD:main"]),
        (["push", "origin", "HEAD"], None, ["push", "origin", "HEAD:main"]),
        (["push", "origin", "+HEAD"], "w2", ["push", "origin", "+HEAD:main"]),
        (["push", "origin", "@"], "w2", ["push", "origin", "HEAD:main"]),
        (["push", "origin", "refs/heads/main"], "w2", ["push", "origin", "HEAD:main"]),
        (["push", "origin", "worker/w2"], "w2", ["push", "origin", "HEAD:main"]),
        (["push", "-u", "origin", "worker/w2"], "w2", ["push", "-u", "origin", "HEAD:main"]),
        (["push", "origin", "refs/heads/worker/w2"], "w2", ["push", "origin", "HEAD:main"]),
        (["push", "origin", "+worker/w2"], "w2", ["push", "origin", "+HEAD:main"]),
        (["push", "origin", "main:main"], "w2", ["push", "origin", "HEAD:main"]),
        (["push", "origin", "+main:refs/heads/main"], "w2", ["push", "origin", "+HEAD:refs/heads/main"]),
        (["-C", "/app", "push", "-q", "origin", "HEAD"], "w2", ["-C", "/app", "push", "-q", "origin", "HEAD:main"]),
        (["push", "-o", "origin", "origin", "HEAD"], "w2", ["push", "-o", "origin", "origin", "HEAD:main"]),
        (["push", "-q", "--", "origin", "HEAD"], "w2", ["push", "-q", "--", "origin", "HEAD:main"]),
        (["push", "--follow-tags", "origin", "HEAD"], "w2", ["push", "--follow-tags", "origin", "HEAD:main"]),
        (["push", "-qofoo=d", "origin", "HEAD"], "w2", ["push", "-qofoo=d", "origin", "HEAD:main"]),
        (["push", "origin", "HEAD", "--force"], "w2", ["push", "origin", "HEAD:main", "--force"]),
    ],
)
def test_rewrite_push_normalizes_trunk_intended_refspecs(
    argv: list[str],
    worker_id: str | None,
    expected: list[str],
) -> None:
    assert _rewrite_push_main_refspec(argv, worker_id=worker_id) == expected


@pytest.mark.parametrize(
    ("argv", "worker_id"),
    [
        (["push"], "w2"),
        (["push", "-q"], "w2"),
        (["push", "origin"], "w2"),
        (["push", "origin", "HEAD:main"], "w2"),
        (["push", "origin", "HEAD:scratch"], "w2"),
        (["push", "origin", "worker/w2:scratch"], "w2"),
        (["push", "origin", "worker/w2:worker/w2"], "w2"),
        (["push", "origin", "main:scratch"], "w2"),
        (["push", "origin", ":worker/w2"], "w2"),
        (["push", "origin", "worker/w1"], "w2"),
        (["push", "origin", "worker/w2"], None),
        (["push", "origin", "feature-x"], "w2"),
        (["push", "--delete", "origin", "worker/w2"], "w2"),
        (["push", "origin", "--delete", "worker/w2"], "w2"),
        (["push", "-d", "origin", "main"], "w2"),
        (["push", "-qd", "origin", "worker/w2"], "w2"),
        (["push", "--tags", "origin"], "w2"),
        (["push", "origin", "--tags"], "w2"),
        (["push", "--tags", "origin", "HEAD"], "w2"),
        (["push", "--all", "origin"], "w2"),
        (["push", "--mirror", "origin"], "w2"),
        (["push", "upstream", "HEAD"], "w2"),
        (["pull", "origin", "main"], "w2"),
    ],
)
def test_rewrite_push_preserves_non_trunk_and_special_modes(
    argv: list[str],
    worker_id: str | None,
) -> None:
    assert _rewrite_push_main_refspec(argv, worker_id=worker_id) == argv


# ---------------------------------------------------------------------------
# 2. Real `bare.git` + worktree `GitRpcServer` push behavior and telemetry
# ---------------------------------------------------------------------------


def test_real_git_rpc_trunk_pushes_advance_bare_main_and_log_effective_publish(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-trunk-push"
    git_state, bare, w1, w2 = _setup_git_runtime_repos(run_dir)
    events_path = git_state / GIT_EVENTS_FILENAME

    srv = GitRpcServer(
        tmp_path / "git.sock",
        container_workdir="/app",
        events_log_path=events_path,
        bare_repo_dir=bare,
    )
    srv.register_worker("w1", w1)
    srv.register_worker("w2", w2)

    initial_main = _rev_parse_bare_ref(bare, "refs/heads/main", env=_worker_git_env("seed"))
    assert initial_main is not None

    # 1. Bare `git push` from w1 advances bare.git refs/heads/main.
    _commit_file(srv, w1, "w1", "from_bare_push.txt", "bare push\n", "w1 bare push")
    resp1 = srv._execute_git(RpcRequestFrame(argv=("push",), cwd="/app", worker_id="w1"))
    assert resp1.exit_code == 0, resp1.stderr
    sha1 = _rev_parse_bare_ref(bare, "refs/heads/main", env=_worker_git_env("w1"))
    assert sha1 != initial_main
    assert _bare_heads(bare) == {"main"}
    assert _bare_file_text(bare, "from_bare_push.txt") == "bare push\n"

    # 2. `git push origin main` from w1 advances bare.git refs/heads/main.
    _commit_file(srv, w1, "w1", "from_origin_main.txt", "origin main\n", "w1 origin main")
    resp2 = srv._execute_git(RpcRequestFrame(argv=("push", "origin", "main"), cwd="/app", worker_id="w1"))
    assert resp2.exit_code == 0, resp2.stderr
    sha2 = _rev_parse_bare_ref(bare, "refs/heads/main", env=_worker_git_env("w1"))
    assert sha2 != sha1
    assert _bare_heads(bare) == {"main"}
    assert _bare_file_text(bare, "from_origin_main.txt") == "origin main\n"

    # 3. Exact TB4-R1-4.1-Git-004 regression: w2 pulls, commits, and runs `git push -q origin HEAD`.
    assert srv._execute_git(RpcRequestFrame(argv=("pull", "--no-edit"), cwd="/app", worker_id="w2")).exit_code == 0
    _commit_file(srv, w2, "w2", "submission/gen_jump.py", "print('jump')\n", "w2 gen_jump")
    resp3 = srv._execute_git(RpcRequestFrame(argv=("push", "-q", "origin", "HEAD"), cwd="/app", worker_id="w2"))
    assert resp3.exit_code == 0, resp3.stderr
    sha3 = _rev_parse_bare_ref(bare, "refs/heads/main", env=_worker_git_env("w2"))
    assert sha3 != sha2
    assert _bare_heads(bare) == {"main"}
    assert _bare_file_text(bare, "submission/gen_jump.py") == "print('jump')\n"

    # Peer w1 can pull w2's published commit cleanly from origin/main.
    assert srv._execute_git(RpcRequestFrame(argv=("pull", "--no-edit"), cwd="/app", worker_id="w1")).exit_code == 0
    assert (w1 / "submission" / "gen_jump.py").read_text(encoding="utf-8") == "print('jump')\n"

    # 4. `git push -u origin worker/w2` advances bare.git refs/heads/main without creating worker/w2 on bare.git
    #    and preserves branch.worker/w2.merge = refs/heads/main.
    _commit_file(srv, w2, "w2", "tools/check_npz.py", "assert True\n", "w2 check_npz")
    resp4 = srv._execute_git(RpcRequestFrame(argv=("push", "-u", "origin", "worker/w2"), cwd="/app", worker_id="w2"))
    assert resp4.exit_code == 0, resp4.stderr
    sha4 = _rev_parse_bare_ref(bare, "refs/heads/main", env=_worker_git_env("w2"))
    assert sha4 != sha3
    assert _bare_heads(bare) == {"main"}
    assert _bare_file_text(bare, "tools/check_npz.py") == "assert True\n"
    upstream_merge = _run_host_git(["config", "--get", "branch.worker/w2.merge"], cwd=w2).stdout.strip()
    assert upstream_merge == "refs/heads/main"

    # Verify all 4 advancing pushes logged trunk_head_changed=True and effective_publish=True.
    push_events = [e for e in _read_events(events_path) if e["subcommand"] == "push"]
    assert len(push_events) == 4
    for ev in push_events:
        assert ev["exit_code"] == 0
        assert ev["trunk_head_changed"] is True
        assert ev["effective_publish"] is True


def test_real_git_rpc_noop_non_main_tags_delete_and_rejected_pushes_log_effective_publish_false(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run-edge-pushes"
    git_state, bare, w1, w2 = _setup_git_runtime_repos(run_dir)
    events_path = git_state / GIT_EVENTS_FILENAME

    srv = GitRpcServer(
        tmp_path / "git.sock",
        container_workdir="/app",
        events_log_path=events_path,
        bare_repo_dir=bare,
    )
    srv.register_worker("w1", w1)
    srv.register_worker("w2", w2)

    # 1. No-op pushes when already up to date (all 4 forms) -> rc=0, trunk_head_changed=False, effective_publish=False.
    for argv in (
        ("push",),
        ("push", "origin", "main"),
        ("push", "-q", "origin", "HEAD"),
        ("push", "origin", "worker/w2"),
    ):
        resp = srv._execute_git(RpcRequestFrame(argv=argv, cwd="/app", worker_id="w2"))
        assert resp.exit_code == 0, resp.stderr

    # 2. Explicit non-main refspec `HEAD:scratch` -> rc=0, creates scratch in bare.git, main unchanged, effective_publish=False.
    main_before_scratch = _rev_parse_bare_ref(bare, "refs/heads/main", env=_worker_git_env("w2"))
    _commit_file(srv, w2, "w2", "scratch.txt", "experimental\n", "w2 scratch commit")
    resp_scratch = srv._execute_git(
        RpcRequestFrame(argv=("push", "origin", "HEAD:scratch"), cwd="/app", worker_id="w2")
    )
    assert resp_scratch.exit_code == 0, resp_scratch.stderr
    assert _bare_heads(bare) == {"main", "scratch"}
    assert _rev_parse_bare_ref(bare, "refs/heads/main", env=_worker_git_env("w2")) == main_before_scratch

    # 3. `--delete` removes scratch without touching main -> rc=0, effective_publish=False.
    resp_del = srv._execute_git(
        RpcRequestFrame(argv=("push", "origin", "--delete", "scratch"), cwd="/app", worker_id="w2")
    )
    assert resp_del.exit_code == 0, resp_del.stderr
    assert _bare_heads(bare) == {"main"}
    assert _rev_parse_bare_ref(bare, "refs/heads/main", env=_worker_git_env("w2")) == main_before_scratch

    # 4. `--tags` pushes tag without touching main -> rc=0, effective_publish=False.
    assert srv._execute_git(RpcRequestFrame(argv=("tag", "v0.1"), cwd="/app", worker_id="w2")).exit_code == 0
    resp_tags = srv._execute_git(RpcRequestFrame(argv=("push", "--tags", "origin"), cwd="/app", worker_id="w2"))
    assert resp_tags.exit_code == 0, resp_tags.stderr
    assert _rev_parse_bare_ref(bare, "refs/tags/v0.1", env=_worker_git_env("w2")) is not None
    assert _rev_parse_bare_ref(bare, "refs/heads/main", env=_worker_git_env("w2")) == main_before_scratch

    # 5. Rejected non-fast-forward push: w1 pushes to main first, then divergent w2 runs `git push -q origin HEAD`.
    _commit_file(srv, w1, "w1", "w1_ahead.txt", "ahead\n", "w1 ahead commit")
    resp_w1_push = srv._execute_git(RpcRequestFrame(argv=("push",), cwd="/app", worker_id="w1"))
    assert resp_w1_push.exit_code == 0, resp_w1_push.stderr
    main_after_w1 = _rev_parse_bare_ref(bare, "refs/heads/main", env=_worker_git_env("w1"))
    assert main_after_w1 != main_before_scratch

    resp_rejected = srv._execute_git(
        RpcRequestFrame(argv=("push", "-q", "origin", "HEAD"), cwd="/app", worker_id="w2")
    )
    assert resp_rejected.exit_code != 0
    assert _rev_parse_bare_ref(bare, "refs/heads/main", env=_worker_git_env("w2")) == main_after_w1
    assert _bare_heads(bare) == {"main"}

    # Check exact recorded telemetry for every push event.
    push_events = [e for e in _read_events(events_path) if e["subcommand"] == "push"]
    assert len(push_events) == 9
    # Events 0..3: 4 no-op pushes
    for ev in push_events[:4]:
        assert (ev["exit_code"], ev["trunk_head_changed"], ev["effective_publish"]) == (0, False, False)
    # Event 4: HEAD:scratch
    assert push_events[4]["argv"] == ["push", "origin", "HEAD:scratch"]
    assert (push_events[4]["exit_code"], push_events[4]["trunk_head_changed"], push_events[4]["effective_publish"]) == (
        0,
        False,
        False,
    )
    # Event 5: --delete scratch
    assert push_events[5]["argv"] == ["push", "origin", "--delete", "scratch"]
    assert (push_events[5]["exit_code"], push_events[5]["trunk_head_changed"], push_events[5]["effective_publish"]) == (
        0,
        False,
        False,
    )
    # Event 6: --tags
    assert (push_events[6]["exit_code"], push_events[6]["trunk_head_changed"], push_events[6]["effective_publish"]) == (
        0,
        False,
        False,
    )
    # Event 7: w1 advancing push
    assert (push_events[7]["exit_code"], push_events[7]["trunk_head_changed"], push_events[7]["effective_publish"]) == (
        0,
        True,
        True,
    )
    # Event 8: w2 rejected non-fast-forward push
    assert push_events[8]["exit_code"] != 0
    assert (push_events[8]["trunk_head_changed"], push_events[8]["effective_publish"]) == (False, False)


def test_git_rpc_resolves_bare_repo_via_origin_url_when_bare_repo_dir_omitted(tmp_path: Path) -> None:
    """When `bare_repo_dir` is omitted and `events.jsonl` is elsewhere, fall back to `remote.origin.url`."""
    run_dir = tmp_path / "run-auto-bare"
    _, bare, w1, _ = _setup_git_runtime_repos(run_dir)
    external_events = tmp_path / "elsewhere" / "events.jsonl"
    external_events.parent.mkdir(parents=True, exist_ok=True)

    srv = GitRpcServer(
        tmp_path / "git.sock",
        container_workdir="/app",
        events_log_path=external_events,
    )
    srv.register_worker("w1", w1)

    _commit_file(srv, w1, "w1", "auto.txt", "ok\n", "auto resolve bare")
    resp = srv._execute_git(RpcRequestFrame(argv=("push", "origin", "HEAD"), cwd="/app", worker_id="w1"))
    assert resp.exit_code == 0, resp.stderr
    assert _bare_file_text(bare, "auto.txt") == "ok\n"

    push_events = [e for e in _read_events(external_events) if e["subcommand"] == "push"]
    assert len(push_events) == 1
    assert (push_events[0]["trunk_head_changed"], push_events[0]["effective_publish"]) == (True, True)


def test_git_rpc_push_timeout_records_publish_fields_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run-push-timeout"
    git_state, bare, w1, _ = _setup_git_runtime_repos(run_dir)
    events_path = git_state / GIT_EVENTS_FILENAME

    srv = GitRpcServer(
        tmp_path / "git.sock",
        container_workdir="/app",
        events_log_path=events_path,
        bare_repo_dir=bare,
    )
    srv.register_worker("w1", w1)

    real_run_host_git = _run_host_git

    def _timeout_on_push(argv: Any, **kwargs: Any) -> Any:
        if list(argv)[:1] == ["push"]:
            raise subprocess.TimeoutExpired(cmd=["git", *argv], timeout=120.0)
        return real_run_host_git(argv, **kwargs)

    monkeypatch.setattr("pf_runner.git_runtime._run_host_git", _timeout_on_push)
    resp = srv._execute_git(RpcRequestFrame(argv=("push", "origin", "HEAD"), cwd="/app", worker_id="w1"))
    assert resp.exit_code == 124

    push_events = [e for e in _read_events(events_path) if e["subcommand"] == "push"]
    assert len(push_events) == 1
    assert push_events[0]["timed_out"] is True
    assert push_events[0]["trunk_head_changed"] is False
    assert push_events[0]["effective_publish"] is False


def test_git_and_pf_workspace_prompts_stay_symmetric_without_refspec_coaching() -> None:
    git_p = build_git_workspace_prompt()
    pf_p = build_pf_workspace_prompt()
    assert "`git push`" in git_p
    assert "HEAD:main" not in git_p
    assert "worker/" not in git_p
    assert abs(len(git_p) - len(pf_p)) < 120
