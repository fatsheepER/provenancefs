"""WS-4 acceptance & regression suite: Git arm purity, host config sealing, relative worktrees, and RPC path projection.

Covers all 4 mandatory WS-4 deliverables:
1. N=3 Git container bin dir hygiene (`_prepare_git_bin_dir` keeps ONLY `board`, `pf-fsop`,
   `.git-rpc`, `git` shim and actively cleans any stale `pf` / `pf-trace`), strictly aligned
   with N=1 Git (`_prepare_git_single_bin_dir`).
2. Host Git configuration sealing (`_clean_git_env()`) across ALL host `git` invocation sites
   (`_run_host_git`, `GitRuntime.materialize_version`/`export_trunk`, `fork_protocol.py`,
   `orchestrator.py`, `ledger.py`, `contracts.py`), verified with canary `HOME` and
   `XDG_CONFIG_HOME` gitconfig files.
3. Native relative Git worktree metadata (`worktree.useRelativePaths true`) across N=3, N=1,
   and Track B Fork worktrees (producing pure relative `gitdir: ../../worktrees.git/worktrees/<w>`)
   plus graceful degradation on host Git < 2.48.
4. `GitRpcServer` boundary host->container canonical path projection (`_project_git_output_paths`),
   reverse-mapping of `git-rpc://origin/main.git` in incoming args, binary safety guard (`\\x00`,
   invalid UTF-8, and `archive`/`bundle`/`pack-objects`/`fast-export`/`cat-file`/`hash-object`
   stdout byte-for-byte untouched while `stderr` is still projected), wired for both N=1 and N=3
   Git and verified end-to-end inside real Docker containers.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from typing import Any

import pytest

from pf_core.contracts import CONTAINER_BIN_DIR, PF_SESSION_ENV, RpcRequestFrame
from pf_runner import contracts as contracts_mod
from pf_runner import fork_protocol as fork_mod
from pf_runner import git_runtime as git_rt_mod
from pf_runner import ledger as ledger_mod
from pf_runner import orchestrator as orch_mod
from pf_runner.git_runtime import (
    GIT_CONTAINER_STATE_DIR,
    GIT_CONTAINER_WORKTREES_REPO_DIR,
    GIT_EVENTS_FILENAME,
    GIT_RPC_DIR,
    GIT_RPC_REMOTE_URI,
    GIT_STATE_DIRNAME,
    GitRpcServer,
    GitRuntime,
    _apply_git_path_projections,
    _clean_git_env,
    _configure_relative_worktrees,
    _parse_git_version_output,
    _prepare_git_bin_dir,
    _rewrite_logical_remote_uri,
    _run_host_git,
    _worker_git_env,
)
from pf_runner.single_agent import (
    _init_git_single_workspace,
    _prepare_git_single_bin_dir,
)

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_BUILD_DIR = REPO_ROOT / "native" / "build"
PYTHONLESS_IMAGE = "swe-milestone-preflight/busybox:1.37.0"


def _has_docker_image(image: str) -> bool:
    try:
        proc = subprocess.run(
            ["docker", "image", "inspect", image],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        return proc.returncode == 0
    except OSError:
        return False


def _has_native_bins() -> bool:
    return all((NATIVE_BUILD_DIR / name).is_file() for name in ("board", "pf", "pf-fsop"))


def _install_canary_host_gitconfig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Inject canary host gitconfigs into `HOME`, `XDG_CONFIG_HOME`, and `GIT_CONFIG_*` env vars."""
    fake_home = tmp_path / "canary_home"
    xdg_cfg = tmp_path / "canary_xdg"
    (fake_home).mkdir(parents=True, exist_ok=True)
    (xdg_cfg / "git").mkdir(parents=True, exist_ok=True)

    global_cfg = fake_home / ".gitconfig"
    global_cfg.write_text(
        "[user]\n"
        "\tname = CanaryHostUser\n"
        "\temail = canary@host.invalid\n"
        "[alias]\n"
        "\tcanaryhost = status\n"
        "[core]\n"
        "\tpager = canary-pager\n"
        "[init]\n"
        "\tdefaultBranch = canary-branch\n",
        encoding="utf-8",
    )
    xdg_git_cfg = xdg_cfg / "git" / "config"
    xdg_git_cfg.write_text(
        "[alias]\n"
        "\tcanaryxdg = log --oneline\n"
        "[commit]\n"
        "\tgpgsign = true\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg_cfg))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(global_cfg))
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "alias.canaryenv")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "status")
    return fake_home, xdg_cfg


def _make_stub_native_bins(base_dir: Path) -> Path:
    bins = base_dir / "stub_native_bins"
    bins.mkdir(parents=True, exist_ok=True)
    for name in ("board", "pf", "pf-fsop", "pf-trace"):
        p = bins / name
        p.write_text(f"#!/bin/sh\necho {name}\n", encoding="utf-8")
        os.chmod(p, 0o755)
    return bins


def _init_n3_git_state(run_dir: Path, seed_files: dict[str, bytes]) -> tuple[Path, Path, Path, dict[str, Path]]:
    """Create a real N=3 Git state matching `GitRuntime` (`bare.git`, `worktrees.git`, `w1`/`w2`/`w3`)."""
    git_state = run_dir / GIT_STATE_DIRNAME
    seed_dir = git_state / "seed"
    seed_dir.mkdir(parents=True, exist_ok=True)
    for rel, content in seed_files.items():
        fp = seed_dir / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(content)

    bare_repo, wt_repo, wt1 = _init_git_single_workspace(git_state, seed_dir, slug="ws4-demo", worker_id="w1")
    worktrees: dict[str, Path] = {"w1": wt1}
    for wid in ("w2", "w3"):
        wt = git_state / "worktrees" / wid
        branch = f"worker/{wid}"
        _run_host_git(["worktree", "add", "--quiet", "-b", branch, str(wt), "origin/main"], cwd=wt_repo)
        _run_host_git(["config", f"branch.{branch}.remote", "origin"], cwd=wt)
        _run_host_git(["config", f"branch.{branch}.merge", "refs/heads/main"], cwd=wt)
        _run_host_git(["config", "pull.rebase", "false"], cwd=wt)
        _run_host_git(["config", "push.default", "upstream"], cwd=wt)
        worktrees[wid] = wt
    return git_state, bare_repo, wt_repo, worktrees


def _assert_no_host_or_canary_leak(text: str, *, forbidden_substrings: tuple[str, ...]) -> None:
    for needle in forbidden_substrings:
        assert needle not in text, f"Unexpected host/canary leak {needle!r} in output:\n{text}"


# ---------------------------------------------------------------------------
# 1. N=3 and N=1 Git container bin directory purity
# ---------------------------------------------------------------------------


def test_prepare_git_bin_dir_n3_cleans_pf_and_pf_trace(tmp_path: Path) -> None:
    native_bins = _make_stub_native_bins(tmp_path)
    target = tmp_path / "n3-bin"
    target.mkdir()

    # Pre-seed stale `pf` and `pf-trace` (including symlink) to verify active cleanup.
    (target / "pf").write_text("stale pf", encoding="utf-8")
    (target / "pf-trace").symlink_to(native_bins / "pf-trace")

    _prepare_git_bin_dir(target, native_bins)

    entries = sorted(p.name for p in target.iterdir())
    assert entries == [".git-rpc", "board", "git", "pf-fsop"]
    assert not (target / "pf").exists()
    assert not (target / "pf").is_symlink()
    assert not (target / "pf-trace").exists()
    assert not (target / "pf-trace").is_symlink()


def test_prepare_git_single_bin_dir_n1_hygiene(tmp_path: Path) -> None:
    native_bins = _make_stub_native_bins(tmp_path)
    target = tmp_path / "n1-bin"
    target.mkdir()
    for stale in ("board", "pf", "pf-trace"):
        (target / stale).write_text(f"stale {stale}", encoding="utf-8")

    _prepare_git_single_bin_dir(target, native_bins, install_git_shim=True)

    entries = sorted(p.name for p in target.iterdir())
    assert entries == [".git-rpc", "git", "pf-fsop"]


# ---------------------------------------------------------------------------
# 2. Host Git configuration sealing across ALL host git call sites
# ---------------------------------------------------------------------------


def test_clean_git_env_seals_host_config_and_strips_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_canary_host_gitconfig(tmp_path, monkeypatch)

    # Even if a caller passes extra keys trying to unseal, sealing keys remain enforced.
    env = _clean_git_env(
        {
            "GIT_AUTHOR_NAME": "worker-w1",
            "GIT_DIR": "/tmp/custom.git",
            "GIT_CONFIG_GLOBAL": "/tmp/should-be-overridden",
            "XDG_CONFIG_HOME": "/tmp/should-be-overridden",
        }
    )
    assert env["GIT_CONFIG_GLOBAL"] == "/dev/null"
    assert env["GIT_CONFIG_NOSYSTEM"] == "1"
    assert env["GIT_ATTR_NOSYSTEM"] == "1"
    assert env["XDG_CONFIG_HOME"] == "/dev/null"
    assert env["GIT_AUTHOR_NAME"] == "worker-w1"
    assert env["GIT_DIR"] == "/tmp/custom.git"
    assert "GIT_CONFIG_COUNT" not in env
    assert "GIT_CONFIG_KEY_0" not in env
    assert "GIT_CONFIG_VALUE_0" not in env


def test_host_git_sealing_canary_across_all_call_sites(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_home, xdg_cfg = _install_canary_host_gitconfig(tmp_path, monkeypatch)
    canary_markers = (
        "CanaryHostUser",
        "canary@host.invalid",
        "canaryhost",
        "canaryxdg",
        "canaryenv",
        "canary-pager",
        "canary-branch",
        str(fake_home),
        str(xdg_cfg),
    )

    # (a) `_run_host_git` seals config completely.
    repo = tmp_path / "plain_repo"
    repo.mkdir()
    _run_host_git(["init", "--quiet", "--initial-branch=main"], cwd=repo)
    cfg_out = _run_host_git(["config", "--list", "--show-origin"], cwd=repo).stdout
    _assert_no_host_or_canary_leak(cfg_out, forbidden_substrings=canary_markers)

    # (b) `GitRuntime.materialize_version()` (`export_trunk()` -> `git archive`) uses `_clean_git_env()`.
    run_dir = tmp_path / "run-archive"
    _git_state, bare_repo, _wt_repo, _wts = _init_n3_git_state(run_dir, {"hello.txt": b"archive-ok\n"})
    fake_rt = GitRuntime.__new__(GitRuntime)
    fake_rt.bare_repo_dir = bare_repo

    captured_archive_envs: list[dict[str, str]] = []
    real_subproc_run = subprocess.run

    def _spy_run(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(cmd, (list, tuple)) and "archive" in cmd:
            captured_archive_envs.append(dict(kwargs.get("env") or {}))
        return real_subproc_run(cmd, *args, **kwargs)

    monkeypatch.setattr(git_rt_mod.subprocess, "run", _spy_run)
    exported = fake_rt.export_trunk(tmp_path / "exported_trunk")
    assert (exported / "hello.txt").read_text(encoding="utf-8") == "archive-ok\n"
    assert len(captured_archive_envs) == 1
    assert captured_archive_envs[0]["GIT_CONFIG_GLOBAL"] == "/dev/null"
    assert captured_archive_envs[0]["GIT_CONFIG_NOSYSTEM"] == "1"
    assert captured_archive_envs[0]["GIT_ATTR_NOSYSTEM"] == "1"
    assert captured_archive_envs[0]["XDG_CONFIG_HOME"] == "/dev/null"

    # (c) `fork_protocol.py` separate-git-dir `git init`/`add`/`commit`/`status` uses `_clean_git_env()`.
    ckpt_dir = tmp_path / "ckpt"
    ckpt_ws = ckpt_dir / fork_mod.FORK_WORKSPACE_DIRNAME
    ckpt_ws.mkdir(parents=True)
    (ckpt_ws / "a.txt").write_text("from-ckpt\n", encoding="utf-8")
    digest = fork_mod.compute_workspace_digest(ckpt_ws)
    summary_payload = {
        "summary_text": "[Compacted Session Handoff Summary]\n\n1. Goal: test",
        "sections": {},
        "initial_messages": [{"role": "user", "content": "resume"}],
    }
    (ckpt_dir / fork_mod.FORK_SUMMARY_FILENAME).write_text(json.dumps(summary_payload), encoding="utf-8")
    manifest = fork_mod.ForkManifest.from_dict(
        {
            "checkpoint_id": "ckpt-ws4-canary",
            "created_at": "2026-01-01T00:00:00Z",
            "prefix_session_id": "prefix_s1",
            "fork_at_tokens": 100,
            "fork_at_turns": 1,
            "actual_turns": 1,
            "actual_total_tokens": 100,
            "compaction_tokens": 10,
            "workspace_tree_sha256": digest.tree_sha256,
            "workspace_file_count": digest.file_count,
            "workspace_total_bytes": digest.total_bytes,
            "task_slug": "ws4-canary",
            "task_prompt": "test prompt",
        }
    )
    (ckpt_dir / fork_mod.FORK_MANIFEST_FILENAME).write_text(json.dumps(manifest.to_dict()), encoding="utf-8")

    fork_git_envs: list[dict[str, str]] = []

    def _spy_fork_run(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(cmd, (list, tuple)) and cmd and cmd[0] == "git":
            fork_git_envs.append(dict(kwargs.get("env") or {}))
        return real_subproc_run(cmd, *args, **kwargs)

    monkeypatch.setattr(fork_mod.subprocess, "run", _spy_fork_run)
    resumed = fork_mod.resume_fork(
        ckpt_dir,
        arm="git",
        output_dir=tmp_path / "fork_out_sep",
        init_git_worktree=False,
        init_separate_git_dir=True,
    )
    assert resumed.git_dir is not None and resumed.git_dir.is_dir()
    assert len(fork_git_envs) == 4  # init, add, commit, status
    for env_used in fork_git_envs:
        assert env_used["GIT_CONFIG_GLOBAL"] == "/dev/null"
        assert env_used["GIT_CONFIG_NOSYSTEM"] == "1"
        assert env_used["GIT_ATTR_NOSYSTEM"] == "1"
        assert env_used["XDG_CONFIG_HOME"] == "/dev/null"
    # Canary `init.defaultBranch = canary-branch` must NOT have taken effect!
    head_sym = (resumed.git_dir / "HEAD").read_text(encoding="utf-8").strip()
    assert "canary-branch" not in head_sym

    # (d) `orchestrator.py`, `ledger.py`, and `contracts.py` git subprocesses seal host git config.
    (repo / "f.txt").write_text("hi\n", encoding="utf-8")
    _run_host_git(["add", "f.txt"], cwd=repo, env=_worker_git_env("seed"))
    _run_host_git(["commit", "-q", "-m", "init"], cwd=repo, env=_worker_git_env("seed"))

    other_envs: list[dict[str, str]] = []

    def _spy_other_run(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(cmd, (list, tuple)) and cmd and cmd[0] == "git":
            other_envs.append(dict(kwargs.get("env") or {}))
        return real_subproc_run(cmd, *args, **kwargs)

    monkeypatch.setattr(orch_mod.subprocess, "run", _spy_other_run)
    monkeypatch.setattr(ledger_mod.subprocess, "run", _spy_other_run)
    monkeypatch.setattr(contracts_mod.subprocess, "run", _spy_other_run)

    meta = orch_mod.collect_repo_metadata(repo)
    assert meta.git_commit_short != "unknown"
    assert ledger_mod._git_rev_parse(bare_repo, "refs/heads/main") is not None
    c_sha, _c_dirty = contracts_mod.collect_repo_git_metadata(repo)
    assert c_sha != "unknown"
    assert len(other_envs) >= 6
    for env_used in other_envs:
        assert env_used["GIT_CONFIG_GLOBAL"] == "/dev/null"
        assert env_used["GIT_CONFIG_NOSYSTEM"] == "1"
        assert env_used["GIT_ATTR_NOSYSTEM"] == "1"
        assert env_used["XDG_CONFIG_HOME"] == "/dev/null"


# ---------------------------------------------------------------------------
# 3. Git native relative worktree metadata & Git < 2.48 graceful degradation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("git version 2.56.1\n", (2, 56)),
        ("git version 2.48.0", (2, 48)),
        ("git version 2.47.3", (2, 47)),
        ("git version 2.39.5 (Apple Git-154)", (2, 39)),
        ("git version 2.48.0.windows.1", (2, 48)),
        ("not a git version", (0, 0)),
        ("", (0, 0)),
    ],
)
def test_parse_git_version_output(raw: str, expected: tuple[int, int]) -> None:
    assert _parse_git_version_output(raw) == expected


def test_configure_relative_worktrees_graceful_degradation_below_2_48(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    bare = tmp_path / "wt.git"
    _run_host_git(["init", "--quiet", "--bare", str(bare)], cwd=tmp_path)
    monkeypatch.setattr(git_rt_mod, "_detect_host_git_version", lambda: (2, 47))

    with caplog.at_level(logging.WARNING, logger="pf_runner.git_runtime"):
        enabled = _configure_relative_worktrees(bare)

    assert enabled is False
    assert any("2.47 < 2.48" in rec.message for rec in caplog.records)
    val = _run_host_git(["config", "--get", "worktree.useRelativePaths"], cwd=bare, check=False)
    assert val.returncode != 0


def test_relative_worktree_metadata_across_n1_n3_and_fork(tmp_path: Path) -> None:
    # N=3 & N=1 worktrees via `_init_git_single_workspace` + additional worktrees.
    run_dir = tmp_path / "run-relwt"
    _git_state, _bare, wt_repo, wts = _init_n3_git_state(run_dir, {"app.py": b"print(1)\n"})

    rel_cfg = _run_host_git(["config", "--get", "worktree.useRelativePaths"], cwd=wt_repo).stdout.strip()
    assert rel_cfg == "true"

    for wid, wt_dir in wts.items():
        dot_git = (wt_dir / ".git").read_text(encoding="utf-8").strip()
        assert dot_git == f"gitdir: ../../worktrees.git/worktrees/{wid}"
        _assert_no_host_or_canary_leak(dot_git, forbidden_substrings=(str(tmp_path), str(run_dir), "/home/", "/tmp/"))

    # Track B Fork worktree setup also enables relative worktrees.
    ckpt_dir = tmp_path / "fork-ckpt"
    ckpt_ws = ckpt_dir / fork_mod.FORK_WORKSPACE_DIRNAME
    ckpt_ws.mkdir(parents=True)
    (ckpt_ws / "main.py").write_text("x = 1\n", encoding="utf-8")
    manifest = fork_mod.ForkManifest.from_dict(
        {
            "checkpoint_id": "ckpt-ws4-fork",
            "created_at": "2026-01-01T00:00:00Z",
            "prefix_session_id": "s1",
            "fork_at_tokens": 10,
            "fork_at_turns": 1,
            "actual_turns": 1,
            "actual_total_tokens": 10,
            "compaction_tokens": 5,
            "workspace_tree_sha256": "0" * 64,
            "workspace_file_count": 1,
            "workspace_total_bytes": 6,
            "task_slug": "ws4-fork",
            "task_prompt": "p",
        }
    )
    _fbare, fwt_repo, fwt1 = fork_mod._setup_git_worktree_from_checkpoint(
        ckpt_dir, manifest, tmp_path / "fork-git-state", worker_id="w1"
    )
    assert _run_host_git(["config", "--get", "worktree.useRelativePaths"], cwd=fwt_repo).stdout.strip() == "true"
    f_dot_git = (fwt1 / ".git").read_text(encoding="utf-8").strip()
    assert f_dot_git == "gitdir: ../../worktrees.git/worktrees/w1"


# ---------------------------------------------------------------------------
# 4. Path projection, boundary safety, binary guard, and reverse-mapping
# ---------------------------------------------------------------------------


def test_apply_git_path_projections_ordering_boundaries_and_binary_safety() -> None:
    run_dir = "/home/alice/runs/TB4-R3-3.6-bep-n3-Git-001"
    git_state = f"{run_dir}/git-state"
    bare = f"{git_state}/bare.git"
    wt_repo = f"{git_state}/worktrees.git"
    wt_w1 = f"{git_state}/worktrees/w1"
    mappings = [
        (wt_w1, "/app"),
        (bare, GIT_RPC_REMOTE_URI),
        (wt_repo, GIT_CONTAINER_WORKTREES_REPO_DIR),
        (git_state, GIT_CONTAINER_STATE_DIR),
        (run_dir, GIT_CONTAINER_STATE_DIR),
    ]

    sample = (
        f"file:{wt_repo}/config\tremote.origin.url={bare}\n"
        f"{wt_repo} (bare)\n"
        f"{wt_w1}  abc1234 [worker/w1]\n"
        f"{git_state}/worktrees/w10  def5678 [worker/w10]\n"
        f"{git_state}/worktrees/w1.bak  1111111 [worker/w1.bak]\n"
        f"To {bare}\n"
        f"extra={run_dir}/runtime/tmp\n"
    ).encode()

    projected = _apply_git_path_projections(sample, mappings, subcommand="config", is_stdout=True).decode("utf-8")
    assert f"file:{GIT_CONTAINER_WORKTREES_REPO_DIR}/config\tremote.origin.url={GIT_RPC_REMOTE_URI}" in projected
    assert f"{GIT_CONTAINER_WORKTREES_REPO_DIR} (bare)" in projected
    assert "/app  abc1234 [worker/w1]" in projected
    # Boundary safety: `w1` -> `/app` must NOT corrupt `w10` into `/app0` or `w1.bak` into `/app.bak`!
    assert "/git/worktrees/w10  def5678 [worker/w10]" in projected
    assert "/git/worktrees/w1.bak  1111111 [worker/w1.bak]" in projected
    assert f"To {GIT_RPC_REMOTE_URI}" in projected
    assert "extra=/git/runtime/tmp" in projected
    assert run_dir not in projected
    assert "/home/alice" not in projected

    # Binary safety #1: any NUL byte leaves stream byte-for-byte untouched even if host path is inside.
    nul_payload = f"header:{wt_w1}\x00tail:{bare}".encode()
    assert _apply_git_path_projections(nul_payload, mappings, subcommand="show", is_stdout=True) == nul_payload
    assert _apply_git_path_projections(nul_payload, mappings, subcommand="show", is_stdout=False) == nul_payload

    # Binary safety #2: all 6 binary/pack subcommands leave stdout untouched even without NUL,
    # while stderr is STILL projected!
    plain_with_path = f"fatal: bad object in {wt_w1} ({bare})\n".encode()
    for subcmd in ("archive", "bundle", "pack-objects", "fast-export", "cat-file", "hash-object"):
        assert (
            _apply_git_path_projections(plain_with_path, mappings, subcommand=subcmd, is_stdout=True)
            == plain_with_path
        )
        err_proj = _apply_git_path_projections(plain_with_path, mappings, subcommand=subcmd, is_stdout=False)
        assert err_proj == f"fatal: bad object in /app ({GIT_RPC_REMOTE_URI})\n".encode()

    # Binary safety #3: invalid UTF-8 without NUL is left untouched.
    non_utf8 = b"\xff\xfe" + wt_w1.encode("utf-8") + b"\x80"
    assert _apply_git_path_projections(non_utf8, mappings, subcommand="show", is_stdout=True) == non_utf8


def test_rewrite_logical_remote_uri_helper(tmp_path: Path) -> None:
    bare = tmp_path / "bare.git"
    assert _rewrite_logical_remote_uri(["fetch", GIT_RPC_REMOTE_URI], bare_repo_dir=bare) == ["fetch", str(bare)]
    assert _rewrite_logical_remote_uri(["ls-remote", f"{GIT_RPC_REMOTE_URI}/"], bare_repo_dir=bare) == [
        "ls-remote",
        str(bare),
    ]
    assert _rewrite_logical_remote_uri(["push", f"--repo={GIT_RPC_REMOTE_URI}", "HEAD:main"], bare_repo_dir=bare) == [
        "push",
        f"--repo={bare}",
        "HEAD:main",
    ]
    # Commit/tag/notes messages MUST NEVER be rewritten to leak host paths!
    assert _rewrite_logical_remote_uri(["commit", "-m", GIT_RPC_REMOTE_URI], bare_repo_dir=bare) == [
        "commit",
        "-m",
        GIT_RPC_REMOTE_URI,
    ]
    assert _rewrite_logical_remote_uri(["tag", "-m", GIT_RPC_REMOTE_URI, "v1"], bare_repo_dir=bare) == [
        "tag",
        "-m",
        GIT_RPC_REMOTE_URI,
        "v1",
    ]


def test_git_rpc_server_end_to_end_projection_reverse_map_and_binary_preservation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_home, xdg_cfg = _install_canary_host_gitconfig(tmp_path, monkeypatch)
    run_dir = tmp_path / "run-rpc-ws4"
    binary_blob = b"SQLite format 3\x00" + str(run_dir).encode("utf-8") + bytes(range(256))
    host_path_text_blob = f"literal path text: {run_dir}/git-state/bare.git\n".encode()

    git_state, bare_repo, wt_repo, wts = _init_n3_git_state(
        run_dir,
        {
            "src/main.py": b"print('hello')\n",
            "bin/blob.dat": binary_blob,
            "notes/host_literal.txt": host_path_text_blob,
        },
    )
    events_log = git_state / GIT_EVENTS_FILENAME

    srv = GitRpcServer(
        tmp_path / "git.sock",
        container_workdir="/app",
        events_log_path=events_log,
        bare_repo_dir=bare_repo,
        git_state_dir=git_state,
        worktrees_repo_dir=wt_repo,
        run_dir=run_dir,
    )
    for wid, wt in wts.items():
        srv.register_worker(wid, wt)

    forbidden = (
        str(run_dir),
        str(tmp_path),
        str(fake_home),
        str(xdg_cfg),
        "CanaryHostUser",
        "canaryhost",
        "canaryxdg",
        "canaryenv",
        "canary-pager",
    )

    def _exec(argv: tuple[str, ...], *, worker_id: str = "w1", cwd: str = "/app") -> Any:
        return srv._execute_git(RpcRequestFrame(argv=argv, cwd=cwd, worker_id=worker_id))

    # 1. `git rev-parse --show-toplevel` from `/app` AND `/app/src` both return `/app`.
    r_top = _exec(("rev-parse", "--show-toplevel"))
    assert r_top.exit_code == 0 and r_top.stdout.strip() == "/app"
    r_top_sub = _exec(("rev-parse", "--show-toplevel"), cwd="/app/src")
    assert r_top_sub.exit_code == 0 and r_top_sub.stdout.strip() == "/app"

    # 2. `git rev-parse --git-dir` & `--git-common-dir` have zero host paths.
    r_gd = _exec(("rev-parse", "--git-dir"))
    assert r_gd.exit_code == 0 and r_gd.stdout.strip() == "/git/worktrees.git/worktrees/w1"
    r_gcd = _exec(("rev-parse", "--git-common-dir"))
    assert r_gcd.exit_code == 0 and r_gcd.stdout.strip() == "/git/worktrees.git"

    # 3. `git remote -v` and `git config --list --show-origin`.
    r_rem = _exec(("remote", "-v"))
    assert r_rem.exit_code == 0
    assert GIT_RPC_REMOTE_URI in r_rem.stdout
    _assert_no_host_or_canary_leak(r_rem.stdout + r_rem.stderr, forbidden_substrings=forbidden)

    r_cfg = _exec(("config", "--list", "--show-origin"))
    assert r_cfg.exit_code == 0
    assert "file:/git/worktrees.git/config" in r_cfg.stdout
    assert f"remote.origin.url={GIT_RPC_REMOTE_URI}" in r_cfg.stdout
    _assert_no_host_or_canary_leak(r_cfg.stdout + r_cfg.stderr, forbidden_substrings=forbidden)

    # 4. `git worktree list`: caller is `/app`, peers are `/git/worktrees/w2`, `/git/worktrees/w3`.
    r_wt = _exec(("worktree", "list"))
    assert r_wt.exit_code == 0
    assert "/git/worktrees.git (bare)" in r_wt.stdout
    assert "/app " in r_wt.stdout
    assert "/git/worktrees/w2 " in r_wt.stdout
    assert "/git/worktrees/w3 " in r_wt.stdout
    _assert_no_host_or_canary_leak(r_wt.stdout + r_wt.stderr, forbidden_substrings=forbidden)

    # 5. `git fsck`, `git push`, `git fetch`: 0 host paths in stdout & stderr.
    r_fsck = _exec(("fsck",))
    assert r_fsck.exit_code == 0
    _assert_no_host_or_canary_leak(r_fsck.stdout + r_fsck.stderr, forbidden_substrings=forbidden)

    (wts["w1"] / "src" / "added.txt").write_text("from w1\n", encoding="utf-8")
    assert _exec(("add", "src/added.txt")).exit_code == 0
    # Commit message containing logical URI must stay verbatim (never leak host path into commit!).
    r_cm = _exec(("commit", "-m", f"update via {GIT_RPC_REMOTE_URI}"))
    assert r_cm.exit_code == 0
    r_log = _exec(("log", "-1", "--format=%s"))
    assert r_log.stdout.strip() == f"update via {GIT_RPC_REMOTE_URI}"

    r_push = _exec(("push",))
    assert r_push.exit_code == 0
    assert f"To {GIT_RPC_REMOTE_URI}" in r_push.stderr
    _assert_no_host_or_canary_leak(r_push.stdout + r_push.stderr, forbidden_substrings=forbidden)

    r_fetch = _exec(("fetch", "-v", "origin"), worker_id="w2")
    assert r_fetch.exit_code == 0
    assert f"From {GIT_RPC_REMOTE_URI}" in r_fetch.stderr
    _assert_no_host_or_canary_leak(r_fetch.stdout + r_fetch.stderr, forbidden_substrings=forbidden)

    # 6. Reverse-mapping incoming `git-rpc://origin/main.git` works seamlessly!
    r_ls_rem = _exec(("ls-remote", GIT_RPC_REMOTE_URI), worker_id="w2")
    assert r_ls_rem.exit_code == 0
    assert "refs/heads/main" in r_ls_rem.stdout
    _assert_no_host_or_canary_leak(r_ls_rem.stdout + r_ls_rem.stderr, forbidden_substrings=forbidden)

    r_fetch_uri = _exec(("fetch", GIT_RPC_REMOTE_URI, "main"), worker_id="w3")
    assert r_fetch_uri.exit_code == 0
    assert f"From {GIT_RPC_REMOTE_URI}" in r_fetch_uri.stderr
    _assert_no_host_or_canary_leak(r_fetch_uri.stdout + r_fetch_uri.stderr, forbidden_substrings=forbidden)

    # 7. Binary safety: `git archive HEAD` tar extracts losslessly; binary blob with `\x00` stays intact;
    #    `git cat-file blob` stays intact even for plain UTF-8 text containing host path!
    r_arch = _exec(("archive", "--format=tar", "HEAD"))
    assert r_arch.exit_code == 0
    with tarfile.open(fileobj=io.BytesIO(r_arch.stdout_bytes()), mode="r:") as tf:
        names = set(tf.getnames())
        assert "src/main.py" in names
        assert "bin/blob.dat" in names
        extracted_bin = tf.extractfile("bin/blob.dat")
        assert extracted_bin is not None
        assert extracted_bin.read() == binary_blob

    r_show_bin = _exec(("show", "HEAD:bin/blob.dat"))
    assert r_show_bin.exit_code == 0
    assert r_show_bin.stdout_bytes() == binary_blob

    blob_sha = _exec(("rev-parse", "HEAD:notes/host_literal.txt")).stdout.strip()
    r_cat = _exec(("cat-file", "blob", blob_sha))
    assert r_cat.exit_code == 0
    assert r_cat.stdout_bytes() == host_path_text_blob

    # 8. Backward compatibility: `GitRpcServer` constructed without optional path args still projects!
    legacy_srv = GitRpcServer(
        tmp_path / "git-legacy.sock",
        container_workdir="/app",
        events_log_path=events_log,
        bare_repo_dir=bare_repo,
    )
    legacy_srv.register_worker("w1", wts["w1"])
    r_leg_top = legacy_srv._execute_git(RpcRequestFrame(argv=("rev-parse", "--show-toplevel"), cwd="/app", worker_id="w1"))
    assert r_leg_top.exit_code == 0 and r_leg_top.stdout.strip() == "/app"
    r_leg_cfg = legacy_srv._execute_git(
        RpcRequestFrame(argv=("config", "--list", "--show-origin"), cwd="/app", worker_id="w1")
    )
    assert r_leg_cfg.exit_code == 0
    _assert_no_host_or_canary_leak(r_leg_cfg.stdout + r_leg_cfg.stderr, forbidden_substrings=forbidden)


# ---------------------------------------------------------------------------
# 5. Real Docker N=1 AND N=3 Git container purity acceptance tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (_has_native_bins() and _has_docker_image(PYTHONLESS_IMAGE)),
    reason=f"Requires built C11 static binaries and Docker image {PYTHONLESS_IMAGE}",
)
def test_real_docker_n1_and_n3_git_purity_acceptance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end real Docker container verification for BOTH N=1 Git and N=3 Git purity."""
    fake_home, xdg_cfg = _install_canary_host_gitconfig(tmp_path, monkeypatch)

    # ---- Setup N=1 Git ----
    n1_run_dir = tmp_path / "TB4-R3-ws4-n1-Git-001"
    n1_git_state = n1_run_dir / GIT_STATE_DIRNAME
    n1_seed = n1_git_state / "seed"
    (n1_seed / "sub").mkdir(parents=True)
    (n1_seed / "sub" / "hello.txt").write_text("n1 seed\n", encoding="utf-8")
    n1_bin_payload = b"BIN\x00" + str(n1_run_dir).encode("utf-8") + bytes(range(128))
    (n1_seed / "payload.bin").write_bytes(n1_bin_payload)

    n1_bare, n1_wt_repo, n1_wt = _init_git_single_workspace(n1_git_state, n1_seed, slug="ws4-n1", worker_id="w1")
    n1_bin_dir = n1_run_dir / "runtime" / "bin"
    n1_bin_dir.mkdir(parents=True)
    for stale in ("board", "pf", "pf-trace"):
        (n1_bin_dir / stale).write_text("stale", encoding="utf-8")
    _prepare_git_single_bin_dir(n1_bin_dir, NATIVE_BUILD_DIR, install_git_shim=True)
    os.chmod(n1_bin_dir, 0o755)

    # ---- Setup N=3 Git ----
    n3_run_dir = tmp_path / "TB4-R3-ws4-n3-Git-001"
    n3_bin_payload = b"N3BIN\x00" + str(n3_run_dir).encode("utf-8") + bytes(range(256))
    n3_git_state, n3_bare, n3_wt_repo, n3_wts = _init_n3_git_state(
        n3_run_dir,
        {
            "sub/app.txt": b"n3 seed\n",
            "payload.bin": n3_bin_payload,
        },
    )
    n3_bin_dir = n3_run_dir / "runtime" / "bin"
    n3_bin_dir.mkdir(parents=True)
    for stale in ("pf", "pf-trace"):
        (n3_bin_dir / stale).write_text("stale", encoding="utf-8")
    _prepare_git_bin_dir(n3_bin_dir, NATIVE_BUILD_DIR)
    os.chmod(n3_bin_dir, 0o755)

    # Use short AF_UNIX socket dirs under /tmp to stay well below Linux 108-byte sun_path limit.
    sock_tmp = Path(tempfile.mkdtemp(prefix="ws4-git-rpc-"))
    os.chmod(sock_tmp, 0o755)
    n1_rpc_dir = sock_tmp / "n1"
    n3_rpc_dir = sock_tmp / "n3"
    n1_rpc_dir.mkdir(mode=0o777)
    n3_rpc_dir.mkdir(mode=0o777)
    os.chmod(n1_rpc_dir, 0o777)
    os.chmod(n3_rpc_dir, 0o777)

    n1_srv = GitRpcServer(
        n1_rpc_dir / "git.sock",
        container_workdir="/app",
        events_log_path=n1_git_state / GIT_EVENTS_FILENAME,
        bare_repo_dir=n1_bare,
        git_state_dir=n1_git_state,
        worktrees_repo_dir=n1_wt_repo,
        run_dir=n1_run_dir,
        socket_mode=0o666,
    ).start()
    n3_srv = GitRpcServer(
        n3_rpc_dir / "git.sock",
        container_workdir="/app",
        events_log_path=n3_git_state / GIT_EVENTS_FILENAME,
        bare_repo_dir=n3_bare,
        git_state_dir=n3_git_state,
        worktrees_repo_dir=n3_wt_repo,
        run_dir=n3_run_dir,
        socket_mode=0o666,
    ).start()

    try:
        n1_srv.register_worker("w1", n1_wt)
        for wid, wt in n3_wts.items():
            n3_srv.register_worker(wid, wt)

        def _run_in_container(
            wt: Path,
            bindir: Path,
            rpcdir: Path,
            script: str,
            *,
            wid: str = "w1",
        ) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--user",
                    f"{os.getuid()}:{os.getgid()}",
                    "-w",
                    "/app",
                    "-v",
                    f"{wt}:/app",
                    "-v",
                    f"{bindir}:{CONTAINER_BIN_DIR}:ro",
                    "-v",
                    f"{rpcdir}:{GIT_RPC_DIR}",
                    "-e",
                    f"PATH={CONTAINER_BIN_DIR}:/bin:/usr/bin",
                    "-e",
                    f"PF_WORKER_ID={wid}",
                    "-e",
                    f"{PF_SESSION_ENV}={wid}",
                    PYTHONLESS_IMAGE,
                    "sh",
                    "-c",
                    script,
                ],
                capture_output=True,
                text=True,
                timeout=60.0,
                check=False,
            )

        common_probe_script = r"""
set -eu
echo "===BIN_LIST==="
ls -1A /e2e_workspace/bin | sort
echo "===DOT_GIT==="
cat /app/.git
echo "===TOPLEVEL==="
git rev-parse --show-toplevel
echo "===TOPLEVEL_SUB==="
(cd /app/sub && git rev-parse --show-toplevel)
echo "===REMOTE_V==="
git remote -v
echo "===CONFIG_ORIGIN==="
git config --list --show-origin
echo "===WORKTREE_LIST==="
git worktree list
echo "===FSCK==="
git fsck
echo "===COMMIT_AND_PUSH==="
printf "container edit\n" > /app/sub/edit.txt
git add sub/edit.txt
git commit -m "container edit"
git push 2>&1
echo "===FETCH_ORIGIN==="
git fetch -v origin 2>&1
echo "===FETCH_LOGICAL_URI==="
git fetch git-rpc://origin/main.git main 2>&1
echo "===LS_REMOTE_LOGICAL_URI==="
git ls-remote git-rpc://origin/main.git
echo "===ARCHIVE_TAR_LIST==="
git archive --format=tar HEAD | tar -t | sort
echo "===BINARY_SHA256==="
git show HEAD:payload.bin | sha256sum
"""

        forbidden_common = (
            str(tmp_path),
            str(fake_home),
            str(xdg_cfg),
            "/home/",
            "CanaryHostUser",
            "canaryhost",
            "canaryxdg",
            "canaryenv",
            "canary-pager",
            "canary-branch",
        )

        # ---- Verify N=1 Git inside real Docker container ----
        res_n1 = _run_in_container(n1_wt, n1_bin_dir, n1_rpc_dir, common_probe_script)
        assert res_n1.returncode == 0, f"N=1 container failed:\nSTDOUT:\n{res_n1.stdout}\nSTDERR:\n{res_n1.stderr}"
        combined_n1 = res_n1.stdout + "\n" + res_n1.stderr
        _assert_no_host_or_canary_leak(combined_n1, forbidden_substrings=(str(n1_run_dir), *forbidden_common))
        assert "===BIN_LIST===\n.git-rpc\ngit\npf-fsop\n" in res_n1.stdout
        assert "===DOT_GIT===\ngitdir: ../../worktrees.git/worktrees/w1\n" in res_n1.stdout
        assert "===TOPLEVEL===\n/app\n" in res_n1.stdout
        assert "===TOPLEVEL_SUB===\n/app\n" in res_n1.stdout
        assert f"origin\t{GIT_RPC_REMOTE_URI} (fetch)" in res_n1.stdout
        assert f"file:/git/worktrees.git/config\tremote.origin.url={GIT_RPC_REMOTE_URI}" in res_n1.stdout
        assert f"To {GIT_RPC_REMOTE_URI}" in res_n1.stdout
        assert f"From {GIT_RPC_REMOTE_URI}" in res_n1.stdout
        assert "refs/heads/main" in res_n1.stdout
        assert "sub/edit.txt" in res_n1.stdout
        assert hashlib.sha256(n1_bin_payload).hexdigest() in res_n1.stdout

        # ---- Verify N=3 Git inside real Docker container ----
        res_n3 = _run_in_container(n3_wts["w1"], n3_bin_dir, n3_rpc_dir, common_probe_script, wid="w1")
        assert res_n3.returncode == 0, f"N=3 container failed:\nSTDOUT:\n{res_n3.stdout}\nSTDERR:\n{res_n3.stderr}"
        combined_n3 = res_n3.stdout + "\n" + res_n3.stderr
        _assert_no_host_or_canary_leak(combined_n3, forbidden_substrings=(str(n3_run_dir), *forbidden_common))
        assert "===BIN_LIST===\n.git-rpc\nboard\ngit\npf-fsop\n" in res_n3.stdout
        assert "===DOT_GIT===\ngitdir: ../../worktrees.git/worktrees/w1\n" in res_n3.stdout
        assert "===TOPLEVEL===\n/app\n" in res_n3.stdout
        assert "===TOPLEVEL_SUB===\n/app\n" in res_n3.stdout
        assert f"origin\t{GIT_RPC_REMOTE_URI} (fetch)" in res_n3.stdout
        assert f"file:/git/worktrees.git/config\tremote.origin.url={GIT_RPC_REMOTE_URI}" in res_n3.stdout
        assert "/git/worktrees.git (bare)" in res_n3.stdout
        assert "/app " in res_n3.stdout
        assert "/git/worktrees/w2 " in res_n3.stdout
        assert "/git/worktrees/w3 " in res_n3.stdout
        assert f"To {GIT_RPC_REMOTE_URI}" in res_n3.stdout
        assert f"From {GIT_RPC_REMOTE_URI}" in res_n3.stdout
        assert "refs/heads/main" in res_n3.stdout
        assert "sub/edit.txt" in res_n3.stdout
        assert hashlib.sha256(n3_bin_payload).hexdigest() in res_n3.stdout

        # Also verify `command -v pf` and `command -v pf-trace` fail in BOTH N=1 and N=3!
        for label, wt, bindir, rpcdir in (
            ("n1", n1_wt, n1_bin_dir, n1_rpc_dir),
            ("n3", n3_wts["w1"], n3_bin_dir, n3_rpc_dir),
        ):
            chk = _run_in_container(
                wt,
                bindir,
                rpcdir,
                "if command -v pf >/dev/null 2>&1; then echo LEAK_PF; exit 1; fi; "
                "if command -v pf-trace >/dev/null 2>&1; then echo LEAK_TRACE; exit 1; fi; "
                "echo CLEAN",
            )
            assert chk.returncode == 0 and chk.stdout.strip() == "CLEAN", f"{label} leak: {chk.stdout} {chk.stderr}"
    finally:
        n1_srv.close()
        n3_srv.close()
        shutil.rmtree(sock_tmp, ignore_errors=True)


def test_git_runtime_prepare_wires_all_rpc_paths_relative_worktrees_and_clean_bin_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `GitRuntime.prepare()` wires all 4 paths into `GitRpcServer`, enables relative worktrees, and cleans bins."""
    from types import SimpleNamespace

    from pf_plugins.harbor.adapter import SeedWorkspaceInfo
    from pf_plugins.harbor.docker import ImageRuntimeInfo
    from pf_plugins.harbor.spec import load_task_spec

    native_bins = _make_stub_native_bins(tmp_path)
    run_dir = tmp_path / "run-n3-prepare"
    seed_src = tmp_path / "seed_src"
    seed_src.mkdir()
    (seed_src / "README.md").write_text("hello\n", encoding="utf-8")

    task_dir = tmp_path / "ws4-prepare-task"
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "task.toml").write_text(
        'version = "1.0"\nartifacts = ["/app/README.md"]\n[metadata]\nname = "ws4-prepare"\n',
        encoding="utf-8",
    )
    (task_dir / "instruction.md").write_text("test\n", encoding="utf-8")
    (task_dir / "environment" / "Dockerfile").write_text("FROM alpine:3.20\nWORKDIR /app\n", encoding="utf-8")

    # Pre-seed stale `pf` and `pf-trace` in `runtime/bin` before `prepare()`.
    bin_dir = run_dir / "runtime" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "pf").write_text("stale", encoding="utf-8")
    (bin_dir / "pf-trace").write_text("stale", encoding="utf-8")

    rt_info = ImageRuntimeInfo(
        image="stub:latest",
        workdir="/app",
        user_spec="1000:1000",
        uid=1000,
        gid=1000,
        username="user",
    )

    class _StubAdapter:
        docker_bin = "docker"

        def ensure_agent_image(self, _spec: Any) -> str:
            return "stub:latest"

        def inspect_agent_runtime(self, _image: str, *, workdir: str) -> ImageRuntimeInfo:
            return rt_info

        def prepare_anti_cheat_mounts(self, _info: ImageRuntimeInfo) -> tuple[Any, ...]:
            return ()

        def extract_seed_workspace(self, _spec: Any, dest: Path, *, image: str | None = None) -> SeedWorkspaceInfo:
            shutil.copytree(seed_src, dest)
            return SeedWorkspaceInfo(
                dest_dir=dest,
                image=image or "stub:latest",
                workdir="/app",
                runtime_info=rt_info,
                extracted_entries=1,
                skipped_protected_relpaths=(),
                anti_cheat_mounts=(),
            )

    monkeypatch.setattr(git_rt_mod, "inspect_image_default_path", lambda *_a, **_kw: "/usr/bin:/bin")
    spec = load_task_spec(task_dir)
    rt = GitRuntime(
        run_dir=run_dir,
        run_id="TB4-R3-ws4-Git-001",
        spec=spec,
        adapter=_StubAdapter(),  # type: ignore[arg-type]
        board=SimpleNamespace(protocol_mode="free-collab"),  # type: ignore[arg-type]
        board_rpc_dir=tmp_path / "board-rpc",
        native_bin_dir=native_bins,
    )
    rt.prepare(["w1", "w2", "w3"])
    try:
        assert sorted(p.name for p in rt.bin_dir.iterdir()) == [".git-rpc", "board", "git", "pf-fsop"]
        srv = rt._rpc_server
        assert srv is not None
        assert srv.bare_repo_dir == rt.bare_repo_dir.resolve()
        assert srv.git_state_dir == rt.git_state_dir.resolve()
        assert srv.worktrees_repo_dir == rt.worktrees_repo_dir.resolve()
        assert srv.run_dir == rt.run_dir.resolve()

        for wid in ("w1", "w2", "w3"):
            wt = rt.worktrees_root / wid
            assert (wt / ".git").read_text(encoding="utf-8").strip() == f"gitdir: ../../worktrees.git/worktrees/{wid}"

        res_top = srv._execute_git(RpcRequestFrame(argv=("rev-parse", "--show-toplevel"), cwd="/app", worker_id="w1"))
        assert res_top.exit_code == 0 and res_top.stdout.strip() == "/app"
        res_cfg = srv._execute_git(
            RpcRequestFrame(argv=("config", "--list", "--show-origin"), cwd="/app", worker_id="w1")
        )
        assert res_cfg.exit_code == 0
        assert str(run_dir) not in res_cfg.stdout
        assert str(tmp_path) not in res_cfg.stdout
    finally:
        rt.close()


def test_single_agent_git_wires_all_rpc_paths_and_relative_worktree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify N=1 Git (`run_single_agent`) wires all 4 paths into `GitRpcServer` and writes relative `.git`."""
    from pf_plugins.harbor.adapter import SeedWorkspaceInfo
    from pf_plugins.harbor.docker import ImageRuntimeInfo
    from pf_plugins.harbor.spec import load_task_spec
    from pf_runner import single_agent as single_mod
    from pf_runner.contracts import Arm
    from pf_runner.host_provider import Provider

    native_bins = _make_stub_native_bins(tmp_path)
    run_dir = tmp_path / "run-n1-wiring"
    seed_src = tmp_path / "seed_n1"
    seed_src.mkdir()
    (seed_src / "app.py").write_text("x = 1\n", encoding="utf-8")

    task_dir = tmp_path / "ws4-n1-task"
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "task.toml").write_text(
        'version = "1.0"\nartifacts = ["/app/app.py"]\n[metadata]\nname = "ws4-n1-wire"\n',
        encoding="utf-8",
    )
    (task_dir / "instruction.md").write_text("test\n", encoding="utf-8")
    (task_dir / "environment" / "Dockerfile").write_text("FROM alpine:3.20\nWORKDIR /app\n", encoding="utf-8")

    rt_info = ImageRuntimeInfo(
        image="stub:latest",
        workdir="/app",
        user_spec="1000:1000",
        uid=1000,
        gid=1000,
        username="user",
    )

    class _StubCtr:
        container_id = "ctr-n1-stub"
        name = "ctr-n1-stub"

        def remove(self, force: bool = True) -> None:
            _ = force

    class _StubAdapter:
        docker_bin = "docker"

        def ensure_agent_image(self, _spec: Any) -> str:
            return "stub:latest"

        def inspect_agent_runtime(self, _image: str, *, workdir: str) -> ImageRuntimeInfo:
            return rt_info

        def prepare_anti_cheat_mounts(self, _info: ImageRuntimeInfo) -> tuple[Any, ...]:
            return ()

        def extract_seed_workspace(self, _spec: Any, dest: Path, *, image: str | None = None) -> SeedWorkspaceInfo:
            shutil.copytree(seed_src, dest)
            return SeedWorkspaceInfo(
                dest_dir=dest,
                image=image or "stub:latest",
                workdir="/app",
                runtime_info=rt_info,
                extracted_entries=1,
                skipped_protected_relpaths=(),
                anti_cheat_mounts=(),
            )

        def start_agent_container(self, *_args: Any, **_kwargs: Any) -> _StubCtr:
            return _StubCtr()

    captured_rpc: list[GitRpcServer] = []
    orig_git_rpc_cls = single_mod.GitRpcServer

    def _capture_git_rpc(*args: Any, **kwargs: Any) -> GitRpcServer:
        inst = orig_git_rpc_cls(*args, **kwargs)
        captured_rpc.append(inst)
        return inst

    class _StubCtw:
        def __init__(self, container_id: str, **kwargs: Any) -> None:
            self.container_id = container_id
            self.identity = {"kind": "container", "container_id": container_id, "workdir": kwargs["workdir"]}

        def configure_cancellation(self, **_kwargs: Any) -> None:
            return None

    monkeypatch.setattr(single_mod, "inspect_image_default_path", lambda *_a, **_kw: "/usr/bin:/bin")
    monkeypatch.setattr(single_mod, "GitRpcServer", _capture_git_rpc)
    monkeypatch.setattr(single_mod, "ContainerToolWorkspace", _StubCtw)
    monkeypatch.setattr(
        single_mod,
        "run_session",
        lambda *_a, **_kw: {"phase": "complete", "pause": None, "turns": 1, "total_tokens": 10},
    )

    spec = load_task_spec(task_dir)
    single_mod.run_single_agent(
        task_dir,
        Arm.GIT,
        run_dir,
        run_id="TB4-R3-ws4-n1-Git-002",
        model="deepseek-v4.1-flash",
        provider=Provider(
            provider="opencode",
            endpoint="https://example.invalid/v1/chat/completions",
            api_key_env="DUMMY_API_KEY",
            model="deepseek-v4.1-flash",
            protocol="chat_completions",
        ),
        native_bin_dir=native_bins,
        adapter=_StubAdapter(),  # type: ignore[arg-type]
        spec=spec,
        host_user_fallback=False,
        skip_verifier=True,
    )

    assert len(captured_rpc) == 1
    srv = captured_rpc[0]
    git_state = (run_dir / GIT_STATE_DIRNAME).resolve()
    assert srv.bare_repo_dir == git_state / "bare.git"
    assert srv.git_state_dir == git_state
    assert srv.worktrees_repo_dir == git_state / "worktrees.git"
    assert srv.run_dir == run_dir.resolve()
    dot_git = (git_state / "worktrees" / "w1" / ".git").read_text(encoding="utf-8").strip()
    assert dot_git == "gitdir: ../../worktrees.git/worktrees/w1"


