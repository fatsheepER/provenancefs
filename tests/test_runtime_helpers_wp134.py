"""Unit tests for NOTE-508 Phase 1 foundation helpers (WP-1/3/4/6).

Covers:
1. `pf_runner.contracts`: `RunMode.SINGLE`, unchanged schema versions, atomic
   `write_run_config`/`load_run_config` with all WP-6 fields, and `collect_repo_git_metadata`.
2. `pf_runner.pf_runtime`: module-level `make_container_at_base_runner` (Harbor spec mode,
   pure `--docker-image` `spec=None` fallback, allow_other/rslave ordering, passthrough mounts,
   chown & cleanup, cancellation, and `PFRuntime._make_at_base_runner` delegation) plus public
   `select_passthrough_dep_entries` / `build_trace_skip_prefixes` exports and `_` aliases.
3. `pf_runner.single_prompts`: header constants, arm-identical `build_single_agent_task_prompt`,
   strictly symmetric `build_single_agent_system_prompt` and `build_post_fork_system_prompt`
   (< 80 char diff, zero board/`[INTEGRATION]`/`[shared]`/forced-commit/countdown bias), and
   neutral `build_fork_continuation_handoff`.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import pf_runner.pf_runtime as pf_rt_mod
from pf_core.store import Store
from pf_plugins.harbor.adapter import HarborAdapter
from pf_plugins.harbor.docker import ExecResult, MountSpec
from pf_plugins.harbor.spec import ArtifactSpec, load_task_spec
from pf_runner.board import BoardService
from pf_runner.contracts import (
    RUN_CONFIG_FILENAME,
    RUN_CONFIG_SCHEMA_VERSION,
    RUN_CONFIG_WP6_FIELDS,
    RUN_STATE_SCHEMA_VERSION,
    SUMMARY_SCHEMA_VERSION,
    Arm,
    RunMode,
    RunState,
    RunStatus,
    SummaryMetrics,
    collect_repo_git_metadata,
    load_run_config,
    write_run_config,
)
from pf_runner.pf_runtime import (
    PFRuntime,
    _AtBaseExecResult,
    _build_trace_skip_prefixes,
    _select_passthrough_dep_entries,
    build_trace_skip_prefixes,
    make_container_at_base_runner,
    select_passthrough_dep_entries,
)
from pf_runner.single_prompts import (
    _FORK_CONTINUATION_HEADER,
    _ORIGINAL_TASK_HEADER,
    FORK_CONTINUATION_HEADER,
    ORIGINAL_TASK_HEADER,
    build_fork_continuation_handoff,
    build_post_fork_system_prompt,
    build_single_agent_system_prompt,
    build_single_agent_task_prompt,
    build_single_agent_workspace_prompt,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_dummy_task_spec(tmp_path: Path, *, artifacts: list[str] | None = None) -> Any:
    task_dir = tmp_path / "sample-task"
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "environment" / "Dockerfile").write_text("FROM scratch\nWORKDIR /app\n", encoding="utf-8")
    arts = artifacts if artifacts is not None else []
    arts_toml = json.dumps(arts)
    (task_dir / "task.toml").write_text(
        f'schema_version = "2.0"\nartifacts = {arts_toml}\n[task]\nname = "sample/task"\n',
        encoding="utf-8",
    )
    (task_dir / "instruction.md").write_text(
        "  Implement feature X and verify all unit tests pass.\n",
        encoding="utf-8",
    )
    return load_task_spec(task_dir)


def _init_store_with_seed_scratch(run_dir: Path) -> Store:
    seed = run_dir / "pf-state" / "seed"
    (seed / "src").mkdir(parents=True)
    (seed / "src" / "main.ts").write_text("export const x = 1;\n", encoding="utf-8")
    (seed / "node_modules" / "pkg").mkdir(parents=True)
    (seed / "node_modules" / "pkg" / "index.js").write_text("module.exports = 1;\n", encoding="utf-8")
    (seed / "web" / "node_modules" / "react").mkdir(parents=True)
    (seed / "web" / "node_modules" / "react" / "index.js").write_text("module.exports = 2;\n", encoding="utf-8")
    (seed / "dist").mkdir(parents=True)
    (seed / "dist" / "out.js").write_text("console.log(1);\n", encoding="utf-8")

    db_path = run_dir / "pf-state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="wp134-unit", prefer_reflink=False)
    store.dispatch("w1", worker_id="w1", prefer_reflink=False)
    return store


# ---------------------------------------------------------------------------
# 1. pf_runner/contracts.py: RunMode.SINGLE, run_config I/O, git metadata
# ---------------------------------------------------------------------------


def test_run_mode_single_and_schema_versions_unchanged() -> None:
    assert RunMode.SINGLE == "single"
    assert RunMode("single") is RunMode.SINGLE
    assert {str(m) for m in RunMode} == {"free-collab", "track-a", "single", "silent-prefix", "resume-fork"}
    assert RUN_STATE_SCHEMA_VERSION == "pf.run_state.v1"
    assert SUMMARY_SCHEMA_VERSION == "pf.summary.v1"

    state = RunState(
        run_id="TB4-R2-1.1-PF-001",
        task_slug="react-lead-form",
        arm=Arm.PF,
        mode=RunMode.SINGLE,
        status=RunStatus.RUNNING,
        workers_count=1,
        model="gpt-5.4",
        provider="codex",
        git_commit_short="eea1cf9",
    )
    restored_state = RunState.from_json(state.to_json())
    assert restored_state == state
    assert restored_state.mode is RunMode.SINGLE

    summary = SummaryMetrics(
        run_id="TB4-R2-1.1-PF-001",
        task_slug="react-lead-form",
        arm=Arm.PF,
        mode=RunMode.SINGLE,
        status=RunStatus.COMPLETED,
        workers_count=1,
        model="gpt-5.4",
        provider="codex",
        git_commit_short="eea1cf9",
        started_at="2026-12-11T00:00:00Z",
    )
    restored_summary = SummaryMetrics.from_json(summary.to_json())
    assert restored_summary == summary
    assert restored_summary.mode is RunMode.SINGLE


def test_write_and_load_run_config_wp6_fields_atomic_and_utf8(tmp_path: Path) -> None:
    run_dir = tmp_path / "nested" / "run-wp6"
    original_cfg: dict[str, Any] = {
        "mode": RunMode.SINGLE,
        "run_id": "TB4-R2-1.1-PF-001",
        "task_slug": "react-lead-form",
        "task_dir": Path("/tmp/tasks/react-lead-form"),
        "arm": Arm.PF,
        "workers_count": 1,
        "model": "gpt-5.4",
        "provider": "codex",
        "reasoning_effort": "medium",
        "reasoning_summary": "concise",
        "compact_threshold_tokens": 120_000,
        "compact_tail_tokens": 16_000,
        "wall_timeout_sec": 3600,
        "max_total_tokens": 300_000_000,
        "allow_internet": False,
        "host_user_fallback": False,
        "checkpoint_dir": Path("/tmp/ckpts/c1"),
        "fork_at_turns": None,
        "fork_at_tokens": 80_000,
        "repo_root": REPO_ROOT,
        "git_commit_short": "eea1cf9",
        "git_dirty": False,
        "note": "中文备注",
    }

    written_path = write_run_config(run_dir, original_cfg)
    assert written_path == run_dir / RUN_CONFIG_FILENAME
    assert written_path.is_file()

    # Caller's dict must not be mutated.
    assert "schema_version" not in original_cfg
    assert isinstance(original_cfg["task_dir"], Path)

    # No lingering temporary files from atomic write.
    leftovers = [p.name for p in run_dir.iterdir() if p.name != RUN_CONFIG_FILENAME]
    assert leftovers == []

    # Pretty-printed UTF-8 JSON with indent=2 and non-escaped UTF-8 characters.
    raw_text = written_path.read_text(encoding="utf-8")
    assert raw_text.endswith("\n")
    assert '\n  "mode": "single",' in raw_text
    assert "中文备注" in raw_text

    loaded = load_run_config(run_dir)
    assert loaded is not None
    assert loaded["schema_version"] == RUN_CONFIG_SCHEMA_VERSION
    for field_name in RUN_CONFIG_WP6_FIELDS:
        assert field_name in loaded, f"Missing WP-6 field {field_name}"
    assert loaded["mode"] == "single"
    assert loaded["arm"] == "pf"
    assert loaded["task_dir"] == "/tmp/tasks/react-lead-form"
    assert loaded["checkpoint_dir"] == "/tmp/ckpts/c1"
    assert loaded["fork_at_turns"] is None
    assert loaded["fork_at_tokens"] == 80_000
    assert loaded["git_dirty"] is False

    # Atomic overwrite updates cleanly.
    loaded["git_dirty"] = True
    write_run_config(run_dir, loaded)
    reloaded = load_run_config(run_dir)
    assert reloaded is not None
    assert reloaded["git_dirty"] is True


def test_load_run_config_missing_corrupted_or_non_object(tmp_path: Path) -> None:
    assert load_run_config(tmp_path / "does-not-exist") is None

    bad_json_dir = tmp_path / "bad-json"
    bad_json_dir.mkdir()
    (bad_json_dir / RUN_CONFIG_FILENAME).write_text("{not valid json", encoding="utf-8")
    assert load_run_config(bad_json_dir) is None

    list_json_dir = tmp_path / "list-json"
    list_json_dir.mkdir()
    (list_json_dir / RUN_CONFIG_FILENAME).write_text("[1, 2, 3]\n", encoding="utf-8")
    assert load_run_config(list_json_dir) is None


def test_collect_repo_git_metadata_clean_dirty_and_non_git(tmp_path: Path) -> None:
    # Real git repository: clean -> dirty
    repo = tmp_path / "mini-repo"
    repo.mkdir()
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Tester",
        "GIT_AUTHOR_EMAIL": "tester@example.com",
        "GIT_COMMITTER_NAME": "Tester",
        "GIT_COMMITTER_EMAIL": "tester@example.com",
    }
    subprocess.run(["git", "init", "--quiet", "--initial-branch=main"], cwd=repo, env=env, check=True)
    (repo / "README.md").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, env=env, check=True)
    subprocess.run(["git", "commit", "--quiet", "-m", "chore: init"], cwd=repo, env=env, check=True)

    short_hash, dirty = collect_repo_git_metadata(repo)
    assert len(short_hash) == 7
    assert re.fullmatch(r"[0-9a-f]{7}", short_hash) is not None
    assert dirty is False

    (repo / "untracked.txt").write_text("dirty\n", encoding="utf-8")
    short_hash_dirty, dirty_after = collect_repo_git_metadata(repo)
    assert short_hash_dirty == short_hash
    assert dirty_after is True

    # Non-git directory falls back cleanly without raising.
    non_git = tmp_path / "plain-dir"
    non_git.mkdir()
    unknown_hash, unknown_dirty = collect_repo_git_metadata(non_git)
    assert unknown_hash == "unknown"
    assert unknown_dirty is False

    # Current repo root returns a 7-char hash and a bool.
    cur_hash, cur_dirty = collect_repo_git_metadata(REPO_ROOT)
    assert len(cur_hash) == 7
    assert isinstance(cur_dirty, bool)


# ---------------------------------------------------------------------------
# 2. pf_runner/pf_runtime.py: WP-3 make_container_at_base_runner & WP-4 exports
# ---------------------------------------------------------------------------


def test_wp4_public_exports_and_underscore_aliases(tmp_path: Path) -> None:
    assert _select_passthrough_dep_entries is select_passthrough_dep_entries
    assert _build_trace_skip_prefixes is build_trace_skip_prefixes

    scratch = tmp_path / "scratch"
    (scratch / "node_modules").mkdir(parents=True)
    (scratch / "sub" / ".venv").mkdir(parents=True)
    (scratch / "dist").mkdir(parents=True)

    selected = select_passthrough_dep_entries(["node_modules", "sub/.venv", "dist"], scratch)
    assert [rel for rel, _ in selected] == ["node_modules", "sub/.venv"]

    prefixes = build_trace_skip_prefixes("/app/", ["node_modules", "sub/.venv/", "dist", "../bad"])
    assert prefixes == ("/app/node_modules", "/app/sub/.venv", "/app/dist")


def test_make_container_at_base_runner_requires_image(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="agent_image or docker_image"):
        make_container_at_base_runner(
            pf_state_dir=tmp_path / "pf-state",
            run_id="r1",
            worker_id="w1",
            session_id="w1",
            fuse_uid=1000,
            fuse_gid=1000,
        )


@pytest.mark.parametrize("allow_other_mode", [True, False])
def test_make_container_at_base_runner_spec_none_docker_image_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    allow_other_mode: bool,
) -> None:
    """WP-3: Pure `--docker-image` mode (`spec=None`) runs cleanly without RuntimeError."""
    run_dir = tmp_path / f"pure-img-{allow_other_mode}"
    store = _init_store_with_seed_scratch(run_dir)

    events: list[str] = []
    seen_cfgs: list[Any] = []
    seen_exec_kwargs: list[dict[str, Any]] = []
    created_calls: list[tuple[Any, bool, tuple[str, ...]]] = []
    removed_calls: list[Any] = []

    class _FakeMountedSnapshot:
        def __init__(self, _db: Any, _pub: int, mp: Path, **_kw: Any) -> None:
            self.mp = Path(mp)

        def start(self) -> _FakeMountedSnapshot:
            events.append("snap.start")
            (self.mp / "sub").mkdir(parents=True, exist_ok=True)
            return self

        def stop(self) -> None:
            events.append("snap.stop")

    class _FakeAgentContainer:
        def __init__(self, cfg: Any, **_kw: Any) -> None:
            self.cfg = cfg
            self.container_id = "pure-ab-ctr"
            seen_cfgs.append(cfg)

        def start(self) -> None:
            events.append("ctr.start")

        def exec(self, cmd: list[str], **_kw: Any) -> ExecResult:
            events.append(f"ctr.exec:{cmd[0]}")
            return ExecResult(exit_code=0, stdout="", stderr="", duration_ms=1)

        def remove(self, force: bool = True) -> None:
            events.append("ctr.remove")

    def _fake_exec(ctr: Any, argv: Any, **kw: Any) -> _AtBaseExecResult:
        events.append("exec_ephemeral")
        seen_exec_kwargs.append({"argv": list(argv), **kw})
        return _AtBaseExecResult(returncode=0, stdout=b"pure-ok\n", stderr=b"", duration_ms=7)

    monkeypatch.setattr(pf_rt_mod, "MountedSnapshot", _FakeMountedSnapshot)
    monkeypatch.setattr(pf_rt_mod, "AgentContainer", _FakeAgentContainer)
    monkeypatch.setattr(pf_rt_mod, "_exec_in_ephemeral_container", _fake_exec)

    runner = make_container_at_base_runner(
        adapter=None,
        spec=None,
        agent_image=None,
        docker_image="python:3.12-slim",
        workdir="/custom/work",
        pf_state_dir=run_dir / "pf-state",
        run_id="TB4-R2-fork-001",
        worker_id="w1",
        session_id="prefix_s1",
        fuse_uid=0 if allow_other_mode else os.getuid(),
        fuse_gid=0 if allow_other_mode else os.getgid(),
        effective_user=None if allow_other_mode else f"{os.getuid()}:{os.getgid()}",
        effective_home=None if allow_other_mode else "/tmp",
        effective_allow_other=allow_other_mode,
        allow_internet=True,
        ac_mounts=(MountSpec(source="/ro/secret", target="/custom/work/secret", read_only=True),),
        on_container_created=lambda ctr, root, targets: created_calls.append((ctr, root, targets)),
        on_container_removed=lambda ctr: removed_calls.append(ctr),
    )

    try:
        res = runner(
            store=store,
            publication=1,
            argv=["pytest", "-q"],
            command="pytest -q",
            cwd="sub",
        )
        assert res.returncode == 0
        assert res.stdout == b"pure-ok\n"
        assert len(seen_cfgs) == 1
        cfg = seen_cfgs[0]
        assert cfg.image == "python:3.12-slim"
        assert cfg.workdir == "/custom/work"
        assert cfg.allow_internet is True
        assert cfg.extra_labels == {
            "org.provenancefs.role": "at-base",
            "org.provenancefs.parent-worker-id": "w1",
        }
        assert seen_exec_kwargs[0]["container_cwd"] == "/custom/work/sub"
        assert len(created_calls) == 1
        assert len(removed_calls) == 1

        mount_targets = {m.target for m in cfg.extra_mounts}
        assert "/custom/work/secret" in mount_targets
        assert "/custom/work/dist" not in mount_targets
        if allow_other_mode:
            assert "/custom/work/node_modules" in mount_targets
            assert "/custom/work/web/node_modules" in mount_targets
            assert cfg.workspace_bind_propagation is None
            assert events.index("snap.start") < events.index("ctr.start")
            assert events.index("ctr.exec:find") < events.index("ctr.remove") < events.index("snap.stop")
        else:
            assert "/custom/work/node_modules" not in mount_targets
            assert cfg.workspace_bind_propagation == "rslave"
            assert events.index("ctr.start") < events.index("snap.start")
            assert events.index("ctr.remove") < events.index("snap.stop")

        assert list((run_dir / "pf-state" / "snapshots-tmp").iterdir()) == []
    finally:
        store.close()


def test_make_container_at_base_runner_pre_cancelled_returns_143(tmp_path: Path) -> None:
    run_dir = tmp_path / "cancelled"
    store = _init_store_with_seed_scratch(run_dir)
    ev = threading.Event()
    ev.set()

    runner = make_container_at_base_runner(
        docker_image="alpine:latest",
        pf_state_dir=run_dir / "pf-state",
        run_id="r-cancel",
        worker_id="w1",
        session_id="w1",
        fuse_uid=1000,
        fuse_gid=1000,
    )
    try:
        res = runner(
            store=store,
            publication=1,
            argv=["echo", "hi"],
            command="echo hi",
            cwd=".",
            cancel_event=ev,
        )
        assert res.returncode == 143
        assert res.cancelled is True
        assert not (run_dir / "pf-state" / "snapshots-tmp").exists()
    finally:
        store.close()


def test_pf_runtime_make_at_base_runner_delegates_to_public_factory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = _make_dummy_task_spec(tmp_path)
    run_dir = tmp_path / "delegate-run"
    store = _init_store_with_seed_scratch(run_dir)
    board = BoardService(run_dir / "board.sqlite3")
    monkeypatch.setattr(pf_rt_mod, "is_user_allow_other_enabled", lambda: True)

    captured_factory_kwargs: list[dict[str, Any]] = []
    real_factory = pf_rt_mod.make_container_at_base_runner

    def _spy_factory(**kwargs: Any) -> Any:
        captured_factory_kwargs.append(dict(kwargs))
        return real_factory(**kwargs)

    monkeypatch.setattr(pf_rt_mod, "make_container_at_base_runner", _spy_factory)

    active_during_exec: dict[str, Any] = {}

    class _FakeMountedSnapshot:
        def __init__(self, _db: Any, _pub: int, mp: Path, **_kw: Any) -> None:
            self.mp = Path(mp)

        def start(self) -> _FakeMountedSnapshot:
            return self

        def stop(self) -> None:
            return None

    class _FakeAgentContainer:
        def __init__(self, cfg: Any, **_kw: Any) -> None:
            self.cfg = cfg
            self.container_id = "deleg-ctr-1"

        def start(self) -> None:
            return None

        def exec(self, _cmd: list[str], **_kw: Any) -> ExecResult:
            return ExecResult(exit_code=0, stdout="", stderr="", duration_ms=1)

        def remove(self, force: bool = True) -> None:
            return None

    adapter = HarborAdapter()
    rt = PFRuntime(
        run_dir=run_dir,
        run_id="TB4-R2-1.2-PF-001",
        spec=spec,
        adapter=adapter,
        board=board,
        board_rpc_dir=run_dir / "board-rpc",
        host_user_fallback=False,
        allow_internet=False,
        agent_image="dummy:latest",
    )

    def _fake_exec(ctr: Any, _argv: Any, **_kw: Any) -> _AtBaseExecResult:
        active_during_exec["in_set"] = ctr in rt._at_base_containers
        active_during_exec["chown_entry"] = rt._at_base_container_chown.get(ctr)
        return _AtBaseExecResult(returncode=0, stdout=b"ok", stderr=b"", duration_ms=2)

    monkeypatch.setattr(pf_rt_mod, "MountedSnapshot", _FakeMountedSnapshot)
    monkeypatch.setattr(pf_rt_mod, "AgentContainer", _FakeAgentContainer)
    monkeypatch.setattr(pf_rt_mod, "_exec_in_ephemeral_container", _fake_exec)

    try:
        runner = rt._make_at_base_runner(
            worker_id="w1",
            session_id="w1",
            fuse_uid=0,
            fuse_gid=0,
            effective_user=None,
            effective_home=None,
            ac_mounts=(),
        )
        assert len(captured_factory_kwargs) == 1
        kw = captured_factory_kwargs[0]
        assert kw["adapter"] is adapter
        assert kw["spec"] is spec
        assert kw["agent_image"] == "dummy:latest"
        assert kw["pf_state_dir"] == rt.pf_state_dir
        assert kw["run_id"] == "TB4-R2-1.2-PF-001"
        assert kw["worker_id"] == "w1"
        assert kw["session_id"] == "w1"
        assert kw["effective_allow_other"] is True

        res = runner(store=store, publication=1, argv=["true"], command="true", cwd=".")
        assert res.returncode == 0
        assert active_during_exec["in_set"] is True
        assert active_during_exec["chown_entry"] == (True, ("/app/node_modules", "/app/web/node_modules"))
        # Cleaned up after completion.
        assert len(rt._at_base_containers) == 0
        assert len(rt._at_base_container_chown) == 0
    finally:
        store.close()
        board.close()


# ---------------------------------------------------------------------------
# 3. pf_runner/single_prompts.py: Symmetric prompts & handoff headers
# ---------------------------------------------------------------------------


_FORBIDDEN_SINGLE_PATTERNS = (
    "[INTEGRATION]",
    "board list",
    "board claim",
    "board post",
    "board done",
    "board finalize",
    "board note",
    "[shared]",
    "peer worker",
    "multi-worker",
    "turns remaining",
    "time remaining",
    "countdown",
    "hurry",
    "running out of time",
    "must commit",
    "must publish",
    "required to commit",
    "required to publish",
)


def test_prompt_header_constants_exact() -> None:
    assert ORIGINAL_TASK_HEADER == "[Original Task Requirements]"
    assert FORK_CONTINUATION_HEADER == "[Session Continuation Handoff]"
    assert _ORIGINAL_TASK_HEADER == ORIGINAL_TASK_HEADER
    assert _FORK_CONTINUATION_HEADER == FORK_CONTINUATION_HEADER


def test_build_single_agent_task_prompt_symmetric_and_complete(tmp_path: Path) -> None:
    spec = _make_dummy_task_spec(tmp_path, artifacts=["/app/src", "/app/dist/bundle.js"])
    prompt_a = build_single_agent_task_prompt(spec)
    prompt_b = build_single_agent_task_prompt(spec)
    assert prompt_a == prompt_b

    assert prompt_a.startswith("# Task: sample-task\n\n")
    assert "Implement feature X and verify all unit tests pass." in prompt_a
    assert "## Expected Deliverables" in prompt_a
    assert "/app/src, /app/dist/bundle.js" in prompt_a
    assert "`/app`" in prompt_a
    assert "`/tmp`" in prompt_a
    assert "verified directly from the active workspace" in prompt_a

    lowered = prompt_a.lower()
    for forbidden in _FORBIDDEN_SINGLE_PATTERNS:
        assert forbidden.lower() not in lowered, f"Unexpected {forbidden!r} in task prompt"
    assert "trunk" not in lowered

    # Fallback when artifacts is empty uses workdir, and handles duck-typed specs cleanly.
    duck_spec = SimpleNamespace(
        slug="duck-task",
        workdir="/workspace",
        instruction_text="Build widget.",
        artifacts=(ArtifactSpec(source="/workspace/out.bin"),),
    )
    duck_prompt = build_single_agent_task_prompt(duck_spec)
    assert "# Task: duck-task" in duck_prompt
    assert "/workspace/out.bin" in duck_prompt
    assert "`/workspace`" in duck_prompt

    no_art_spec = SimpleNamespace(slug="minimal", workdir="/work", instruction_text="Fix bug.", artifacts=())
    no_art_prompt = build_single_agent_task_prompt(no_art_spec)
    assert "`/work`" in no_art_prompt
    assert "Fix bug." in no_art_prompt


def test_single_agent_system_prompts_symmetry_and_content() -> None:
    git_prompt = build_single_agent_system_prompt("git")
    pf_prompt = build_single_agent_system_prompt("pf")
    assert build_single_agent_system_prompt(Arm.GIT) == git_prompt
    assert build_single_agent_system_prompt(Arm.PF) == pf_prompt

    # Structural parity (equal bullet count) and bounded length difference (TB4-R3 Level 1).
    assert git_prompt.count("\n- ") == pf_prompt.count("\n- ")
    assert abs(len(git_prompt) - len(pf_prompt)) < 250

    # Git arm required Level 1 commands and non-forced checkpoint semantics (DEF-12-6).
    for token in (
        "Workspace Tool Reference (Git)",
        "git status -sb",
        "git diff",
        "git diff --cached",
        "git log --oneline",
        "git show <ref>:<path>",
        "git ls-files",
        "git restore <paths>",
        "git restore --source=HEAD <paths>",
        "git stash",
        "git stash pop",
        "git archive <ref>",
        "git add <paths>",
        'git commit -m "<message>"',
        "committing or pushing is optional",
        "Delivery uses your active workspace directly",
    ):
        assert token in git_prompt, f"Missing {token!r} in Git single-agent system prompt"
    assert "no remote push/pull" not in git_prompt

    # PF arm required Level 1 commands and non-forced publish semantics.
    for token in (
        "Workspace Tool Reference (PF)",
        "ProvenanceFS",
        "pf status [--all]",
        "pf diff [paths...]",
        "pf diff path@vA path@vB",
        "pf log [path] [--dead-ends]",
        "pf show <path@vN|dN|aN>",
        "pf cat <path@vN>",
        "pf check [paths...]",
        "pf impact [paths...]",
        "pf discard [paths...]",
        "rm",
        "pf run --check -- <cmd>",
        "pf run --at-base -- <cmd>",
        'pf publish [paths...] -m "<message>"',
        "publishing is optional",
        "Delivery uses your active workspace directly",
        "does not imply failure or block publication",
        "[scratch] ignore",
        "[derived] include",
        "[tests] include",
    ):
        assert token in pf_prompt, f"Missing {token!r} in PF single-agent system prompt"

    # Zero board / [INTEGRATION] / [shared] / countdowns / forced commits in either arm.
    for label, text in (("git", git_prompt), ("pf", pf_prompt)):
        lowered = text.lower()
        for forbidden in _FORBIDDEN_SINGLE_PATTERNS:
            assert forbidden.lower() not in lowered, f"Forbidden {forbidden!r} found in {label} prompt"

    # Invalid arm raises ValueError.
    with pytest.raises(ValueError):
        build_single_agent_system_prompt("svn")


def test_post_fork_system_prompts_reuse_and_symmetry() -> None:
    git_ws = build_single_agent_workspace_prompt("git")
    pf_ws = build_single_agent_workspace_prompt("pf")
    git_fork = build_post_fork_system_prompt("git")
    pf_fork = build_post_fork_system_prompt("pf")
    assert build_post_fork_system_prompt(Arm.GIT) == git_fork
    assert build_post_fork_system_prompt(Arm.PF) == pf_fork

    assert git_ws in git_fork
    assert pf_ws in pf_fork
    assert abs(len(git_fork) - len(pf_fork)) < 250

    # Arm-specific neutral factual fork sentences.
    for token in ("recorded in the background", "pf status", "pf log", "pf show", "pf check", "pf impact"):
        assert token in pf_fork
    for token in ("HEAD", "initial seed", "git status -sb", "git diff", "git log", "git show"):
        assert token in git_fork

    for label, text in (("git_fork", git_fork), ("pf_fork", pf_fork)):
        lowered = text.lower()
        for forbidden in _FORBIDDEN_SINGLE_PATTERNS:
            assert forbidden.lower() not in lowered, f"Forbidden {forbidden!r} found in {label} prompt"


def test_fork_continuation_handoff_is_neutral_and_concise() -> None:
    handoff = build_fork_continuation_handoff()
    assert handoff.startswith(f"{FORK_CONTINUATION_HEADER}\n")
    lowered = handoff.lower()
    assert "compacted" in lowered
    assert "workspace" in lowered
    assert "original task requirements" in lowered
    assert "handoff summary" in lowered
    assert "objective workspace snapshot" in lowered
    assert "avoid redoing completed work" in lowered

    # Zero arm bias or countdowns.
    for forbidden in (*_FORBIDDEN_SINGLE_PATTERNS, "git", "provenancefs", "pf status", "pf log"):
        assert forbidden.lower() not in lowered, f"Forbidden {forbidden!r} found in continuation handoff"
