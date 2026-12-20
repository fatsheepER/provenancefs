"""Comprehensive unit & offline E2E tests for Track B Fork Protocol fixes (WP-2 through WP-6).

Covers:
- WP-2: Original task anchoring, `[Session Continuation Handoff]` framing, symmetric Git/PF
  system & user prompts, `compact_tail_tokens=0`, Harbor `build_single_agent_task_prompt(spec)`,
  and preservation across repeated Tier-2 compactions.
- WP-3: Container `at_base_runner` wired into BOTH `rpc_runner` and `tool_runner` `ValidationRunner`
  instances in `run_fork_arm()` Docker PF mode (Harbor `spec is not None` AND plain `--docker-image`),
  plus ephemeral container cleanup on teardown.
- WP-4: `seed_scratch` passthrough dep mounts (`select_passthrough_dep_entries`),
  `pf-trace --skip-prefix` (`build_trace_skip_prefixes`), and `_chown_root_owned_best_effort`
  teardown in BOTH `run_silent_prefix()` and `run_fork_arm()` PF Docker mode.
- WP-5: `ForkManifest.completed_before_fork` & `stop_reason` (with legacy `from_dict` defaults),
  early completion warning & `_verify_checkpoint_integrity` warn-only checks (including
  `zero_pf_leakage_verified=False`), ZERO `PF_SHARED_DIR` mounts/env vars in `run_silent_prefix()`,
  and strengthened `_audit_zero_pf_leakage()` rejecting ANY `PF_*` container env var.
- WP-6: `<checkpoint_dir>/_prefix_run/` working dir preservation, `run_config.json` (all WP-6
  fields) and real-time `run_state.json` (`on_progress`, start/pause/error/complete), plus
  in-place `resume=True` for BOTH `run_silent_prefix()` and `run_fork_arm()` (PF and Git arms)
  with warn-only drift checks.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import pf_runner.fork_protocol as fp_mod
from pf_core.contracts import (
    CONTAINER_BIN_DIR,
    PF_SHARED_DIR,
    PF_SHARED_DIR_ENV,
    PF_TRACE_DIR,
    STORE_DB_FILENAME,
)
from pf_core.store import SEED_SCRATCH_DIRNAME, SEED_SCRATCH_MANIFEST_FILENAME
from pf_plugins.harbor.docker import MountSpec
from pf_runner.compaction import (
    _COMPACTION_SUMMARY_HEADER,
    _WORKSPACE_SNAPSHOT_HEADER,
)
from pf_runner.contracts import (
    RUN_CONFIG_FILENAME,
    RUN_CONFIG_WP6_FIELDS,
    RUN_STATE_FILENAME,
    SESSION_DB_FILENAME,
    WORKERS_DIRNAME,
    Arm,
    RunMode,
    RunStatus,
    load_run_config,
)
from pf_runner.fork_protocol import (
    FORK_MANIFEST_FILENAME,
    FORK_PREFIX_RUN_DIRNAME,
    FORK_SUMMARY_FILENAME,
    FORK_WORKSPACE_DIRNAME,
    ForkManifest,
    _audit_zero_pf_leakage,
    _start_silent_prefix_container,
    _verify_checkpoint_integrity,
    build_post_fork_system_prompt,
    inject_recovery_snapshot_messages,
    resume_fork,
    run_fork_arm,
    run_silent_prefix,
)
from pf_runner.host_provider import Provider
from pf_runner.single_prompts import (
    FORK_CONTINUATION_HEADER,
    ORIGINAL_TASK_HEADER,
    build_fork_continuation_handoff,
    build_single_agent_task_prompt,
)
from pf_runner.single_prompts import (
    build_post_fork_system_prompt as shared_build_post_fork_system_prompt,
)

pytestmark = pytest.mark.real_stack


def _make_tool_call(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def _five_section_summary(note: str = "step progress") -> str:
    return (
        f"## 当前目标与子单\n- {note}\n\n"
        "## 已完成改动与产物\n- 更新 `app.txt`\n\n"
        "## 已验证通过与失败项\n- 基础检查通过\n\n"
        "## 已排除的死胡同与约束\n- 严禁依赖容器内 Python\n\n"
        "## 未决问题与下一步\n- 完成剩余验证并交付\n"
    )


def _list_fuse_mounts_under(prefix: Path) -> list[str]:
    prefix_str = str(prefix.resolve())
    found: list[str] = []
    for line in Path("/proc/mounts").read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[1].startswith(prefix_str) and "fuse" in parts[2]:
            found.append(parts[1])
    return found


def _make_provider(*, threshold: int = 64_000, tail: int = 16_000) -> Provider:
    return Provider.opencode_deepseek_v41_flash(
        compact_threshold_tokens=threshold,
        compact_tail_tokens=tail,
    )


# ---------------------------------------------------------------------------
# WP-2: Original task anchoring, continuation framing & symmetric prompts
# ---------------------------------------------------------------------------


def test_wp2_post_fork_system_prompt_delegates_and_is_symmetric() -> None:
    git_prompt = build_post_fork_system_prompt(Arm.GIT)
    pf_prompt = build_post_fork_system_prompt(Arm.PF)
    assert git_prompt == shared_build_post_fork_system_prompt(Arm.GIT)
    assert pf_prompt == shared_build_post_fork_system_prompt(Arm.PF)
    assert git_prompt.count("\n- ") == pf_prompt.count("\n- ")
    assert abs(len(git_prompt) - len(pf_prompt)) < 250
    for text in (git_prompt, pf_prompt):
        assert "[INTEGRATION]" not in text
        assert "board post" not in text
        assert "remaining turns" not in text.lower()


def test_wp2_inject_recovery_snapshot_messages_structure_symmetry_and_zero_tail() -> None:
    task_prompt = "# Task: demo\n\nImplement the exact feature and run tests.\n"
    summary_text = f"{_COMPACTION_SUMMARY_HEADER}\n\n{_five_section_summary()}"
    raw_tail = [
        {"role": "assistant", "content": "working", "tool_calls": [_make_tool_call("c1", "bash", {"command": "ls"})]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"exit_code":0,"output":"app.txt"}'},
    ]
    rebuilt_with_tail = [
        {"role": "system", "content": "old sys"},
        {"role": "user", "content": f"{ORIGINAL_TASK_HEADER}\n\n{task_prompt}\n\n{summary_text}\n\n{_WORKSPACE_SNAPSHOT_HEADER}\nold"},
        *raw_tail,
    ]
    rebuilt_zero_tail = rebuilt_with_tail[:2]

    pf_msgs = inject_recovery_snapshot_messages(
        rebuilt_zero_tail,
        summary_text=summary_text,
        workspace_snapshot="[Arm: pf]\n\n### pf status\nsession: prefix_s1",
        system_prompt=build_post_fork_system_prompt(Arm.PF),
        task_prompt=task_prompt,
    )
    git_msgs = inject_recovery_snapshot_messages(
        rebuilt_zero_tail,
        summary_text=summary_text,
        workspace_snapshot="[Arm: git]\n\n### git status -s\n M app.txt",
        system_prompt=build_post_fork_system_prompt(Arm.GIT),
        task_prompt=task_prompt,
    )

    # Zero raw tail when compact_tail_tokens == 0.
    assert len(pf_msgs) == 2
    assert len(git_msgs) == 2

    pf_user = pf_msgs[1]["content"]
    git_user = git_msgs[1]["content"]
    # Exact 4-block ordering!
    i_cont = pf_user.index(FORK_CONTINUATION_HEADER)
    i_orig = pf_user.index(ORIGINAL_TASK_HEADER)
    i_sum = pf_user.index(_COMPACTION_SUMMARY_HEADER)
    i_snap = pf_user.index(_WORKSPACE_SNAPSHOT_HEADER)
    assert i_cont < i_orig < i_sum < i_snap
    assert build_fork_continuation_handoff() in pf_user
    assert task_prompt.strip() in pf_user
    # No doubled headers!
    assert pf_user.count(FORK_CONTINUATION_HEADER) == 1
    assert pf_user.count(ORIGINAL_TASK_HEADER) == 1
    assert pf_user.count(_COMPACTION_SUMMARY_HEADER) == 1
    assert pf_user.count(_WORKSPACE_SNAPSHOT_HEADER) == 1

    # Byte-for-byte identical across Git & PF before `[Host Objective Workspace Snapshot]`!
    pf_pre, _, pf_snap = pf_user.partition(_WORKSPACE_SNAPSHOT_HEADER)
    git_pre, _, git_snap = git_user.partition(_WORKSPACE_SNAPSHOT_HEADER)
    assert pf_pre == git_pre
    assert "[Arm: pf]" in pf_snap
    assert "[Arm: git]" in git_snap

    # With raw tail preserved verbatim.
    with_tail_msgs = inject_recovery_snapshot_messages(
        rebuilt_with_tail,
        summary_text=summary_text,
        workspace_snapshot="[Arm: git]\n\n### git status -s\n M app.txt",
        system_prompt=build_post_fork_system_prompt(Arm.GIT),
        task_prompt=task_prompt,
    )
    assert len(with_tail_msgs) == 4
    assert with_tail_msgs[2:] == raw_tail

    # Backward-compatible default `task_prompt=None` omits `[Original Task Requirements]`.
    legacy_msgs = inject_recovery_snapshot_messages(
        rebuilt_zero_tail,
        summary_text=summary_text,
        workspace_snapshot="[Arm: git]\n\n### git status -s\n(clean)",
    )
    assert FORK_CONTINUATION_HEADER in legacy_msgs[1]["content"]
    assert ORIGINAL_TASK_HEADER not in legacy_msgs[1]["content"]
    assert _COMPACTION_SUMMARY_HEADER in legacy_msgs[1]["content"]
    assert _WORKSPACE_SNAPSHOT_HEADER in legacy_msgs[1]["content"]


def test_wp2_pinned_task_survives_repeated_tier2_compactions_in_prefix_and_fork_arms(tmp_path: Path) -> None:
    src_dir = tmp_path / "seed"
    src_dir.mkdir()
    (src_dir / "app.txt").write_text("v0\n", encoding="utf-8")

    task_prompt = "UNIQUE_ANCHOR_SPEC_42: Update app.txt cleanly and create done.txt."
    ckpt_dir = tmp_path / "ckpt"
    provider = _make_provider(threshold=250, tail=0)

    prefix_reqs: list[list[dict[str, Any]]] = []
    prefix_turn = 0

    def prefix_transport(_prov: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal prefix_turn
        parsed = json.loads(body)
        observed["http_status"] = 200
        observed["done"] = True
        if "当前目标与进展" in parsed["messages"][0]["content"]:
            observed["finish"] = "stop"
            observed["usage"] = {"prompt_tokens": 120, "completion_tokens": 60}
            return {"role": "assistant", "content": _five_section_summary(f"prefix compaction after turn {prefix_turn}")}

        prefix_reqs.append(parsed["messages"])
        prefix_turn += 1
        observed["finish"] = "tool_calls"
        # High prompt_tokens triggers Tier-2 compaction inside silent prefix!
        observed["usage"] = {"prompt_tokens": 600, "completion_tokens": 30}
        return {
            "role": "assistant",
            "content": f"prefix turn {prefix_turn}",
            "tool_calls": [
                _make_tool_call(
                    f"p{prefix_turn}",
                    "write_file",
                    {"path": "app.txt", "content": f"v{prefix_turn}\n"},
                )
            ],
        }

    prefix_res = run_silent_prefix(
        source_dir=src_dir,
        checkpoint_dir=ckpt_dir,
        provider=provider,
        task=task_prompt,
        fork_at_turns=4,
        compact_threshold_tokens=250,
        compact_tail_tokens=0,
        transport=prefix_transport,
        wait=lambda _s: None,
    )
    assert prefix_res.manifest.task_prompt == task_prompt
    assert prefix_res.manifest.completed_before_fork is False
    assert prefix_res.manifest.stop_reason == "fork_checkpoint"
    assert prefix_res.prefix_state["compaction_tier2_count"] >= 1
    # Every silent-prefix turn after compaction kept the pinned task anchor!
    for req_msgs in prefix_reqs[1:]:
        joined = "\n".join(str(m.get("content") or "") for m in req_msgs)
        assert "UNIQUE_ANCHOR_SPEC_42" in joined

    summary_json = json.loads((ckpt_dir / FORK_SUMMARY_FILENAME).read_text(encoding="utf-8"))
    assert summary_json["kept_tail_messages"] == 0
    assert len(summary_json["rebuilt_messages"]) == 2

    # Now run BOTH PF and Git arms with repeated post-fork Tier-2 compactions!
    def _run_arm_compaction_check(arm: Arm) -> str:
        arm_reqs: list[list[dict[str, Any]]] = []
        arm_compactions = 0
        arm_turn = 0

        def arm_transport(
            _prov: Provider,
            _sid: str,
            body: str,
            observed: dict[str, Any],
        ) -> dict[str, Any]:
            nonlocal arm_compactions, arm_turn
            parsed = json.loads(body)
            observed["http_status"] = 200
            observed["done"] = True
            if "当前目标与进展" in parsed["messages"][0]["content"]:
                arm_compactions += 1
                observed["finish"] = "stop"
                observed["usage"] = {"prompt_tokens": 150, "completion_tokens": 60}
                return {"role": "assistant", "content": _five_section_summary(f"{arm} t2 #{arm_compactions}")}

            arm_reqs.append(parsed["messages"])
            arm_turn += 1
            if arm_turn <= 4:
                observed["finish"] = "tool_calls"
                observed["usage"] = {"prompt_tokens": 700, "completion_tokens": 30}
                return {
                    "role": "assistant",
                    "content": f"{arm} work {arm_turn}",
                    "tool_calls": [
                        _make_tool_call(
                            f"{arm}_{arm_turn}",
                            "write_file",
                            {"path": f"step_{arm_turn}.txt", "content": f"done {arm_turn}\n"},
                        )
                    ],
                }
            observed["finish"] = "stop"
            observed["usage"] = {"prompt_tokens": 200, "completion_tokens": 20}
            return {"role": "assistant", "content": "DONE"}

        res = run_fork_arm(
            ckpt_dir,
            arm=arm,
            run_dir=tmp_path / f"run-{arm}",
            provider=provider,
            compact_threshold_tokens=250,
            compact_tail_tokens=0,
            transport=arm_transport,
            wait=lambda _s: None,
            use_docker=False,
        )
        assert res.run_state.status == RunStatus.COMPLETED
        assert len(res.initial_messages) == 2
        assert arm_compactions >= 2, f"Expected >=2 post-fork Tier-2 compactions on {arm}, got {arm_compactions}"
        # Original task anchor survived ALL repeated Tier-2 compactions without duplication!
        for req_msgs in arm_reqs:
            user_blobs = [str(m.get("content") or "") for m in req_msgs if m.get("role") == "user"]
            full_user = "\n".join(user_blobs)
            assert full_user.count("UNIQUE_ANCHOR_SPEC_42") == 1
            assert full_user.count(ORIGINAL_TASK_HEADER) == 1
        return arm_reqs[0][1]["content"]

    arm_first_msgs: dict[Arm, str] = {
        Arm.PF: _run_arm_compaction_check(Arm.PF),
        Arm.GIT: _run_arm_compaction_check(Arm.GIT),
    }

    # Byte-for-byte identical post-fork handoff before `[Host Objective Workspace Snapshot]`!
    pf_pre, _, _ = arm_first_msgs[Arm.PF].partition(_WORKSPACE_SNAPSHOT_HEADER)
    git_pre, _, _ = arm_first_msgs[Arm.GIT].partition(_WORKSPACE_SNAPSHOT_HEADER)
    assert pf_pre == git_pre
    assert FORK_CONTINUATION_HEADER in pf_pre
    assert ORIGINAL_TASK_HEADER in pf_pre
    assert _COMPACTION_SUMMARY_HEADER in pf_pre
    assert _list_fuse_mounts_under(tmp_path) == []


def test_wp2_silent_prefix_harbor_spec_builds_single_agent_task_prompt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src_dir = tmp_path / "seed"
    src_dir.mkdir()
    (src_dir / "main.py").write_text("print('hi')\n", encoding="utf-8")

    fake_task_dir = tmp_path / "tasks" / "demo-harbor"
    fake_task_dir.mkdir(parents=True)

    @dataclass
    class _FakeArtifact:
        source: str

    fake_spec = SimpleNamespace(
        slug="demo-harbor",
        workdir="/app",
        instruction_text="Build the widget and pass all unit tests.",
        artifacts=(_FakeArtifact(source="/app/out.json"),),
        task_dir=fake_task_dir,
    )
    expected_prompt = build_single_agent_task_prompt(fake_spec)

    class _FakeAdapter:
        docker_bin = "docker"

        def load_task(self, _path: Path) -> Any:
            return fake_spec

        def ensure_agent_image(self, _spec: Any, *, rebuild: bool = False) -> str | None:
            return None

        def inspect_agent_runtime(self, _img: Any, *, workdir: str) -> Any:
            return SimpleNamespace(uid=os.getuid(), gid=os.getgid())

        def prepare_anti_cheat_mounts(self, _rt: Any) -> tuple[MountSpec, ...]:
            return ()

    def _fake_write_policy(path: Path, **_kw: Any) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
        return path

    monkeypatch.setattr(fp_mod, "resolve_task_dir", lambda _t, tasks_root=None: fake_task_dir)
    monkeypatch.setattr(fp_mod, "write_effective_policy", _fake_write_policy)

    seen_prompts: list[str] = []

    def _tr(_p: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        parsed = json.loads(body)
        observed["http_status"] = 200
        observed["done"] = True
        if "当前目标与进展" in parsed["messages"][0]["content"]:
            observed["finish"] = "stop"
            observed["usage"] = {"prompt_tokens": 100, "completion_tokens": 50}
            return {"role": "assistant", "content": _five_section_summary()}
        seen_prompts.append(parsed["messages"][1]["content"])
        observed["finish"] = "tool_calls"
        observed["usage"] = {"prompt_tokens": 150, "completion_tokens": 20}
        return {
            "role": "assistant",
            "content": "step 1",
            "tool_calls": [_make_tool_call("h1", "read_file", {"path": "main.py"})],
        }

    res = run_silent_prefix(
        source_dir=src_dir,
        task_dir=fake_task_dir,
        adapter=_FakeAdapter(),  # type: ignore[arg-type]
        checkpoint_dir=tmp_path / "ckpt",
        provider=_make_provider(),
        fork_at_turns=1,
        transport=_tr,
        wait=lambda _s: None,
    )
    assert res.manifest.task_prompt == expected_prompt
    assert seen_prompts == [expected_prompt]
    assert "## Expected Deliverables" in expected_prompt
    assert "/app/out.json" in expected_prompt
    assert _list_fuse_mounts_under(tmp_path) == []


# ---------------------------------------------------------------------------
# WP-3 & WP-4: Container `at_base_runner`, passthrough mounts, --skip-prefix, chown
# ---------------------------------------------------------------------------


def _build_seed_checkpoint_with_node_modules(tmp_path: Path) -> tuple[Path, Path]:
    """Create a real silent-prefix checkpoint containing `node_modules/` and `dist/` in seed_scratch."""
    src_dir = tmp_path / "seed_nm"
    (src_dir / "node_modules" / "pkg").mkdir(parents=True)
    (src_dir / "dist").mkdir(parents=True)
    (src_dir / "app.js").write_text("console.log('v1');\n", encoding="utf-8")
    (src_dir / "node_modules" / "pkg" / "index.js").write_text("module.exports = 1;\n", encoding="utf-8")
    (src_dir / "dist" / "out.js").write_text("out();\n", encoding="utf-8")

    ckpt_dir = tmp_path / "ckpt_nm"

    def _tr(_p: Provider, _s: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        parsed = json.loads(body)
        observed["http_status"] = 200
        observed["done"] = True
        if "当前目标与进展" in parsed["messages"][0]["content"]:
            observed["finish"] = "stop"
            observed["usage"] = {"prompt_tokens": 100, "completion_tokens": 40}
            return {"role": "assistant", "content": _five_section_summary()}
        observed["finish"] = "tool_calls"
        observed["usage"] = {"prompt_tokens": 120, "completion_tokens": 25}
        return {
            "role": "assistant",
            "content": "edit app.js",
            "tool_calls": [_make_tool_call("nm1", "edit_file", {"path": "app.js", "old": "v1", "new": "v2"})],
        }

    run_silent_prefix(
        source_dir=src_dir,
        checkpoint_dir=ckpt_dir,
        provider=_make_provider(),
        task="Edit app.js with node_modules present.",
        fork_at_turns=1,
        transport=_tr,
        wait=lambda _s: None,
    )
    assert (ckpt_dir / SEED_SCRATCH_DIRNAME / "node_modules" / "pkg" / "index.js").is_file()
    assert (ckpt_dir / SEED_SCRATCH_MANIFEST_FILENAME).is_file()
    return src_dir, ckpt_dir


@pytest.mark.parametrize("with_harbor_spec", [True, False])
def test_wp3_and_wp4_run_fork_arm_docker_pf_wires_at_base_passthrough_and_skip_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    with_harbor_spec: bool,
) -> None:
    _src_dir, ckpt_dir = _build_seed_checkpoint_with_node_modules(tmp_path)

    captured: dict[str, Any] = {
        "at_base_kwargs": [],
        "validation_runners": [],
        "container_ws_kwargs": [],
        "container_extra_mounts": [],
        "chown_calls": [],
        "ab_removed": [],
    }

    fake_at_base_fn = object()

    class _FakeEphemeralAtBaseContainer:
        def remove(self, force: bool = True) -> None:
            captured["ab_removed"].append(force)

    stale_ephemeral = _FakeEphemeralAtBaseContainer()

    def _fake_make_at_base(**kwargs: Any) -> Any:
        captured["at_base_kwargs"].append(kwargs)
        # Simulate an ephemeral container still registered at teardown time to verify cleanup!
        on_created = kwargs.get("on_container_created")
        if callable(on_created):
            on_created(stale_ephemeral, True, ("/app/node_modules",))
        return fake_at_base_fn

    class _FakeValidationRunner:
        def __init__(self, store: Any, session_id: str, workdir: Any, **kwargs: Any) -> None:
            self.store = store
            self.session_id = session_id
            self.workdir = workdir
            self.kwargs = kwargs
            self.recorder = SimpleNamespace()
            captured["validation_runners"].append(kwargs)

        def status(self) -> Any:
            return SimpleNamespace()

    class _FakeMountedSession:
        def __init__(self, _db: Any, _sid: str, mountpoint: Path, **_kw: Any) -> None:
            self.mountpoint = Path(mountpoint)
            self.control_sock = None

        def start(self) -> None:
            fp_mod.copy_workspace_tree(ckpt_dir / FORK_WORKSPACE_DIRNAME, self.mountpoint)

        def freeze(self) -> None:
            return None

        def stop(self) -> None:
            return None

    class _FakeRpcServer:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def start(self) -> _FakeRpcServer:
            return self

        def register_session(self, _sid: str, _disp: Any) -> None:
            pass

        def stop(self) -> None:
            pass

    class _FakeContainerWs:
        def __init__(self, cid: str, **kwargs: Any) -> None:
            self.cid = cid
            self.identity = {"kind": "container", "container_id": cid, "workdir": kwargs.get("workdir")}
            captured["container_ws_kwargs"].append(kwargs)

    class _FakeHarborContainer:
        def __init__(self) -> None:
            self.container_id = "fake-harbor-cid"
            self.removed = False

        def remove(self, force: bool = True) -> None:
            self.removed = True

    fake_harbor_ctr = _FakeHarborContainer()
    fake_task_dir = tmp_path / "tasks" / "demo-nm"
    fake_task_dir.mkdir(parents=True)
    fake_spec = SimpleNamespace(
        slug="demo-nm",
        workdir="/app",
        instruction_text="demo",
        artifacts=(),
        verifier_dockerfile=None,
    )

    class _FakeAdapter:
        docker_bin = "docker"

        def load_task(self, _p: Path) -> Any:
            return fake_spec

        def ensure_agent_image(self, _s: Any, *, rebuild: bool = False) -> str:
            return "fake-harbor-img:latest"

        def inspect_agent_runtime(self, _img: str, *, workdir: str) -> Any:
            return SimpleNamespace(uid=0, gid=0)

        def prepare_anti_cheat_mounts(self, _rt: Any) -> tuple[MountSpec, ...]:
            return ()

        def start_agent_container(self, _spec: Any, _mp: Path, **kwargs: Any) -> Any:
            captured["container_extra_mounts"].extend(kwargs.get("extra_mounts") or ())
            return fake_harbor_ctr

    def _fake_start_plain(**kwargs: Any) -> str:
        captured["container_extra_mounts"].extend(kwargs.get("extra_mounts") or ())
        return "fake-plain-cid"

    def _fake_chown(ctr: Any, targets: Any, **kwargs: Any) -> bool:
        captured["chown_calls"].append((ctr, tuple(targets), kwargs.get("runs_as_root")))
        return True

    def _fake_chown_cid(cid: str, targets: Any, **kwargs: Any) -> bool:
        captured["chown_calls"].append((cid, tuple(targets), kwargs.get("runs_as_root")))
        return True

    monkeypatch.setattr(fp_mod, "is_user_allow_other_enabled", lambda: True)
    monkeypatch.setattr(fp_mod, "inspect_image_default_path", lambda _img, docker_bin="docker": "/usr/bin:/bin")
    monkeypatch.setattr(fp_mod, "make_container_at_base_runner", _fake_make_at_base)
    monkeypatch.setattr(fp_mod, "ValidationRunner", _FakeValidationRunner)
    monkeypatch.setattr(fp_mod, "format_status_text", lambda _st: "session: prefix_s1")
    monkeypatch.setattr(fp_mod, "MountedSession", _FakeMountedSession)
    monkeypatch.setattr(fp_mod, "PFRpcServer", _FakeRpcServer)
    monkeypatch.setattr(fp_mod, "ContainerToolWorkspace", _FakeContainerWs)
    monkeypatch.setattr(fp_mod, "PFAnnotatedToolWorkspace", lambda ws, *_a: ws)
    monkeypatch.setattr(fp_mod, "_start_plain_fork_container", _fake_start_plain)
    monkeypatch.setattr(fp_mod, "_remove_container", lambda _cid: None)
    monkeypatch.setattr(fp_mod, "_chown_container_paths_best_effort", lambda *_a, **_kw: True)
    monkeypatch.setattr(fp_mod, "_chmod_shared_dir_best_effort", lambda *_a, **_kw: True)
    monkeypatch.setattr(fp_mod, "_chown_root_owned_best_effort", _fake_chown)
    monkeypatch.setattr(fp_mod, "_chown_root_owned_by_cid_best_effort", _fake_chown_cid)
    monkeypatch.setattr(fp_mod, "resolve_task_dir", lambda _t, tasks_root=None: fake_task_dir)

    def _fake_run_session(_sdir: Any, _prov: Any, _ws: Any, **_kw: Any) -> dict[str, Any]:
        return {"id": "s1", "phase": "complete", "pause": None, "turns": 1, "total_tokens": 100}

    monkeypatch.setattr(fp_mod, "run_session", _fake_run_session)

    run_dir = tmp_path / f"fork-pf-{with_harbor_spec}"
    res = run_fork_arm(
        ckpt_dir,
        arm=Arm.PF,
        run_dir=run_dir,
        provider=_make_provider(),
        task_dir=(fake_task_dir if with_harbor_spec else None),
        adapter=(_FakeAdapter() if with_harbor_spec else None),  # type: ignore[arg-type]
        docker_image=(None if with_harbor_spec else "plain-img:latest"),
        use_docker=True,
        host_user_fallback=False,
        skip_verifier=True,
    )

    expected_workdir = "/app" if with_harbor_spec else "/workspace"
    expected_nm_target = f"{expected_workdir}/node_modules"

    # WP-3 assertions: make_container_at_base_runner called & wired into BOTH ValidationRunners!
    assert len(captured["at_base_kwargs"]) == 1
    ab_kw = captured["at_base_kwargs"][0]
    if with_harbor_spec:
        assert ab_kw["spec"] is fake_spec
        assert ab_kw["agent_image"] == "fake-harbor-img:latest"
    else:
        assert ab_kw["spec"] is None
        assert ab_kw["docker_image"] == "plain-img:latest"
        assert ab_kw["workdir"] == "/workspace"

    assert len(captured["validation_runners"]) == 2
    for vr_kw in captured["validation_runners"]:
        assert vr_kw["at_base_runner"] is fake_at_base_fn
        assert expected_nm_target in vr_kw["trace_skip_prefixes"]

    # Ephemeral at-base container cleaned up on teardown!
    assert captured["ab_removed"] == [True]

    # WP-4 assertions: passthrough bind mount for `node_modules` (NOT `dist/`), skip prefixes, chown!
    targets = [m.target for m in captured["container_extra_mounts"]]
    assert expected_nm_target in targets
    assert f"{expected_workdir}/dist" not in targets
    assert len(captured["container_ws_kwargs"]) == 1
    assert expected_nm_target in captured["container_ws_kwargs"][0]["trace_skip_prefixes"]
    assert any(expected_nm_target in call[1] for call in captured["chown_calls"])

    # Starting workspace SHA-256 and final-workspace/ match checkpoint cleanly!
    assert res.starting_workspace_sha256 == res.fork_checkpoint_sha256
    assert (run_dir / "final-workspace" / "node_modules" / "pkg" / "index.js").is_file()


def test_wp4_and_wp5_silent_prefix_docker_passthrough_skip_prefixes_and_zero_pf_shared_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src_dir = tmp_path / "seed_sp"
    (src_dir / "node_modules" / "dep").mkdir(parents=True)
    (src_dir / "dist").mkdir(parents=True)
    (src_dir / "index.js").write_text("console.log(1);\n", encoding="utf-8")
    (src_dir / "node_modules" / "dep" / "a.js").write_text("1\n", encoding="utf-8")
    (src_dir / "dist" / "b.js").write_text("2\n", encoding="utf-8")

    fake_task_dir = tmp_path / "tasks" / "demo-sp"
    fake_task_dir.mkdir(parents=True)
    fake_spec = SimpleNamespace(
        slug="demo-sp",
        workdir="/app",
        instruction_text="do work",
        artifacts=(),
    )

    captured: dict[str, Any] = {
        "extra_mounts": [],
        "extra_env": {},
        "ws_kwargs": [],
        "chown_calls": [],
    }

    class _FakeCtr:
        container_id = "fake-sp-cid"

        def remove(self, force: bool = True) -> None:
            pass

    class _FakeAdapter:
        docker_bin = "docker"

        def load_task(self, _p: Path) -> Any:
            return fake_spec

        def ensure_agent_image(self, _s: Any, *, rebuild: bool = False) -> str:
            return "fake-sp-img:latest"

        def inspect_agent_runtime(self, _img: str, *, workdir: str) -> Any:
            return SimpleNamespace(uid=0, gid=0)

        def prepare_anti_cheat_mounts(self, _rt: Any) -> tuple[MountSpec, ...]:
            return ()

        def start_agent_container(self, _spec: Any, _mp: Path, **kwargs: Any) -> Any:
            captured["extra_mounts"] = list(kwargs.get("extra_mounts") or ())
            captured["extra_env"] = dict(kwargs.get("extra_env") or {})
            return _FakeCtr()

    class _FakeMountedSession:
        def __init__(self, _db: Any, _sid: str, mountpoint: Path, **kwargs: Any) -> None:
            self.mountpoint = Path(mountpoint)
            self.shared_target_prefix = kwargs.get("shared_target_prefix")

        def start(self) -> None:
            fp_mod.copy_workspace_tree(src_dir, self.mountpoint)

        def freeze(self) -> None:
            return None

        def stop(self) -> None:
            return None

    class _FakeContainerWs:
        def __init__(self, cid: str, **kwargs: Any) -> None:
            self.identity = {"kind": "container", "container_id": cid}
            captured["ws_kwargs"].append(kwargs)

    monkeypatch.setattr(fp_mod, "is_user_allow_other_enabled", lambda: True)
    monkeypatch.setattr(fp_mod, "inspect_image_default_path", lambda _img, docker_bin="docker": "/usr/bin:/bin")
    monkeypatch.setattr(fp_mod, "MountedSession", _FakeMountedSession)
    monkeypatch.setattr(fp_mod, "ActivityRecorder", lambda *_a, **_kw: SimpleNamespace())
    monkeypatch.setattr(fp_mod, "ContainerToolWorkspace", _FakeContainerWs)
    def _fake_write_policy(path: Path, **_kw: Any) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
        return path

    monkeypatch.setattr(fp_mod, "resolve_task_dir", lambda _t, tasks_root=None: fake_task_dir)
    monkeypatch.setattr(fp_mod, "write_effective_policy", _fake_write_policy)
    monkeypatch.setattr(fp_mod, "_chown_container_paths_best_effort", lambda *_a, **_kw: True)
    monkeypatch.setattr(
        fp_mod,
        "_chown_root_owned_best_effort",
        lambda _ctr, targets, **kw: captured["chown_calls"].append((tuple(targets), kw.get("runs_as_root"))) or True,
    )
    monkeypatch.setattr(
        fp_mod,
        "_audit_zero_pf_leakage",
        lambda **_kw: {
            "zero_pf_leakage_verified": True,
            "mounted_binaries": ["pf-fsop", "pf-trace"],
            "pf_cli_in_bin": False,
            "pf_cli_in_container": False,
            "pf_env_in_container": [],
            "pf_context_references": 0,
        },
    )

    def _tr(_p: Provider, _s: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        parsed = json.loads(body)
        observed["http_status"] = 200
        observed["done"] = True
        if "当前目标与进展" in parsed["messages"][0]["content"]:
            observed["finish"] = "stop"
            observed["usage"] = {"prompt_tokens": 90, "completion_tokens": 30}
            return {"role": "assistant", "content": _five_section_summary()}
        observed["finish"] = "tool_calls"
        observed["usage"] = {"prompt_tokens": 110, "completion_tokens": 20}
        return {"role": "assistant", "content": "noop"}

    def _fake_run_session(sdir: Path, _p: Any, _ws: Any, **_kw: Any) -> dict[str, Any]:
        with fp_mod.archive(sdir):
            pass
        return {
            "id": "sp1",
            "phase": "model",
            "pause": "fork_checkpoint",
            "turns": 1,
            "total_tokens": 130,
            "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}],
        }

    monkeypatch.setattr(fp_mod, "run_session", _fake_run_session)

    run_silent_prefix(
        source_dir=src_dir,
        task_dir=fake_task_dir,
        adapter=_FakeAdapter(),  # type: ignore[arg-type]
        checkpoint_dir=tmp_path / "ckpt_sp",
        provider=_make_provider(),
        fork_at_turns=1,
        transport=_tr,
        wait=lambda _s: None,
        allow_other=True,
    )

    mount_targets = [m.target for m in captured["extra_mounts"]]
    # WP-4: node_modules passthrough mounted, dist NOT passthrough mounted, trace_skip_prefixes & chown wired.
    assert "/app/node_modules" in mount_targets
    assert "/app/dist" not in mount_targets
    assert "/app/node_modules" in captured["ws_kwargs"][0]["trace_skip_prefixes"]
    assert any("/app/node_modules" in targets for targets, _root in captured["chown_calls"])

    # WP-5: ZERO PF_SHARED_DIR mount and ZERO PF_* env vars in silent-prefix container!
    assert PF_SHARED_DIR not in mount_targets
    assert not any(k.startswith("PF_") for k in captured["extra_env"])


# ---------------------------------------------------------------------------
# WP-5: Early completion guardrail & zero `PF_*` leakage
# ---------------------------------------------------------------------------


def test_wp5_early_completion_guardrail_manifest_and_verify_warnings(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    src_dir = tmp_path / "seed"
    src_dir.mkdir()
    (src_dir / "a.txt").write_text("hello\n", encoding="utf-8")
    ckpt_dir = tmp_path / "ckpt_early"

    def _early_complete_transport(_p: Provider, _s: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        parsed = json.loads(body)
        observed["http_status"] = 200
        observed["done"] = True
        observed["finish"] = "stop"
        if "当前目标与进展" in parsed["messages"][0]["content"]:
            observed["usage"] = {"prompt_tokens": 80, "completion_tokens": 40}
            return {"role": "assistant", "content": _five_section_summary()}
        observed["usage"] = {"prompt_tokens": 100, "completion_tokens": 20}
        return {"role": "assistant", "content": "Already finished on turn 1!"}

    with caplog.at_level("WARNING"):
        res = run_silent_prefix(
            source_dir=src_dir,
            checkpoint_dir=ckpt_dir,
            provider=_make_provider(),
            task="Short task",
            fork_at_turns=5,
            transport=_early_complete_transport,
            wait=lambda _s: None,
        )

    assert res.manifest.completed_before_fork is True
    assert res.manifest.stop_reason == "completed_before_fork"
    assert res.manifest.actual_turns == 1
    assert any("--fork-at-turns" in rec.message for rec in caplog.records)

    # Round-trip manifest JSON preserves new fields.
    raw = json.loads((ckpt_dir / FORK_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert raw["completed_before_fork"] is True
    assert raw["stop_reason"] == "completed_before_fork"
    assert ForkManifest.from_dict(raw).completed_before_fork is True

    # Legacy manifest dict without the two new fields defaults cleanly.
    legacy_raw = dict(raw)
    legacy_raw.pop("completed_before_fork")
    legacy_raw.pop("stop_reason")
    legacy_manifest = ForkManifest.from_dict(legacy_raw)
    assert legacy_manifest.completed_before_fork is False
    assert legacy_manifest.stop_reason == "fork_checkpoint"

    # `_verify_checkpoint_integrity` warns without blocking!
    warnings = _verify_checkpoint_integrity(ckpt_dir, res.manifest, arm=Arm.GIT)
    assert any(w.code == "checkpoint_completed_before_fork" for w in warnings)
    with resume_fork(ckpt_dir, arm=Arm.GIT, output_dir=tmp_path / "resumed_git") as ctx:
        assert any(w.code == "checkpoint_completed_before_fork" for w in ctx.warnings)

    # Unverified zero_pf_leakage also emits warn-only warning without blocking!
    bad_leak_raw = dict(raw)
    bad_leak_raw["zero_pf_leakage"] = {"zero_pf_leakage_verified": False, "pf_env_in_container": ["PF_FOO"]}
    bad_manifest = ForkManifest.from_dict(bad_leak_raw)
    assert bad_manifest.zero_pf_leakage_verified is False
    bad_warnings = _verify_checkpoint_integrity(ckpt_dir, bad_manifest, arm=Arm.GIT)
    assert any(w.code == "checkpoint_pf_leakage_unverified" for w in bad_warnings)


def test_wp5_audit_zero_pf_leakage_rejects_any_pf_env_var(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "pf-fsop").write_text("", encoding="utf-8")
    (bin_dir / "pf-trace").write_text("", encoding="utf-8")

    def _run_audit_with_env(env_list: list[str]) -> dict[str, Any]:
        def _fake_subproc(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
            if cmd[:2] == ["docker", "exec"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="ABSENT\n", stderr="")
            if cmd[:2] == ["docker", "inspect"]:
                payload = [{"Config": {"Env": env_list}}]
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        monkeypatch.setattr(subprocess, "run", _fake_subproc)
        return _audit_zero_pf_leakage(bin_dir=bin_dir, messages=[], container_id="cid-123")

    res_shared = _run_audit_with_env(["PATH=/usr/bin", f"{PF_SHARED_DIR_ENV}={PF_SHARED_DIR}"])
    assert res_shared["zero_pf_leakage_verified"] is False
    assert res_shared["pf_env_in_container"] == [PF_SHARED_DIR_ENV]

    res_arbitrary = _run_audit_with_env(["HOME=/root", "PF_CUSTOM_FOO=bar", "PF_BAR=baz"])
    assert res_arbitrary["zero_pf_leakage_verified"] is False
    assert res_arbitrary["pf_env_in_container"] == ["PF_BAR", "PF_CUSTOM_FOO"]

    res_clean = _run_audit_with_env(["PATH=/usr/bin", "HOME=/root", "NODE_ENV=test"])
    assert res_clean["zero_pf_leakage_verified"] is True
    assert res_clean["pf_env_in_container"] == []
    assert res_clean["status"] == "passed" and res_clean["passed"] is True
    assert res_shared["status"] == "leaked" and res_shared["passed"] is False


@pytest.mark.parametrize(
    ("action", "response"),
    [
        ("exec", "exit"),
        ("inspect", "exit"),
        ("exec", "timeout"),
        ("inspect", "missing"),
        ("exec", ""),
        ("exec", "unexpected"),
        ("inspect", "invalid json"),
        ("inspect", "[]"),
        ("inspect", '[{"Config": {}}]'),
        ("inspect", '[{"Config": {"Env": "unexpected"}}]'),
    ],
)
def test_prefix_probe_failure_never_certifies_absence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str, response: str
) -> None:
    def probe(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[1] != action:
            stdout = "ABSENT" if cmd[1] == "exec" else '[{"Config":{"Env":["HOME=/root"]}}]'
            return subprocess.CompletedProcess(cmd, 0, stdout=stdout)
        if response == "timeout":
            raise subprocess.TimeoutExpired(cmd, 10)
        if response == "missing":
            raise FileNotFoundError
        if response == "exit":
            return subprocess.CompletedProcess(cmd, 1, stdout="ABSENT", stderr="sensitive error details")
        return subprocess.CompletedProcess(cmd, 0, stdout=response)

    monkeypatch.setattr(subprocess, "run", probe)
    result = _audit_zero_pf_leakage(bin_dir=tmp_path, messages=[], container_id="cid")
    assert result["status"] == "unverified"
    assert result["zero_pf_leakage_verified"] is result["passed"] is False
    assert result["probe_errors"][0].startswith(action + ":")
    assert "sensitive" not in json.dumps(result)
    assert result["pf_cli_in_container" if action == "exec" else "pf_env_in_container"] is None


def test_prefix_audit_preserves_failed_segment_across_container_replacement(tmp_path: Path) -> None:
    clean = _audit_zero_pf_leakage(bin_dir=tmp_path, messages=[])
    unknown = _audit_zero_pf_leakage(bin_dir=tmp_path / "missing", messages=[])
    leaked = _audit_zero_pf_leakage(bin_dir=tmp_path, messages=[{"content": "pf_context"}])
    assert fp_mod._record_prefix_audit(tmp_path, unknown)["status"] == "unverified"
    assert fp_mod._record_prefix_audit(tmp_path, clean)["status"] == "unverified"
    assert fp_mod._record_prefix_audit(tmp_path, leaked)["status"] == "leaked"
    assert fp_mod._record_prefix_audit(tmp_path, clean)["status"] == "leaked"


def test_wp5_silent_prefix_zero_pf_shared_dir_in_local_and_plain_container(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Plain Docker container helper must NOT mount PF_SHARED_DIR or inject any PF_* env var.
    docker_cmds: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        docker_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="cid-ok\n", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    cid = _start_silent_prefix_container(
        image="busybox:latest",
        mountpoint=tmp_path / "mp",
        bin_dir=tmp_path / "bin",
        trace_dir=tmp_path / "trace",
        workdir="/workspace",
        run_id="r1",
        session_id="s1",
        extra_mounts=(MountSpec(source=str(tmp_path / "nm"), target="/workspace/node_modules", read_only=False),),
    )
    assert cid == "cid-ok"
    cmd_str = " ".join(docker_cmds[0])
    assert PF_SHARED_DIR not in cmd_str
    assert PF_SHARED_DIR_ENV not in cmd_str
    assert "-e PF_" not in cmd_str
    assert "/workspace/node_modules:rw" in cmd_str
    assert f"{CONTAINER_BIN_DIR}:ro" in cmd_str
    assert f"{PF_TRACE_DIR}:rw" in cmd_str


def test_wp5_silent_prefix_local_bash_has_zero_pf_shared_dir_env(tmp_path: Path) -> None:
    src_dir = tmp_path / "seed"
    src_dir.mkdir()
    (src_dir / "x.txt").write_text("1\n", encoding="utf-8")
    ckpt_dir = tmp_path / "ckpt_env"
    captured_tool_out: list[str] = []
    turn = 0

    def _tr(_p: Provider, _s: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal turn
        parsed = json.loads(body)
        observed["http_status"] = 200
        observed["done"] = True
        if "当前目标与进展" in parsed["messages"][0]["content"]:
            observed["finish"] = "stop"
            observed["usage"] = {"prompt_tokens": 80, "completion_tokens": 30}
            return {"role": "assistant", "content": _five_section_summary()}
        turn += 1
        for m in parsed["messages"]:
            if m.get("role") == "tool" and m.get("tool_call_id") == "env1":
                captured_tool_out.append(json.loads(m["content"])["output"])
        observed["finish"] = "tool_calls"
        observed["usage"] = {"prompt_tokens": 100, "completion_tokens": 20}
        if turn == 1:
            return {
                "role": "assistant",
                "content": "check env",
                "tool_calls": [_make_tool_call("env1", "bash", {"command": "env | grep '^PF_SHARED_DIR=' || echo CLEAN_NO_PF_SHARED"})],
            }
        return {
            "role": "assistant",
            "content": "touch file",
            "tool_calls": [_make_tool_call("env2", "write_file", {"path": "ok.txt", "content": "ok\n"})],
        }

    run_silent_prefix(
        source_dir=src_dir,
        checkpoint_dir=ckpt_dir,
        provider=_make_provider(),
        task="Verify no PF_SHARED_DIR in bash env.",
        fork_at_turns=2,
        transport=_tr,
        wait=lambda _s: None,
    )
    assert len(captured_tool_out) == 1
    assert "CLEAN_NO_PF_SHARED" in captured_tool_out[0]
    assert "PF_SHARED_DIR=" not in captured_tool_out[0]
    assert _list_fuse_mounts_under(tmp_path) == []


# ---------------------------------------------------------------------------
# WP-6: Observability (`run_config.json`, `run_state.json`, `_prefix_run/`) & `--resume`
# ---------------------------------------------------------------------------


def test_wp6_silent_prefix_observability_pause_and_resume(tmp_path: Path) -> None:
    src_dir = tmp_path / "seed"
    src_dir.mkdir()
    (src_dir / "base.txt").write_text("base\n", encoding="utf-8")
    ckpt_dir = tmp_path / "ckpt_wp6"
    provider = _make_provider()

    # Phase 1: Pause after turn 2 due to transient/usage_limit (simulate usage_limit on turn 3).
    p1_turns = 0
    observed_running_states: list[dict[str, Any]] = []

    def _phase1_transport(_p: Provider, _s: str, _body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal p1_turns
        rs_path = ckpt_dir / RUN_STATE_FILENAME
        if rs_path.is_file():
            observed_running_states.append(json.loads(rs_path.read_text(encoding="utf-8")))
        p1_turns += 1
        if p1_turns <= 2:
            observed["http_status"] = 200
            observed["done"] = True
            observed["finish"] = "tool_calls"
            observed["usage"] = {"prompt_tokens": 120, "completion_tokens": 30}
            return {
                "role": "assistant",
                "content": f"prefix p1 turn {p1_turns}",
                "tool_calls": [
                    _make_tool_call(
                        f"r1_{p1_turns}",
                        "write_file",
                        {"path": f"part{p1_turns}.txt", "content": f"p1_{p1_turns}\n"},
                    )
                ],
            }
        # Trigger clean usage_limit hold on turn 3 before reaching fork_at_turns=4!
        from pf_runner.host_provider import ProviderError

        raise ProviderError("usage_limit", "simulated quota limit", http_status=429)

    paused_res = run_silent_prefix(
        source_dir=src_dir,
        checkpoint_dir=ckpt_dir,
        provider=provider,
        task="Multi-turn silent prefix with pause and resume.",
        fork_at_turns=4,
        transport=_phase1_transport,
        wait=lambda _s: None,
        run_id="TB4-R2-WP6-PREFIX-001",
        git_commit_short="1111111",
    )

    # Verify `_prefix_run/` and `workers/w1/session.sqlite3` preserved on pause!
    assert (ckpt_dir / FORK_PREFIX_RUN_DIRNAME / "pf-state" / STORE_DB_FILENAME).is_file()
    assert (ckpt_dir / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME).is_file()
    assert not (ckpt_dir / FORK_MANIFEST_FILENAME).exists()
    assert paused_res.manifest.stop_reason == "usage_limit"
    assert paused_res.manifest.actual_turns == 2

    # Verify `run_config.json` contains ALL WP-6 fields!
    cfg = load_run_config(ckpt_dir)
    assert cfg is not None
    for field_name in RUN_CONFIG_WP6_FIELDS:
        assert field_name in cfg, f"Missing WP-6 field {field_name!r} in run_config.json"
    assert cfg["mode"] == str(RunMode.SILENT_PREFIX)
    assert cfg["run_id"] == "TB4-R2-WP6-PREFIX-001"
    assert cfg["workers_count"] == 1
    assert cfg["fork_at_turns"] == 4
    assert cfg["checkpoint_dir"] == str(ckpt_dir)

    # Verify `run_state.json` tracked real-time RUNNING progress and ended in HOLD!
    assert any(st["status"] == "running" and st["workers"][0]["turns"] >= 1 for st in observed_running_states)
    rs_paused = json.loads((ckpt_dir / RUN_STATE_FILENAME).read_text(encoding="utf-8"))
    assert rs_paused["mode"] == str(RunMode.SILENT_PREFIX)
    assert rs_paused["status"] == str(RunStatus.HOLD)
    assert rs_paused["pause_reason"] == "usage_limit"
    assert rs_paused["workers_count"] == 1
    assert rs_paused["workers"][0]["worker_id"] == "w1"
    assert rs_paused["workers"][0]["turns"] == 2
    assert _list_fuse_mounts_under(tmp_path) == []

    # Phase 2: Resume with `resume=True` (and deliberate git commit drift -> warn-only, never blocks!).
    p2_turns = 0

    def _phase2_transport(_p: Provider, _s: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal p2_turns
        parsed = json.loads(body)
        observed["http_status"] = 200
        observed["done"] = True
        if "当前目标与进展" in parsed["messages"][0]["content"]:
            observed["finish"] = "stop"
            observed["usage"] = {"prompt_tokens": 150, "completion_tokens": 50}
            return {"role": "assistant", "content": _five_section_summary("resumed to turn 4")}
        p2_turns += 1
        observed["finish"] = "tool_calls"
        observed["usage"] = {"prompt_tokens": 140, "completion_tokens": 25}
        return {
            "role": "assistant",
            "content": f"prefix p2 step {p2_turns}",
            "tool_calls": [
                _make_tool_call(
                    f"r2_{p2_turns}",
                    "write_file",
                    {"path": f"part{2 + p2_turns}.txt", "content": f"p2_{p2_turns}\n"},
                )
            ],
        }

    resumed_res = run_silent_prefix(
        checkpoint_dir=ckpt_dir,
        provider=provider,
        resume=True,
        transport=_phase2_transport,
        wait=lambda _s: None,
        git_commit_short="2222222",
    )
    assert p2_turns == 2
    assert resumed_res.manifest.actual_turns == 4
    assert resumed_res.manifest.stop_reason == "fork_checkpoint"
    assert resumed_res.manifest.completed_before_fork is False
    assert (ckpt_dir / FORK_MANIFEST_FILENAME).is_file()

    # Pure exported `<checkpoint_dir>/workspace/` contains ALL 4 files and ZERO runtime files!
    ckpt_ws = ckpt_dir / FORK_WORKSPACE_DIRNAME
    assert (ckpt_ws / "part1.txt").read_text(encoding="utf-8") == "p1_1\n"
    assert (ckpt_ws / "part2.txt").read_text(encoding="utf-8") == "p1_2\n"
    assert (ckpt_ws / "part3.txt").read_text(encoding="utf-8") == "p2_1\n"
    assert (ckpt_ws / "part4.txt").read_text(encoding="utf-8") == "p2_2\n"
    assert not (ckpt_ws / FORK_PREFIX_RUN_DIRNAME).exists()
    assert not (ckpt_ws / RUN_STATE_FILENAME).exists()
    assert not (ckpt_ws / RUN_CONFIG_FILENAME).exists()

    rs_done = json.loads((ckpt_dir / RUN_STATE_FILENAME).read_text(encoding="utf-8"))
    assert rs_done["status"] == str(RunStatus.COMPLETED)
    assert rs_done["workers"][0]["turns"] == 4
    assert any(w["code"] == "resume_git_commit_drift" for w in rs_done["warnings"])
    assert _list_fuse_mounts_under(tmp_path) == []


@pytest.mark.parametrize("arm", [Arm.PF, Arm.GIT])
def test_wp6_run_fork_arm_observability_pause_and_in_place_resume(tmp_path: Path, arm: Arm) -> None:
    _src_dir, ckpt_dir = _build_seed_checkpoint_with_node_modules(tmp_path)
    run_dir = tmp_path / f"resume-fork-{arm}"
    provider = _make_provider()

    # Attempt 1: Stop after turn 1 (writes `post1.txt`) -> pauses cleanly with state persisted.
    a1_running_states: list[dict[str, Any]] = []

    def _attempt1_transport(_p: Provider, _s: str, _body: str, observed: dict[str, Any]) -> dict[str, Any]:
        rs_path = run_dir / RUN_STATE_FILENAME
        if rs_path.is_file():
            a1_running_states.append(json.loads(rs_path.read_text(encoding="utf-8")))
        observed["http_status"] = 200
        observed["done"] = True
        observed["finish"] = "tool_calls"
        observed["usage"] = {"prompt_tokens": 180, "completion_tokens": 30}
        return {
            "role": "assistant",
            "content": "write post1.txt",
            "tool_calls": [
                _make_tool_call("pf1", "write_file", {"path": "post1.txt", "content": "POST_FORK_1\n"})
            ],
        }

    res1 = run_fork_arm(
        ckpt_dir,
        arm=arm,
        run_dir=run_dir,
        provider=provider,
        stop_after_turns=1,
        transport=_attempt1_transport,
        wait=lambda _s: None,
        use_docker=False,
        run_id=f"TB4-R2-WP6-{str(arm).upper()}-001",
        git_commit_short="aaaaaaa",
    )
    assert res1.run_state.status == RunStatus.PAUSED
    assert res1.run_state.workers[0].turns == 1

    # Verify `run_config.json` contains ALL WP-6 fields!
    cfg = load_run_config(run_dir)
    assert cfg is not None
    for field_name in RUN_CONFIG_WP6_FIELDS:
        assert field_name in cfg, f"Missing WP-6 field {field_name!r} in run_config.json"
    assert cfg["mode"] == str(RunMode.RESUME_FORK)
    assert cfg["arm"] == str(arm)
    assert cfg["checkpoint_dir"] == str(ckpt_dir)
    assert cfg["workers_count"] == 1
    assert any(st["status"] == "running" for st in a1_running_states)

    # Attempt 2: Resume in place with `resume=True` + deliberate git commit drift (warn-only!).
    a2_step = 0
    seen_post1_content: list[str] = []

    def _attempt2_transport(_p: Provider, _s: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal a2_step
        parsed = json.loads(body)
        observed["http_status"] = 200
        observed["done"] = True
        a2_step += 1
        if a2_step == 1:
            observed["finish"] = "tool_calls"
            observed["usage"] = {"prompt_tokens": 200, "completion_tokens": 30}
            return {
                "role": "assistant",
                "content": "read post1.txt and write post2.txt",
                "tool_calls": [
                    _make_tool_call("pf2_r", "read_file", {"path": "post1.txt"}),
                    _make_tool_call("pf2_w", "write_file", {"path": "post2.txt", "content": "POST_FORK_2\n"}),
                ],
            }
        for msg in parsed["messages"]:
            if msg.get("role") == "tool" and msg.get("tool_call_id") == "pf2_r":
                seen_post1_content.append(str(msg["content"]))
        observed["finish"] = "stop"
        observed["usage"] = {"prompt_tokens": 220, "completion_tokens": 20}
        return {"role": "assistant", "content": "RESUMED_FORK_DONE"}

    res2 = run_fork_arm(
        ckpt_dir,
        arm=arm,
        run_dir=run_dir,
        provider=provider,
        resume=True,
        transport=_attempt2_transport,
        wait=lambda _s: None,
        use_docker=False,
        git_commit_short="bbbbbbb",
        verifier_fn=lambda ws: 1.0 if ((ws / "post1.txt").is_file() and (ws / "post2.txt").is_file()) else 0.0,
    )

    assert res2.run_state.status == RunStatus.COMPLETED
    assert res2.run_state.workers[0].turns == 3
    assert res2.verification is not None and res2.verification.reward == 1.0
    # In-place resume preserved `post1.txt` without overwriting from checkpoint!
    assert seen_post1_content and "POST_FORK_1" in seen_post1_content[0]
    assert (run_dir / "final-workspace" / "post1.txt").read_text(encoding="utf-8") == "POST_FORK_1\n"
    assert (run_dir / "final-workspace" / "post2.txt").read_text(encoding="utf-8") == "POST_FORK_2\n"
    # Warn-only git commit drift recorded; NO bogus starting_workspace_digest_drift on in-place resume!
    warning_codes = {w.code for w in res2.warnings}
    assert "resume_git_commit_drift" in warning_codes
    assert f"{arm}_starting_workspace_digest_drift" not in warning_codes
    assert _list_fuse_mounts_under(tmp_path) == []
