"""TB4-R2-2.3 Track B silent-prefix fork E2E closure, HarborAdapter integration,
symmetric recovery context, deterministic Recovery Tax ledger, and zero-leak tests.

Verifies:
1. Byte-for-byte identical starting workspace SHA-256 across PF & Git arms (`fork_checkpoint_sha256`).
2. Symmetric post-fork recovery context in the exact `[Host Objective Workspace Snapshot]` slot:
   - PF arm injects compact `pf status` recovery panel + mounts `pf` CLI + UDS RPC + `pf-trace` + `pf-fsop`.
   - Git arm symmetrically injects `git status -s` in the same slot + mounts standard Git worktree.
3. Deterministic objective Recovery Tax ledger (`recovery_tax.json`) persisting ONLY:
   `fork_checkpoint_sha256`, `post_fork_turns`, `post_fork_total_tokens`, `post_fork_wall_ms`, `reward`
   (plus minimal run identity; zero heuristic regex/intent rules).
4. Zero residual FUSE mounts, FUSE daemon processes (`pf_core.mount`), or Docker containers after exit
   — covering CLI `--resume-fork` (both `--materialize-only` and full loop), normal completion, AND
   exception/crash cleanup paths.
5. Real HarborAdapter integration (`--task production-planning`, read-only `~/codes/terminal-bench@def9e92`),
   including frozen `effective_policy.toml` (TB4-R2-2.1), native USER / `rslave` mount fallback,
   `anti_cheat_mounts`, in-container `pf` CLI vs `git` RPC shim, and clean separate verifier grading.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any

import pytest

import pf_runner.cli as cli_mod
from pf_core.contracts import STORE_DB_FILENAME
from pf_core.store import SEED_SCRATCH_DIRNAME, SEED_SCRATCH_MANIFEST_FILENAME
from pf_runner.compaction import (
    _WORKSPACE_SNAPSHOT_HEADER,
    COMPACTION_SECTION_TITLES,
)
from pf_runner.contracts import (
    DOCKER_LABEL_RUN_ID,
    RECOVERY_TAX_FILENAME,
    RECOVERY_TAX_SCHEMA_VERSION,
    RUN_STATE_FILENAME,
    SUMMARY_FILENAME,
    SYSTEMD_UNIT_PREFIXES,
    WORKERS_DIRNAME,
    Arm,
    RecoveryTaxLedger,
    RunMode,
    RunStatus,
    is_standard_run_id,
)
from pf_runner.fork_protocol import (
    FORK_MANIFEST_FILENAME,
    FORK_SESSION_SCRATCH_DIRNAME,
    FORK_SUMMARY_FILENAME,
    resume_fork,
    run_fork_arm,
    run_silent_prefix,
)
from pf_runner.host_archive import archive, summarize_session_usage
from pf_runner.host_provider import Provider
from pf_runner.policy_gen import EFFECTIVE_POLICY_FILENAME

pytestmark = pytest.mark.real_stack

TB4_TASKS_ROOT = Path.home() / "codes" / "terminal-bench" / "tasks"
PRODUCTION_PLANNING_TASK = TB4_TASKS_ROOT / "production-planning"
CACHED_PROD_AGENT_IMAGE = "pf-harbor-agent/production-planning:dffb2489920b"
CACHED_PROD_VERIFIER_IMAGE = "pf-harbor-verifier/production-planning:b8cc75fb441e"


def _make_tool_call(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def _mock_five_section_summary() -> str:
    return (
        "## 当前目标与子单\n- 完成 Track B 分叉点后的剩余修改与验证\n\n"
        "## 已完成改动与产物\n- 修改 `calc.sh`，新增 `notes.txt` 与构建输出 `result.txt`\n\n"
        "## 已验证通过与失败项\n- `sh calc.sh > result.txt` 退出码 0\n\n"
        "## 已排除的死胡同与约束\n- 严禁依赖容器内 Python 运行时\n\n"
        "## 未决问题与下一步\n- 检查工作区状态并生成最终 `final.txt` 交付物\n"
    )


def _list_fuse_mounts_under(prefix: Path) -> list[str]:
    prefix_str = str(prefix.resolve())
    found: list[str] = []
    for line in Path("/proc/mounts").read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[1].startswith(prefix_str) and "fuse" in parts[2]:
            found.append(parts[1])
    return found


def _list_fuse_daemons_for(path_fragment: Path) -> list[tuple[int, str]]:
    frag = str(path_fragment.resolve())
    proc = subprocess.run(
        ["ps", "-eo", "pid=,args="],
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )
    matches: list[tuple[int, str]] = []
    for line in proc.stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        pid_s, _, cmd = stripped.partition(" ")
        if "pf_core.mount" in cmd and frag in cmd:
            matches.append((int(pid_s), cmd))
    return matches


def _list_labeled_containers(run_id: str) -> list[str]:
    if not shutil.which("docker"):
        return []
    proc = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"label={DOCKER_LABEL_RUN_ID}={run_id}"],
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def _docker_has_image(image: str) -> bool:
    if not shutil.which("docker"):
        return False
    proc = subprocess.run(
        ["docker", "image", "inspect", image],
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )
    return proc.returncode == 0


def _create_prefix_checkpoint(tmp_path: Path) -> tuple[Path, Any]:
    """Run a 3-turn offline silent-prefix capture on real libfuse3 + pf-trace and return `(ckpt_dir, res)`."""
    src_dir = tmp_path / "seed_repo"
    src_dir.mkdir(parents=True, exist_ok=True)
    (src_dir / "README.md").write_text("# Track B E2E\n", encoding="utf-8")
    (src_dir / "calc.sh").write_text("#!/bin/sh\necho v1\n", encoding="utf-8")
    os.chmod(src_dir / "calc.sh", 0o755)

    ckpt_dir = tmp_path / "checkpoint"
    provider = Provider.opencode_deepseek_v41_flash(compact_threshold_tokens=64_000)
    turn_num = 0

    def mock_prefix_transport(_prov: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal turn_num
        parsed = json.loads(body)
        observed["http_status"] = 200
        observed["done"] = True
        if "当前目标与进展" in parsed["messages"][0]["content"]:
            observed["finish"] = "stop"
            observed["usage"] = {"prompt_tokens": 900, "completion_tokens": 180}
            return {"role": "assistant", "content": _mock_five_section_summary()}

        turn_num += 1
        observed["finish"] = "tool_calls"
        observed["usage"] = {"prompt_tokens": 300 + turn_num * 50, "completion_tokens": 40}
        script = {
            1: [_make_tool_call("p1", "edit_file", {"path": "calc.sh", "old": "echo v1", "new": "echo v2_ready"})],
            2: [_make_tool_call("p2", "write_file", {"path": "notes.txt", "content": "prefix note\n"})],
            3: [_make_tool_call("p3", "bash", {"command": "sh calc.sh > result.txt"})],
        }
        return {
            "role": "assistant",
            "content": f"Silent prefix step {turn_num}",
            "tool_calls": script[turn_num],
        }

    prefix_res = run_silent_prefix(
        source_dir=src_dir,
        checkpoint_dir=ckpt_dir,
        provider=provider,
        task="Update calc.sh and generate result.txt.",
        fork_at_turns=3,
        transport=mock_prefix_transport,
        wait=lambda _s: None,
    )
    assert turn_num == 3
    assert prefix_res.manifest.zero_pf_leakage["zero_pf_leakage_verified"] is True
    assert _list_fuse_mounts_under(tmp_path) == []
    assert _list_fuse_daemons_for(tmp_path) == []
    return ckpt_dir, prefix_res


def test_recovery_tax_ledger_contract_and_standard_r2_run_id() -> None:
    """Verify RecoveryTaxLedger deterministic schema & TB4-R2 naming helpers."""
    assert is_standard_run_id("TB4-R2-2.3-PF-001")
    assert is_standard_run_id("TB4-R2-2.3-Git-001")
    assert is_standard_run_id("TB4-R1-4.2-PF-001")
    assert "tb4-r1-" in SYSTEMD_UNIT_PREFIXES
    assert "tb4-r2-" in SYSTEMD_UNIT_PREFIXES

    ledger = RecoveryTaxLedger(
        run_id="TB4-R2-2.3-PF-001",
        task_slug="production-planning",
        arm=Arm.PF,
        checkpoint_id="ckpt-123456789abc",
        fork_checkpoint_sha256="b" * 64,
        post_fork_turns=4,
        post_fork_total_tokens=2_500,
        post_fork_wall_ms=850,
        reward=1.0,
    )
    restored = RecoveryTaxLedger.from_json(ledger.to_json())
    assert restored == ledger
    dumped = restored.to_dict()
    assert set(dumped.keys()) == {
        "schema_version",
        "run_id",
        "task_slug",
        "arm",
        "checkpoint_id",
        "fork_checkpoint_sha256",
        "post_fork_turns",
        "post_fork_total_tokens",
        "post_fork_wall_ms",
        "reward",
    }
    assert dumped["schema_version"] == RECOVERY_TAX_SCHEMA_VERSION


def test_track_b_e2e_symmetric_pf_and_git_fork_recovery_context_and_ledger(tmp_path: Path) -> None:
    """Offline mock-provider E2E test verifying SHA-256 parity, symmetric recovery snapshots,
    live PF UDS RPC vs Git worktree tools, deterministic Recovery Tax ledger, and zero FUSE leaks."""
    ckpt_dir, prefix_res = _create_prefix_checkpoint(tmp_path)
    provider = Provider.opencode_deepseek_v41_flash(compact_threshold_tokens=64_000)

    def _run_arm_with_capture(arm: Arm) -> tuple[Any, list[list[dict[str, Any]]], list[dict[str, Any]]]:
        captured_requests: list[list[dict[str, Any]]] = []
        observed_tool_outputs: list[dict[str, Any]] = []
        turn_idx = 0

        def mock_post_fork_transport(_prov: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
            nonlocal turn_idx
            parsed = json.loads(body)
            captured_requests.append(parsed["messages"])
            observed["http_status"] = 200
            observed["done"] = True
            if "当前目标与进展" in parsed["messages"][0]["content"]:
                observed["finish"] = "stop"
                observed["usage"] = {"prompt_tokens": 500, "completion_tokens": 100}
                return {"role": "assistant", "content": _mock_five_section_summary()}

            turn_idx += 1
            if turn_idx == 1:
                observed["finish"] = "tool_calls"
                observed["usage"] = {"prompt_tokens": 410, "completion_tokens": 45}
                status_cmd = "pf status" if arm == Arm.PF else "git status -s"
                return {
                    "role": "assistant",
                    "content": f"Inspect workspace status on {arm} arm",
                    "tool_calls": [
                        _make_tool_call(f"{arm}_t1", "bash", {"command": status_cmd}),
                        _make_tool_call(
                            f"{arm}_t2",
                            "write_file",
                            {"path": "final.txt", "content": "SOLVED_BY_FORK\n"},
                        ),
                    ],
                }
            # Record tool messages visible on turn 2 for audit.
            for msg in parsed["messages"]:
                if msg.get("role") == "tool" and msg.get("tool_call_id") == f"{arm}_t1":
                    observed_tool_outputs.append(json.loads(msg["content"]))
            observed["finish"] = "stop"
            observed["usage"] = {"prompt_tokens": 520, "completion_tokens": 35}
            return {"role": "assistant", "content": f"Completed post-fork task on {arm} arm."}

        def _offline_verifier(final_ws: Path) -> float:
            final_file = final_ws / "final.txt"
            result_file = final_ws / "result.txt"
            if (
                final_file.is_file()
                and final_file.read_text(encoding="utf-8").strip() == "SOLVED_BY_FORK"
                and result_file.is_file()
                and result_file.read_text(encoding="utf-8").strip() == "v2_ready"
            ):
                return 1.0
            return 0.0

        run_dir = tmp_path / f"run-{arm}"
        res = run_fork_arm(
            ckpt_dir,
            arm=arm,
            run_dir=run_dir,
            provider=provider,
            transport=mock_post_fork_transport,
            wait=lambda _s: None,
            use_docker=False,
            run_id=f"TB4-R2-2.3-{str(arm).upper()}-001",
            verifier_fn=_offline_verifier,
        )
        return res, captured_requests, observed_tool_outputs

    pf_res, pf_reqs, pf_tool_outs = _run_arm_with_capture(Arm.PF)
    git_res, git_reqs, git_tool_outs = _run_arm_with_capture(Arm.GIT)

    # 1. Byte-for-byte identical starting workspace SHA-256 across PF & Git arms!
    expected_sha = prefix_res.manifest.workspace_tree_sha256
    assert pf_res.fork_checkpoint_sha256 == expected_sha
    assert git_res.fork_checkpoint_sha256 == expected_sha
    assert pf_res.starting_workspace_sha256 == expected_sha
    assert git_res.starting_workspace_sha256 == expected_sha
    assert pf_res.starting_workspace_sha256 == git_res.starting_workspace_sha256

    # 2. Symmetric post-fork recovery context in the EXACT same objective workspace snapshot slot!
    pf_handoff = pf_reqs[0][1]["content"]
    git_handoff = git_reqs[0][1]["content"]
    assert _WORKSPACE_SNAPSHOT_HEADER in pf_handoff
    assert _WORKSPACE_SNAPSHOT_HEADER in git_handoff
    pf_prefix_summary, _, pf_snap_slot = pf_handoff.partition(_WORKSPACE_SNAPSHOT_HEADER)
    git_prefix_summary, _, git_snap_slot = git_handoff.partition(_WORKSPACE_SNAPSHOT_HEADER)
    # Identical 5-section handoff summary before the snapshot slot!
    assert pf_prefix_summary == git_prefix_summary
    for title in COMPACTION_SECTION_TITLES:
        assert f"## {title}" in pf_prefix_summary

    # PF arm injects compact `pf status` recovery panel; Git arm symmetrically injects `git status -s`!
    assert "[Arm: pf]" in pf_snap_slot
    assert "### pf status" in pf_snap_slot
    assert "session: prefix_s1" in pf_snap_slot
    assert "calc.sh@~" in pf_snap_slot
    assert "git status" not in pf_snap_slot

    assert "[Arm: git]" in git_snap_slot
    assert "### git status -s" in git_snap_slot
    assert "M calc.sh" in git_snap_slot
    assert "notes.txt" in git_snap_slot
    assert "result.txt" in git_snap_slot
    assert "pf status" not in git_snap_slot

    # Zero countdowns in either arm's system prompt or handoff message!
    for prompt_text in (pf_reqs[0][0]["content"], git_reqs[0][0]["content"], pf_handoff, git_handoff):
        lower = prompt_text.lower()
        assert "remaining turns" not in lower
        assert "minutes remaining" not in lower
        assert "countdown" not in lower

    # Live in-loop tool execution proved real UDS RPC `pf status` on PF arm and `git status -s` on Git arm!
    assert len(pf_tool_outs) == 1
    assert pf_tool_outs[0]["exit_code"] == 0
    assert "session: prefix_s1" in pf_tool_outs[0]["output"]
    assert len(git_tool_outs) == 1
    assert git_tool_outs[0]["exit_code"] == 0
    assert "calc.sh" in git_tool_outs[0]["output"]

    # 3. Deterministic Recovery Tax ledger persisted accurately for BOTH arms!
    expected_tokens = (410 + 45) + (520 + 35)
    for arm_res in (pf_res, git_res):
        assert arm_res.run_state.status == RunStatus.COMPLETED
        assert arm_res.run_state.mode == RunMode.RESUME_FORK
        assert (arm_res.run_dir / RUN_STATE_FILENAME).is_file()
        assert (arm_res.run_dir / SUMMARY_FILENAME).is_file()
        assert arm_res.recovery_tax_path == arm_res.run_dir / RECOVERY_TAX_FILENAME
        assert arm_res.recovery_tax_path.is_file()

        raw_tax = json.loads(arm_res.recovery_tax_path.read_text(encoding="utf-8"))
        assert set(raw_tax.keys()) == {
            "schema_version",
            "run_id",
            "task_slug",
            "arm",
            "checkpoint_id",
            "fork_checkpoint_sha256",
            "post_fork_turns",
            "post_fork_total_tokens",
            "post_fork_wall_ms",
            "reward",
        }
        assert raw_tax["fork_checkpoint_sha256"] == expected_sha
        assert raw_tax["post_fork_turns"] == 2
        assert raw_tax["post_fork_total_tokens"] == expected_tokens
        assert isinstance(raw_tax["post_fork_wall_ms"], int) and raw_tax["post_fork_wall_ms"] >= 0
        assert raw_tax["reward"] == 1.0

        # Cross-check token total against persisted workers/w1/session.sqlite3!
        with archive(arm_res.run_dir / WORKERS_DIRNAME / "w1") as db:
            usage = summarize_session_usage(db)
            assert usage.total_tokens == raw_tax["post_fork_total_tokens"]

    # 4. Zero residual FUSE mounts or FUSE daemon processes after exit!
    assert _list_fuse_mounts_under(tmp_path) == []
    assert _list_fuse_daemons_for(tmp_path) == []


def test_track_b_cli_resume_fork_materialize_and_run_zero_fuse_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify `pf_runner.cli --resume-fork` never leaks FUSE mounts or daemons (fixes prior leak bug)."""
    ckpt_dir, prefix_res = _create_prefix_checkpoint(tmp_path)

    # Case A: `--resume-fork ... --materialize-only` via CLI (even if resume_fork mounts FUSE!).
    mat_pf_dir = tmp_path / "cli-mat-pf"
    real_resume_fork = resume_fork
    close_calls = 0

    def _mounting_resume_fork(*args: Any, **kwargs: Any) -> Any:
        # Deliberately force mount_fuse=True to prove cli.py's `closing()` unmounts cleanly!
        kwargs["mount_fuse"] = True
        ctx = real_resume_fork(*args, **kwargs)
        orig_close = ctx.close

        def _tracked_close() -> None:
            nonlocal close_calls
            close_calls += 1
            orig_close()

        ctx.close = _tracked_close  # type: ignore[method-assign]
        return ctx

    monkeypatch.setattr(cli_mod, "resume_fork", _mounting_resume_fork)
    rc = cli_mod.main(
        [
            "--resume-fork",
            str(ckpt_dir),
            "--arm",
            "pf",
            "--run-dir",
            str(mat_pf_dir),
            "--materialize-only",
        ]
    )
    assert rc == 0
    assert close_calls == 1
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["arm"] == "pf"
    assert out_json["workspace_sha256"] == prefix_res.manifest.workspace_tree_sha256
    assert _list_fuse_mounts_under(tmp_path) == []
    assert _list_fuse_daemons_for(tmp_path) == []

    # Case B: `--resume-fork` full post-fork loop via CLI (mocked offline transport).
    def _mock_cli_transport(_prov: Provider, _sid: str, _body: str, observed: dict[str, Any]) -> dict[str, Any]:
        observed["http_status"] = 200
        observed["done"] = True
        observed["finish"] = "stop"
        observed["usage"] = {"prompt_tokens": 200, "completion_tokens": 25}
        return {"role": "assistant", "content": "CLI_FORK_DONE"}

    real_run_fork_arm = run_fork_arm
    monkeypatch.setattr(
        cli_mod,
        "run_fork_arm",
        lambda *a, **kw: real_run_fork_arm(*a, transport=_mock_cli_transport, wait=lambda _s: None, use_docker=False, **kw),
    )
    cli_run_dir = tmp_path / "cli-run-pf"
    rc_run = cli_mod.main(
        [
            "--resume-fork",
            str(ckpt_dir),
            "--arm",
            "pf",
            "--run-dir",
            str(cli_run_dir),
            "--model",
            "deepseek-v4.1-flash",
        ]
    )
    assert rc_run == 0
    run_out = json.loads(capsys.readouterr().out)
    assert run_out["status"] == "completed"
    assert run_out["recovery_tax"]["fork_checkpoint_sha256"] == prefix_res.manifest.workspace_tree_sha256
    assert run_out["recovery_tax"]["post_fork_turns"] == 1
    assert run_out["recovery_tax"]["post_fork_total_tokens"] == 225
    assert _list_fuse_mounts_under(tmp_path) == []
    assert _list_fuse_daemons_for(tmp_path) == []


def test_track_b_exception_path_zero_fuse_process_and_container_leak(tmp_path: Path) -> None:
    """Force crashes inside both `run_silent_prefix` and `run_fork_arm` and verify zero FUSE/daemon leaks."""
    src_dir = tmp_path / "seed"
    src_dir.mkdir()
    (src_dir / "a.txt").write_text("hello\n", encoding="utf-8")
    provider = Provider.opencode_deepseek_v41_flash(compact_threshold_tokens=64_000)

    def _crashing_transport(_prov: Provider, _sid: str, _body: str, _observed: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("simulated unrecoverable transport crash")

    # 1. Crash during `run_silent_prefix` -> zero residual FUSE mount or daemon!
    crash_run_id = f"tb4-r2-crash-prefix-{uuid.uuid4().hex[:8]}"
    with pytest.raises(RuntimeError, match="simulated unrecoverable transport crash"):
        run_silent_prefix(
            source_dir=src_dir,
            checkpoint_dir=tmp_path / "ckpt-crash",
            provider=provider,
            task="Trigger crash.",
            fork_at_turns=2,
            transport=_crashing_transport,
            wait=lambda _s: None,
            run_id=crash_run_id,
        )
    assert _list_fuse_mounts_under(tmp_path) == []
    assert _list_fuse_daemons_for(tmp_path) == []
    assert _list_labeled_containers(crash_run_id) == []

    # 2. Crash during `run_fork_arm` on PF arm -> zero residual FUSE mount, daemon, or container!
    ckpt_dir, _ = _create_prefix_checkpoint(tmp_path / "good")
    fork_crash_id = f"tb4-r2-crash-pf-{uuid.uuid4().hex[:8]}"
    with pytest.raises(RuntimeError, match="simulated unrecoverable transport crash"):
        run_fork_arm(
            ckpt_dir,
            arm=Arm.PF,
            run_dir=tmp_path / "fork-crash-pf",
            provider=provider,
            transport=_crashing_transport,
            wait=lambda _s: None,
            use_docker=False,
            run_id=fork_crash_id,
        )
    assert _list_fuse_mounts_under(tmp_path) == []
    assert _list_fuse_daemons_for(tmp_path) == []
    assert _list_labeled_containers(fork_crash_id) == []


@pytest.mark.skipif(
    not (
        PRODUCTION_PLANNING_TASK.is_dir()
        and _docker_has_image(CACHED_PROD_AGENT_IMAGE)
        and _docker_has_image(CACHED_PROD_VERIFIER_IMAGE)
    ),
    reason="Cached production-planning Harbor images or read-only terminal-bench repo unavailable",
)
def test_track_b_harbor_adapter_integration_real_containers_and_verifier(tmp_path: Path) -> None:
    """Real HarborAdapter Track B E2E test on read-only `production-planning` task:
    - Exercises `--task production-planning`, Seed Tier 3 + frozen `effective_policy.toml`,
      native USER / `rslave` fallback, `anti_cheat_mounts`, in-container `pf` CLI vs `git` RPC shim,
      clean separate verifier container grading, Recovery Tax ledger, and zero container/FUSE leaks.
    """
    ckpt_dir = tmp_path / "harbor-ckpt"
    prefix_run_id = f"tb4-r2-harbor-prefix-{uuid.uuid4().hex[:8]}"
    pf_run_id = f"TB4-R2-2.3-PF-{uuid.uuid4().hex[:6]}"
    git_run_id = f"TB4-R2-2.3-Git-{uuid.uuid4().hex[:6]}"
    provider = Provider.opencode_deepseek_v41_flash(compact_threshold_tokens=64_000)

    prefix_turn = 0

    def mock_prefix_transport(_prov: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal prefix_turn
        parsed = json.loads(body)
        observed["http_status"] = 200
        observed["done"] = True
        if "当前目标与进展" in parsed["messages"][0]["content"]:
            observed["finish"] = "stop"
            observed["usage"] = {"prompt_tokens": 800, "completion_tokens": 150}
            return {"role": "assistant", "content": _mock_five_section_summary()}
        prefix_turn += 1
        observed["finish"] = "tool_calls"
        observed["usage"] = {"prompt_tokens": 350, "completion_tokens": 40}
        return {
            "role": "assistant",
            "content": "Inspect Harbor workspace and write draft note",
            "tool_calls": [
                _make_tool_call("hp1", "write_file", {"path": "output/prefix_probe.txt", "content": "harbor_prefix\n"}),
                _make_tool_call("hp2", "bash", {"command": "ls -la /app/output"}),
            ],
        }

    prefix_res = run_silent_prefix(
        task_dir="production-planning",
        tasks_root=TB4_TASKS_ROOT,
        checkpoint_dir=ckpt_dir,
        provider=provider,
        fork_at_turns=1,
        transport=mock_prefix_transport,
        wait=lambda _s: None,
        run_id=prefix_run_id,
    )

    assert prefix_res.manifest.task_slug == "production-planning"
    assert prefix_res.manifest.effective_policy_filename == EFFECTIVE_POLICY_FILENAME
    assert (ckpt_dir / EFFECTIVE_POLICY_FILENAME).is_file()
    pol_text = (ckpt_dir / EFFECTIVE_POLICY_FILENAME).read_text(encoding="utf-8")
    assert "output/erp_writeback.sql" in pol_text
    assert prefix_res.manifest.zero_pf_leakage["zero_pf_leakage_verified"] is True
    assert prefix_res.manifest.zero_pf_leakage["pf_cli_in_container"] is False
    assert (ckpt_dir / FORK_MANIFEST_FILENAME).is_file()
    assert (ckpt_dir / FORK_SUMMARY_FILENAME).is_file()
    assert (ckpt_dir / STORE_DB_FILENAME).is_file()
    assert _list_labeled_containers(prefix_run_id) == []
    assert _list_fuse_mounts_under(tmp_path) == []
    assert _list_fuse_daemons_for(tmp_path) == []

    def _run_harbor_arm(arm: Arm, run_id: str) -> tuple[Any, list[dict[str, Any]]]:
        tool_receipts: list[dict[str, Any]] = []
        turn = 0

        def mock_transport(_prov: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
            nonlocal turn
            parsed = json.loads(body)
            observed["http_status"] = 200
            observed["done"] = True
            turn += 1
            if turn == 1:
                observed["finish"] = "tool_calls"
                observed["usage"] = {"prompt_tokens": 400, "completion_tokens": 40}
                cmd = "pf status" if arm == Arm.PF else "git status -s"
                return {
                    "role": "assistant",
                    "content": f"Check container {arm} CLI",
                    "tool_calls": [_make_tool_call(f"h_{arm}_1", "bash", {"command": cmd})],
                }
            for msg in parsed["messages"]:
                if msg.get("role") == "tool" and msg.get("tool_call_id") == f"h_{arm}_1":
                    tool_receipts.append(json.loads(msg["content"]))
            observed["finish"] = "stop"
            observed["usage"] = {"prompt_tokens": 450, "completion_tokens": 30}
            return {"role": "assistant", "content": f"Finished harbor {arm} check."}

        res = run_fork_arm(
            ckpt_dir,
            arm=arm,
            run_dir=tmp_path / f"harbor-{arm}",
            provider=provider,
            tasks_root=TB4_TASKS_ROOT,
            transport=mock_transport,
            wait=lambda _s: None,
            run_id=run_id,
            skip_verifier=False,
        )
        return res, tool_receipts

    pf_res, pf_receipts = _run_harbor_arm(Arm.PF, pf_run_id)
    git_res, git_receipts = _run_harbor_arm(Arm.GIT, git_run_id)

    # Byte-for-byte identical starting workspace SHA-256 across Harbor PF & Git containers!
    assert pf_res.starting_workspace_sha256 == prefix_res.manifest.workspace_tree_sha256
    assert git_res.starting_workspace_sha256 == prefix_res.manifest.workspace_tree_sha256
    assert pf_res.starting_workspace_sha256 == git_res.starting_workspace_sha256

    # Symmetric recovery snapshots injected cleanly!
    assert "### pf status" in pf_res.recovery_snapshot
    assert "output/prefix_probe.txt" in pf_res.recovery_snapshot
    assert "### git status -s" in git_res.recovery_snapshot
    assert "?? output/" in git_res.recovery_snapshot

    # Real in-container CLI execution succeeded over UDS RPC (PF) and GitRpcServer (Git)!
    assert len(pf_receipts) == 1 and pf_receipts[0]["exit_code"] == 0
    assert "session: prefix_s1" in pf_receipts[0]["output"]
    assert len(git_receipts) == 1 and git_receipts[0]["exit_code"] == 0
    assert "output/" in git_receipts[0]["output"]

    # Clean separate verifier container ran and produced deterministic reward + Recovery Tax ledger!
    assert pf_res.verification is not None and pf_res.verification.verified is True
    assert git_res.verification is not None and git_res.verification.verified is True
    assert pf_res.recovery_tax.reward == pf_res.verification.reward
    assert git_res.recovery_tax.reward == git_res.verification.reward
    assert pf_res.recovery_tax.post_fork_turns == 2
    assert git_res.recovery_tax.post_fork_turns == 2
    assert pf_res.recovery_tax.post_fork_total_tokens == 920
    assert git_res.recovery_tax.post_fork_total_tokens == 920

    # Zero residual containers, FUSE mounts, or FUSE daemon processes!
    assert _list_labeled_containers(prefix_run_id) == []
    assert _list_labeled_containers(pf_run_id) == []
    assert _list_labeled_containers(git_run_id) == []
    assert _list_fuse_mounts_under(tmp_path) == []
    assert _list_fuse_daemons_for(tmp_path) == []


def test_track_b_tier3_seed_scratch_and_prefix_scratch_sha256_parity(tmp_path: Path) -> None:
    """Regression test: seeded Tier 3 (`node_modules/` + symlink) and prefix-created Tier 3
    (`dist/bundle.js`, `__pycache__/mod.pyc`) survive Track B fork with exact SHA-256 parity
    between PF & Git arms, zero digest-drift warnings, and live readability inside mounted PF."""
    src_dir = tmp_path / "seed_tier3_repo"
    (src_dir / "node_modules" / "pkg").mkdir(parents=True)
    (src_dir / "node_modules" / ".bin").mkdir(parents=True)
    (src_dir / "app.js").write_text("console.log('v1');\n", encoding="utf-8")
    (src_dir / "node_modules" / "pkg" / "index.js").write_text("module.exports = 'SEED_PKG_OK';\n", encoding="utf-8")
    os.symlink("../pkg/index.js", src_dir / "node_modules" / ".bin" / "pkg")

    ckpt_dir = tmp_path / "ckpt_tier3"
    provider = Provider.opencode_deepseek_v41_flash(compact_threshold_tokens=64_000)
    turn_num = 0

    def mock_prefix_transport(_prov: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal turn_num
        parsed = json.loads(body)
        observed["http_status"] = 200
        observed["done"] = True
        if "当前目标与进展" in parsed["messages"][0]["content"]:
            observed["finish"] = "stop"
            observed["usage"] = {"prompt_tokens": 600, "completion_tokens": 120}
            return {"role": "assistant", "content": _mock_five_section_summary()}
        turn_num += 1
        observed["finish"] = "tool_calls"
        observed["usage"] = {"prompt_tokens": 300, "completion_tokens": 40}
        if turn_num == 1:
            return {
                "role": "assistant",
                "content": "Edit app.js and emit Tier 3 build/cache outputs",
                "tool_calls": [
                    _make_tool_call("t3_1", "edit_file", {"path": "app.js", "old": "v1", "new": "v2"}),
                    _make_tool_call(
                        "t3_2",
                        "bash",
                        {
                            "command": (
                                "mkdir -p dist __pycache__ && "
                                "printf 'BUNDLE_V2\\n' > dist/bundle.js && "
                                "printf 'PYC_BYTES\\n' > __pycache__/mod.pyc"
                            )
                        },
                    ),
                ],
            }
        return {
            "role": "assistant",
            "content": "Verify seed and prefix Tier 3 files exist",
            "tool_calls": [_make_tool_call("t3_3", "bash", {"command": "cat node_modules/pkg/index.js dist/bundle.js"})],
        }

    prefix_res = run_silent_prefix(
        source_dir=src_dir,
        checkpoint_dir=ckpt_dir,
        provider=provider,
        task="Update app.js and build dist bundle.",
        fork_at_turns=2,
        transport=mock_prefix_transport,
        wait=lambda _s: None,
    )

    # Checkpoint persists seed_scratch, seed_scratch_manifest.json, and session_scratch cleanly.
    assert (ckpt_dir / SEED_SCRATCH_DIRNAME / "node_modules" / "pkg" / "index.js").is_file()
    assert (ckpt_dir / SEED_SCRATCH_DIRNAME / "node_modules" / ".bin" / "pkg").is_symlink()
    assert (ckpt_dir / SEED_SCRATCH_MANIFEST_FILENAME).is_file()
    assert (ckpt_dir / FORK_SESSION_SCRATCH_DIRNAME / "dist" / "bundle.js").is_file()
    assert (ckpt_dir / FORK_SESSION_SCRATCH_DIRNAME / "__pycache__" / "mod.pyc").is_file()

    # 1. Verify `resume_fork(..., arm=Arm.PF, mount_fuse=True)` preserves all Tier 3 files with 0 drift warnings!
    with resume_fork(ckpt_dir, arm=Arm.PF, output_dir=tmp_path / "resume-pf", mount_fuse=True) as pf_ctx:
        assert pf_ctx.workspace_digest.tree_sha256 == prefix_res.manifest.workspace_tree_sha256
        assert pf_ctx.warnings == []
        assert (pf_ctx.workspace_dir / "node_modules" / "pkg" / "index.js").read_text(encoding="utf-8") == (
            "module.exports = 'SEED_PKG_OK';\n"
        )
        assert (pf_ctx.workspace_dir / "node_modules" / ".bin" / "pkg").is_symlink()
        assert (pf_ctx.workspace_dir / "dist" / "bundle.js").read_text(encoding="utf-8") == "BUNDLE_V2\n"
        assert (pf_ctx.workspace_dir / "__pycache__" / "mod.pyc").read_text(encoding="utf-8") == "PYC_BYTES\n"

    # 2. Verify full `run_fork_arm()` on BOTH PF and Git arms preserves exact SHA-256 parity and live Tier 3 reads!
    pf_read_receipts: list[dict[str, Any]] = []

    def _run_arm(arm: Arm) -> Any:
        turn = 0

        def _tr(_p: Provider, _s: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
            nonlocal turn
            parsed = json.loads(body)
            observed["http_status"] = 200
            observed["done"] = True
            turn += 1
            if turn == 1:
                observed["finish"] = "tool_calls"
                observed["usage"] = {"prompt_tokens": 350, "completion_tokens": 35}
                return {
                    "role": "assistant",
                    "content": "Read seeded and prefix Tier 3 files live",
                    "tool_calls": [
                        _make_tool_call(
                            f"read_{arm}",
                            "bash",
                            {
                                "command": (
                                    "cat node_modules/pkg/index.js && "
                                    "readlink node_modules/.bin/pkg && "
                                    "cat dist/bundle.js && "
                                    "cat __pycache__/mod.pyc"
                                )
                            },
                        )
                    ],
                }
            for msg in parsed["messages"]:
                if arm == Arm.PF and msg.get("role") == "tool" and msg.get("tool_call_id") == f"read_{arm}":
                    pf_read_receipts.append(json.loads(msg["content"]))
            observed["finish"] = "stop"
            observed["usage"] = {"prompt_tokens": 400, "completion_tokens": 30}
            return {"role": "assistant", "content": "TIER3_PARITY_OK"}

        return run_fork_arm(
            ckpt_dir,
            arm=arm,
            run_dir=tmp_path / f"run-tier3-{arm}",
            provider=provider,
            transport=_tr,
            wait=lambda _s: None,
            use_docker=False,
            run_id=f"TB4-R2-2.3-T3-{str(arm).upper()}-001",
        )

    pf_res = _run_arm(Arm.PF)
    git_res = _run_arm(Arm.GIT)

    expected_sha = prefix_res.manifest.workspace_tree_sha256
    assert pf_res.starting_workspace_sha256 == expected_sha
    assert git_res.starting_workspace_sha256 == expected_sha
    assert pf_res.starting_workspace_sha256 == git_res.starting_workspace_sha256
    assert pf_res.warnings == ()
    assert git_res.warnings == ()

    # Live Tier 3 readability inside mounted PF arm verified!
    assert len(pf_read_receipts) == 1
    assert pf_read_receipts[0]["exit_code"] == 0
    assert "SEED_PKG_OK" in pf_read_receipts[0]["output"]
    assert "../pkg/index.js" in pf_read_receipts[0]["output"]
    assert "BUNDLE_V2" in pf_read_receipts[0]["output"]
    assert "PYC_BYTES" in pf_read_receipts[0]["output"]

    # Seed Tier 3 (`node_modules/`) committed in Git baseline -> NO false `?? node_modules/` in `git status -s`!
    assert "node_modules" not in git_res.recovery_snapshot
    assert "M app.js" in git_res.recovery_snapshot
    assert "dist/" in git_res.recovery_snapshot

    # Zero residual FUSE mounts or FUSE daemons!
    assert _list_fuse_mounts_under(tmp_path) == []
    assert _list_fuse_daemons_for(tmp_path) == []
