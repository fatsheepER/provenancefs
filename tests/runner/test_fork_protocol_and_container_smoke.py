"""Real single-container smoke & Track B fork protocol acceptance tests.

Verifies:
- All 6 base tools (`bash`, `read_file`, `write_file`, `edit_file`, `search_files`, `glob_files`)
  executing inside a real zero-Python Docker container via C11 static `pf-fsop` and `pf-trace`.
- Track B `--mode silent-prefix --fork-at-turns 6` inside a real zero-Python Docker container
  mounted over real `libfuse3` FUSE (`MountedSession`):
  * ZERO `pf` CLI mounted in the container and ZERO `pf_context` leakage.
  * Clean checkpoint freeze (`manifest.json`, `compacted_summary.json`, `store.sqlite3`, `workspace/`).
- Track B `--resume-fork <checkpoint_dir> --arm git` and `--arm pf`:
  * Byte-identical initial workspaces verified by SHA-256 tree digest and file-by-file comparison.
  * PF arm immediately queries silently captured prefix history (`activities`, `events`, `drafts`, `pf status`).
- Zero residual Docker containers or FUSE mounts after tests.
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

from pf_core.contracts import CONTAINER_BIN_DIR, PF_TRACE_DIR, STORE_DB_FILENAME
from pf_core.mount import is_user_allow_other_enabled
from pf_runner.compaction import COMPACTION_SECTION_TITLES, build_git_workspace_snapshot
from pf_runner.contracts import DOCKER_LABEL_RUN_ID, Arm
from pf_runner.fork_protocol import (
    FORK_MANIFEST_FILENAME,
    FORK_SUMMARY_FILENAME,
    compute_workspace_digest,
    resume_fork,
    run_silent_prefix,
)
from pf_runner.fork_protocol import (
    main as fork_cli_main,
)
from pf_runner.host_archive import archive, summarize_session_usage
from pf_runner.host_loop import DEFAULT_HOST_NATIVE_BIN_DIR, ContainerToolWorkspace, run_session
from pf_runner.host_provider import Provider, ProviderError

pytestmark = pytest.mark.real_stack

ZERO_PYTHON_IMAGE = "swe-milestone-preflight/busybox:1.37.0"


def _docker_has_image(image: str) -> bool:
    proc = subprocess.run(
        ["docker", "image", "inspect", image],
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )
    return proc.returncode == 0


def _make_tool_call(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def _mock_five_section_summary() -> str:
    return (
        "## 当前目标与子单\n- 构建并验证 Track B 静默前缀工作区\n\n"
        "## 已完成改动与产物\n- 创建并编辑 `calc.sh` 与 `notes.txt`，生成产物 `result.txt`\n\n"
        "## 已验证通过与失败项\n- `sh calc.sh > result.txt` 退出码 0\n\n"
        "## 已排除的死胡同与约束\n- 容器内无 Python，仅使用静态 C11 工具链与 POSIX sh\n\n"
        "## 未决问题与下一步\n- 在分叉后的 Git / PF 双臂继续后续任务\n"
    )


def _list_labeled_containers(run_id: str) -> list[str]:
    proc = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"label={DOCKER_LABEL_RUN_ID}={run_id}"],
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def _list_fuse_mounts_under(prefix: Path) -> list[str]:
    prefix_str = str(prefix.resolve())
    matches: list[str] = []
    for line in Path("/proc/mounts").read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[1].startswith(prefix_str) and "fuse" in parts[2]:
            matches.append(parts[1])
    return matches


@pytest.mark.skipif(not _docker_has_image(ZERO_PYTHON_IMAGE), reason=f"Docker image {ZERO_PYTHON_IMAGE} unavailable")
def test_real_zero_python_container_smoke_all_six_tools_and_compaction(tmp_path: Path) -> None:
    """Single-container smoke test with ZERO Python in container, C11 pf-fsop + pf-trace, and Tier 1/2 compaction."""
    ws_dir = tmp_path / "workspace"
    ws_dir.mkdir()
    (ws_dir / "seed.txt").write_text("line1\nneedle_here\nline3\n", encoding="utf-8")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool_bin in ("pf-fsop", "pf-trace"):
        src = DEFAULT_HOST_NATIVE_BIN_DIR / tool_bin
        assert src.is_file(), f"Missing compiled binary {src}; run `make -C native`"
        shutil.copy2(src, bin_dir / tool_bin)
        os.chmod(bin_dir / tool_bin, 0o755)

    trace_dir = tmp_path / "pf-trace"
    trace_dir.mkdir(mode=0o777)

    run_id = f"smoke-{uuid.uuid4().hex[:8]}"
    cname = f"tb4-r1-smoke-{run_id}"
    uid_gid = f"{os.getuid()}:{os.getgid()}"

    proc = subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--name",
            cname,
            "--user",
            uid_gid,
            "--cap-add=SYS_PTRACE",
            "--security-opt",
            "seccomp=unconfined",
            "--label",
            f"{DOCKER_LABEL_RUN_ID}={run_id}",
            "-v",
            f"{ws_dir}:/workspace:rw",
            "-v",
            f"{bin_dir}:{CONTAINER_BIN_DIR}:ro",
            "-v",
            f"{trace_dir}:{PF_TRACE_DIR}:rw",
            "-w",
            "/workspace",
            ZERO_PYTHON_IMAGE,
            "/bin/sh",
            "-c",
            "trap 'exit 0' TERM INT; while true; do sleep 1; done",
        ],
        capture_output=True,
        text=True,
        timeout=30.0,
        check=True,
    )
    container_id = proc.stdout.strip() or cname

    try:
        # Confirm ZERO Python inside container
        py_check = subprocess.run(
            ["docker", "exec", container_id, "/bin/sh", "-c", "which python3 python 2>/dev/null || echo ZERO_PYTHON"],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=True,
        )
        assert py_check.stdout.strip() == "ZERO_PYTHON"

        workspace = ContainerToolWorkspace(
            container_id,
            workdir="/workspace",
            user=uid_gid,
            trace_enabled=True,
            host_trace_dir=trace_dir,
            container_trace_dir=PF_TRACE_DIR,
            snapshot_callback=lambda: build_git_workspace_snapshot(
                lambda: "?? created.txt\n M seed.txt",
                board_list_fn=lambda: "t1 [in_progress] w1: container-smoke",
            ),
        )

        provider = Provider.opencode_deepseek_v41_flash(compact_threshold_tokens=1_000, compact_tail_tokens=400)
        turn = 0
        compacted_count = 0

        def mock_transport(_prov: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
            nonlocal turn, compacted_count
            parsed = json.loads(body)
            observed["http_status"] = 200
            observed["done"] = True
            if "当前目标与进展" in parsed["messages"][0]["content"]:
                compacted_count += 1
                observed["finish"] = "stop"
                observed["usage"] = {"prompt_tokens": 750, "completion_tokens": 160}
                return {"role": "assistant", "content": _mock_five_section_summary()}

            turn += 1
            if turn == 1:
                observed["finish"] = "tool_calls"
                observed["usage"] = {"prompt_tokens": 250, "completion_tokens": 35}
                return {
                    "role": "assistant",
                    "content": "Create bulky file & read seed",
                    "tool_calls": [
                        _make_tool_call("c1", "write_file", {"path": "created.txt", "content": "HEADER\n" + ("M" * 2400) + "\nFOOTER\n"}),
                        _make_tool_call("c2", "read_file", {"path": "seed.txt", "start_line": 1, "end_line": 10}),
                    ],
                }
            if turn == 2:
                observed["finish"] = "tool_calls"
                observed["usage"] = {"prompt_tokens": 1_200, "completion_tokens": 35}
                return {
                    "role": "assistant",
                    "content": "Edit, search, glob, and traced bash",
                    "tool_calls": [
                        _make_tool_call("c3", "edit_file", {"path": "seed.txt", "old": "needle_here", "new": "NEEDLE_FIXED"}),
                        _make_tool_call("c4", "search_files", {"pattern": "NEEDLE_FIXED"}),
                        _make_tool_call("c5", "glob_files", {"pattern": "*.txt"}),
                        _make_tool_call("c6", "bash", {"command": "cat seed.txt > copied.txt && echo BUSYBOX_OK"}),
                    ],
                }
            observed["finish"] = "stop"
            observed["usage"] = {"prompt_tokens": 450, "completion_tokens": 30}
            return {"role": "assistant", "content": "CONTAINER_SMOKE_PASSED"}

        sess_dir = tmp_path / "session"
        state = run_session(
            sess_dir,
            provider,
            workspace,
            task="Exercise all 6 native tools inside zero-Python BusyBox container.",
            transport=mock_transport,
            wait=lambda _s: None,
            compact_threshold_tokens=1_000,
            compact_tail_tokens=400,
            tier1_fold_min_chars=500,
            tier1_keep_recent_tools=1,
        )

        assert state["phase"] == "complete"
        assert state["answer"] == "CONTAINER_SMOKE_PASSED"
        assert compacted_count >= 1
        assert state["compaction_tier2_count"] >= 1
        assert (ws_dir / "seed.txt").read_text(encoding="utf-8") == "line1\nNEEDLE_FIXED\nline3\n"
        assert (ws_dir / "copied.txt").read_text(encoding="utf-8") == "line1\nNEEDLE_FIXED\nline3\n"
        trace_files = list(trace_dir.glob("*.jsonl"))
        assert len(trace_files) == 1
        trace_text = trace_files[0].read_text(encoding="utf-8")
        assert "/workspace/copied.txt" in trace_text

        with archive(sess_dir) as db:
            usage = summarize_session_usage(db)
            assert usage.compaction_attempts == compacted_count
            assert usage.compaction_tokens == compacted_count * (750 + 160)
    finally:
        subprocess.run(["docker", "rm", "-f", container_id], capture_output=True, timeout=20.0, check=False)

    assert _list_labeled_containers(run_id) == []


@pytest.mark.parametrize("trigger", ["turns", "tokens", "raised_turns"])
def test_resume_failed_prefix_summary_keeps_exact_boundary(tmp_path: Path, trigger: str) -> None:
    seed = tmp_path / "seed"
    seed.mkdir()
    ckpt = tmp_path / "checkpoint"
    run_id = f"tb4-summary-{uuid.uuid4().hex[:8]}"
    use_docker = trigger == "turns" and _docker_has_image(ZERO_PYTHON_IMAGE) and is_user_allow_other_enabled()
    provider = Provider.opencode_deepseek_v41_flash(compact_tail_tokens=0)
    summaries: list[str] = []
    turns = 0

    def transport(_prov: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal turns
        observed.update(http_status=200, done=True, usage={"prompt_tokens": 100, "completion_tokens": 20})
        if "当前目标与进展" in json.loads(body)["messages"][0]["content"]:
            summaries.append(body)
            if len(summaries) == 1:
                observed.update(finish="length", usage={"prompt_tokens": 500, "completion_tokens": 16_384})
                raise ProviderError("incomplete", "finish_reason=length")
            observed["finish"] = "stop"
            return {"role": "assistant", "content": _mock_five_section_summary()}
        turns += 1
        assert turns <= (3 if trigger == "raised_turns" else 2), "worker ran past the checkpoint"
        observed["finish"] = "tool_calls"
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                _make_tool_call(f"write{turns}", "write_file", {"path": f"step{turns}.txt", "content": "done"})
            ],
        }

    def run(resume: bool):
        return run_silent_prefix(
            checkpoint_dir=ckpt,
            source_dir=seed,
            task="Write marker files.",
            run_id=run_id,
            provider=provider,
            docker_image=ZERO_PYTHON_IMAGE if use_docker else None,
            compact_tail_tokens=0,
            fork_at_turns=None if trigger == "tokens" else (3 if resume and trigger == "raised_turns" else 2),
            fork_at_tokens=200 if trigger == "tokens" else None,
            transport=transport,
            resume=resume,
        )

    with pytest.raises(ProviderError, match="finish_reason=length"):
        run(False)
    assert not (ckpt / FORK_MANIFEST_FILENAME).exists()
    failed = json.loads((ckpt / "run_state.json").read_text())
    assert failed["status"] == "failed"
    assert failed["workers"][0]["turns"] == 2
    assert failed["workers"][0]["total_tokens"] == 2 * 120 + 500 + 16_384
    result = run(True)
    expected = 3 if trigger == "raised_turns" else 2
    assert turns == result.manifest.actual_turns == expected
    assert result.manifest.actual_total_tokens == (expected + 1) * 120 + 500 + 16_384
    assert len(summaries) == 2
    if expected == 2:
        assert summaries[0] == summaries[1]
    assert sorted(p.name for p in (ckpt / "workspace").iterdir()) == [f"step{i+1}.txt" for i in range(expected)]
    assert result.manifest.zero_pf_leakage["passed"] is True
    assert _list_fuse_mounts_under(tmp_path) == []
    if use_docker:
        assert _list_labeled_containers(run_id) == []


def test_track_b_silent_prefix_6_turns_and_symmetric_git_pf_resume(tmp_path: Path) -> None:
    """Acceptance scenario (c): `--mode silent-prefix --fork-at-turns 6` on real libfuse3 + pf-trace,
    followed by `--resume-fork --arm git` and `--arm pf` verifying byte-identical workspaces and
    immediate PF history queryability."""
    src_dir = tmp_path / "seed_repo"
    src_dir.mkdir()
    (src_dir / "README.md").write_text("# Track B Demo\n", encoding="utf-8")
    (src_dir / "calc.sh").write_text("#!/bin/sh\necho v1\n", encoding="utf-8")
    os.chmod(src_dir / "calc.sh", 0o755)

    ckpt_dir = tmp_path / "checkpoint"
    run_id = f"tb4-fork-{uuid.uuid4().hex[:8]}"
    provider = Provider.opencode_deepseek_v41_flash(compact_threshold_tokens=64_000)
    use_docker = _docker_has_image(ZERO_PYTHON_IMAGE) and is_user_allow_other_enabled()

    turn_num = 0

    def mock_prefix_transport(_prov: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal turn_num
        parsed = json.loads(body)
        observed["http_status"] = 200
        observed["done"] = True
        if "当前目标与进展" in parsed["messages"][0]["content"]:
            observed["finish"] = "stop"
            observed["usage"] = {"prompt_tokens": 1_200, "completion_tokens": 220}
            return {"role": "assistant", "content": _mock_five_section_summary()}

        turn_num += 1
        observed["finish"] = "tool_calls"
        observed["usage"] = {"prompt_tokens": 400 + turn_num * 50, "completion_tokens": 40}

        script = {
            1: [_make_tool_call("p1", "read_file", {"path": "calc.sh"})],
            2: [_make_tool_call("p2", "write_file", {"path": "notes.txt", "content": "step 2 note\n"})],
            3: [_make_tool_call("p3", "edit_file", {"path": "calc.sh", "old": "echo v1", "new": "echo v2_computed"})],
            4: [_make_tool_call("p4", "bash", {"command": "sh calc.sh > result.txt"})],
            5: [_make_tool_call("p5", "search_files", {"pattern": "v2_computed"})],
            6: [_make_tool_call("p6", "bash", {"command": "cat notes.txt result.txt > combined.txt"})],
            # Turn 7 should NEVER execute because --fork-at-turns 6 stops cleanly after turn 6!
            7: [_make_tool_call("p7", "write_file", {"path": "SHOULD_NOT_EXIST.txt", "content": "bad"})],
        }
        return {
            "role": "assistant",
            "content": f"Prefix turn {turn_num}",
            "tool_calls": script[turn_num],
        }

    prefix_res = run_silent_prefix(
        source_dir=src_dir,
        checkpoint_dir=ckpt_dir,
        provider=provider,
        task="Run 6 prefix steps without any PF awareness.",
        fork_at_turns=6,
        transport=mock_prefix_transport,
        wait=lambda _s: None,
        docker_image=ZERO_PYTHON_IMAGE if use_docker else None,
        container_workdir="/workspace",
        run_id=run_id,
    )

    # 1. Verify fork stopped exactly at turn 6 and froze all required artifacts
    assert turn_num == 6
    assert prefix_res.manifest.actual_turns == 6
    assert prefix_res.manifest.fork_at_turns == 6
    assert (ckpt_dir / FORK_MANIFEST_FILENAME).is_file()
    assert (ckpt_dir / FORK_SUMMARY_FILENAME).is_file()
    assert (ckpt_dir / STORE_DB_FILENAME).is_file()
    assert not (ckpt_dir / "workspace" / "SHOULD_NOT_EXIST.txt").exists()
    assert (ckpt_dir / "workspace" / "combined.txt").read_text(encoding="utf-8") == "step 2 note\nv2_computed\n"

    # 2. Verify ZERO PF CLI and ZERO pf_context leakage during silent prefix
    leak = prefix_res.manifest.zero_pf_leakage
    assert leak["zero_pf_leakage_verified"] is True
    assert leak["pf_cli_in_bin"] is False
    assert leak["pf_cli_in_container"] is False
    assert leak["pf_env_in_container"] == []
    assert leak["pf_context_references"] == 0
    assert leak["mounted_binaries"] == ["pf-fsop", "pf-trace"]
    for title in COMPACTION_SECTION_TITLES:
        assert f"## {title}" in prefix_res.summary_text

    # 3. Verify zero residual containers or FUSE mounts after silent-prefix teardown
    assert _list_labeled_containers(run_id) == []
    assert _list_fuse_mounts_under(tmp_path) == []

    # 4. Resume both arms from the exact same `<checkpoint_dir>`
    git_out = tmp_path / "arm_git"
    pf_out = tmp_path / "arm_pf"

    with (
        resume_fork(ckpt_dir, arm=Arm.GIT, output_dir=git_out, init_separate_git_dir=True) as git_ctx,
        resume_fork(ckpt_dir, arm=Arm.PF, output_dir=pf_out, mount_fuse=True) as pf_ctx,
    ):
        # Byte-identical initial workspaces across Git arm and live FUSE-mounted PF arm!
        assert git_ctx.workspace_digest.tree_sha256 == prefix_res.manifest.workspace_tree_sha256
        assert pf_ctx.workspace_digest.tree_sha256 == prefix_res.manifest.workspace_tree_sha256
        assert git_ctx.workspace_digest.tree_sha256 == pf_ctx.workspace_digest.tree_sha256
        assert git_ctx.workspace_digest.files == pf_ctx.workspace_digest.files
        assert git_ctx.warnings == []
        assert pf_ctx.warnings == []

        # Verify Git arm has separate git repo working cleanly without polluting workspace/
        assert not (git_ctx.workspace_dir / ".git").exists()
        assert git_ctx.git_dir is not None
        git_st = subprocess.run(
            ["git", "--git-dir", str(git_ctx.git_dir), "--work-tree", str(git_ctx.workspace_dir), "status", "-s"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert git_st.stdout.strip() == ""

        # Verify PF arm IMMEDIATELY queries silently captured prefix history in store.sqlite3!
        acts = pf_ctx.query_prefix_activities()
        assert len(acts) >= 2
        cmds = [a["cmd"] for a in acts]
        assert any("sh calc.sh > result.txt" in c for c in cmds)
        assert any("cat notes.txt result.txt > combined.txt" in c for c in cmds)

        events = pf_ctx.query_prefix_events()
        assert len(events) > 0

        drafts = pf_ctx.query_prefix_drafts()
        draft_paths = {d["path"] for d in drafts}
        assert {"calc.sh", "notes.txt", "result.txt", "combined.txt"}.issubset(draft_paths)

        pf_status_text = pf_ctx.format_pf_status()
        assert "session: prefix_s1" in pf_status_text
        assert "calc.sh@~" in pf_status_text

    # 5. Verify zero residual FUSE mounts after context managers exit!
    assert _list_fuse_mounts_under(tmp_path) == []

    # 6. Also exercise CLI `--resume-fork <checkpoint_dir> --arm {git,pf}` directly
    cli_git_out = tmp_path / "cli_git"
    cli_pf_out = tmp_path / "cli_pf"
    assert fork_cli_main(["--resume-fork", str(ckpt_dir), "--arm", "git", "--output-dir", str(cli_git_out)]) == 0
    assert fork_cli_main(["--resume-fork", str(ckpt_dir), "--arm", "pf", "--output-dir", str(cli_pf_out)]) == 0
    assert compute_workspace_digest(cli_git_out / "workspace").tree_sha256 == compute_workspace_digest(
        cli_pf_out / "workspace"
    ).tree_sha256
    assert _list_fuse_mounts_under(tmp_path) == []


def test_track_b_fork_at_tokens_trigger_and_operator_sovereignty_resume(tmp_path: Path) -> None:
    """Verify `--fork-at-tokens` trigger freezes cleanly and drift on resume warns without blocking."""
    src_dir = tmp_path / "seed"
    src_dir.mkdir()
    (src_dir / "data.txt").write_text("v0\n", encoding="utf-8")

    ckpt_dir = tmp_path / "ckpt_tok"
    provider = Provider.openai_gpt_62_sol(compact_threshold_tokens=64_000)
    turn_num = 0

    def mock_transport(_prov: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal turn_num
        parsed = json.loads(body)
        observed["http_status"] = 200
        observed["done"] = True
        first_input = parsed["input"][0]["content"]
        if "当前目标与进展" in first_input:
            observed["finish"] = "stop"
            observed["usage"] = {"input_tokens": 600, "output_tokens": 120}
            return {"role": "assistant", "content": _mock_five_section_summary()}

        turn_num += 1
        observed["finish"] = "tool_calls"
        # 550 tokens per turn -> after turn 2 cumulative is 1100 >= 1000!
        observed["usage"] = {"input_tokens": 500, "output_tokens": 50}
        return {
            "role": "assistant",
            "content": f"Token step {turn_num}",
            "tool_calls": [_make_tool_call(f"tk{turn_num}", "write_file", {"path": f"step{turn_num}.txt", "content": f"{turn_num}\n"})],
        }

    res = run_silent_prefix(
        source_dir=src_dir,
        checkpoint_dir=ckpt_dir,
        provider=provider,
        task="Run until 1000 tokens.",
        fork_at_tokens=1_000,
        transport=mock_transport,
        wait=lambda _s: None,
    )
    assert turn_num == 2
    assert res.manifest.actual_turns == 2
    assert res.manifest.fork_at_tokens == 1_000
    assert res.manifest.actual_total_tokens >= 1_000
    assert (ckpt_dir / "workspace" / "step2.txt").is_file()
    assert not (ckpt_dir / "workspace" / "step3.txt").exists()

    # Introduce deliberate file drift in checkpoint workspace -> Operator Sovereignty warns, NEVER blocks!
    (ckpt_dir / "workspace" / "extra_drift.txt").write_text("operator edit\n", encoding="utf-8")
    with resume_fork(ckpt_dir, arm=Arm.GIT, output_dir=tmp_path / "drifted_git") as ctx:
        assert any(w.code == "fork_workspace_digest_drift" for w in ctx.warnings)
        assert (ctx.workspace_dir / "extra_drift.txt").is_file()
    assert _list_fuse_mounts_under(tmp_path) == []
