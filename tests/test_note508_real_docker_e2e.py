"""NOTE-508 WP-7: Real Docker + libfuse3 + `react-lead-form` end-to-end acceptance suite.

Exercises real Docker containers (`pf-harbor-agent/react-lead-form`), real `libfuse3`
mounts (`MountedSession`), real C11 static binaries (`pf`, `pf-fsop`, `pf-trace`), and
real host RPC servers (`PFRpcServer` / `GitRpcServer`) driven by deterministic scripted
LLM transports (zero external LLM API calls):

1. Track B full real Docker + FUSE pipeline (`silent-prefix` -> `resume-fork` Git & PF).
2. `--mode single` real Docker + FUSE (`run_single_agent` Git & PF, zero forced commit/publish).
3. Real interrupt (`wall_timeout`) + in-place `--resume` on `single` and `resume-fork`.
4. Cross-repo `swe-milestone-watch` read-only inspection via `/usr/bin/python3 -I`.
5. Host hygiene assertion: zero lingering `org.provenancefs.run-id` containers and zero
   `pf-state` mounts.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from pf_core.contracts import CONTAINER_BIN_DIR, PF_SHARED_DIR_ENV, STORE_DB_FILENAME
from pf_core.mount import is_user_allow_other_enabled
from pf_runner.compaction import _COMPACTION_SUMMARY_HEADER, _WORKSPACE_SNAPSHOT_HEADER
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    PF_STATE_DIRNAME,
    RECOVERY_TAX_FILENAME,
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
    load_run_config,
)
from pf_runner.fork_protocol import (
    FORK_MANIFEST_FILENAME,
    FORK_PREFIX_RUN_DIRNAME,
    FORK_WORKSPACE_DIRNAME,
    ForkArmRunResult,
    SilentPrefixResult,
    run_fork_arm,
    run_silent_prefix,
)
from pf_runner.host_provider import Provider
from pf_runner.single_agent import (
    FINAL_WORKSPACE_DIRNAME,
    SingleAgentResult,
    run_single_agent,
)
from pf_runner.single_prompts import FORK_CONTINUATION_HEADER, ORIGINAL_TASK_HEADER

REPO_ROOT = Path(__file__).resolve().parents[1]
FALLBACK_NATIVE_BIN_DIR = Path("/home/feiyang/codes/provenancefs/native/build")
REACT_LEAD_FORM_TASK = Path("/home/feiyang/codes/terminal-bench/tasks/react-lead-form")
SWE_WATCH_REPO = Path("/home/feiyang/codes/swe-milestone-watch")


def _resolve_native_bin_dir() -> Path:
    """Resolve static C11 binary directory cleanly in both worktrees and main repo."""
    required = ("pf", "pf-fsop", "pf-trace")
    local_dir = REPO_ROOT / "native" / "build"
    if all((local_dir / name).is_file() for name in required):
        return local_dir
    if all((FALLBACK_NATIVE_BIN_DIR / name).is_file() for name in required):
        return FALLBACK_NATIVE_BIN_DIR
    pytest.skip(f"C11 static binaries missing in both {local_dir} and {FALLBACK_NATIVE_BIN_DIR}")


def _has_real_docker_and_fuse() -> tuple[bool, str]:
    if not REACT_LEAD_FORM_TASK.is_dir():
        return False, f"read-only task missing: {REACT_LEAD_FORM_TASK}"
    if not (shutil.which("fusermount3") and Path("/dev/fuse").exists()):
        return False, "fusermount3 or /dev/fuse unavailable"
    if not is_user_allow_other_enabled():
        return False, "user_allow_other not enabled in /etc/fuse.conf"
    if not shutil.which("docker"):
        return False, "docker CLI missing"
    info = subprocess.run(["docker", "info"], capture_output=True, text=True, check=False)
    if info.returncode != 0:
        return False, f"docker daemon unavailable: {info.stderr.strip()}"
    return True, "ok"


_ENV_OK, _ENV_REASON = _has_real_docker_and_fuse()
pytestmark = [
    pytest.mark.real_stack,
    pytest.mark.skipif(not _ENV_OK, reason=f"real Docker + libfuse3 required: {_ENV_REASON}"),
]


def _mock_provider(*, model: str = "deepseek-v4.1-flash", tail_tokens: int = 0) -> Provider:
    return Provider(
        provider="opencode",
        endpoint="https://example.invalid/v1/chat/completions",
        api_key_env="DUMMY_API_KEY",
        model=model,
        protocol="chat_completions",
        context_window=64_000,
        max_output_tokens=4_096,
        token_fuse=10_000_000,
        compact_threshold_tokens=64_000,
        compact_tail_tokens=tail_tokens,
    )


def _tool_call(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def _chat_tools(
    observed: dict[str, Any],
    calls: list[dict[str, Any]],
    *,
    content: str = "",
    prompt_tokens: int = 160,
    completion_tokens: int = 40,
) -> dict[str, Any]:
    observed["http_status"] = 200
    observed["done"] = True
    observed["finish"] = "tool_calls"
    observed["usage"] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    return {"role": "assistant", "content": content, "tool_calls": calls}


def _chat_text(
    observed: dict[str, Any],
    text: str,
    *,
    prompt_tokens: int = 140,
    completion_tokens: int = 30,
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


def _five_section_summary(note: str) -> str:
    return (
        f"## 当前目标与子单\n- {note}\n\n"
        "## 已完成改动与产物\n- 新增 `src/note508_prefix_edit.txt` 并完成工作区环境检查\n\n"
        "## 已验证通过与失败项\n- 已核验 `/app` 与 `/app/node_modules` 挂载及工作区基础文件\n\n"
        "## 已排除的死胡同与约束\n- 禁止修改 `/app/src/data/lead_input.json`\n\n"
        "## 未决问题与下一步\n- 继续实现共享 `submitLead` 流水线并验证\n"
    )


def _extract_tool_results(messages: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for msg in messages:
        if msg.get("role") == "tool" and msg.get("tool_call_id"):
            raw = msg.get("content")
            if isinstance(raw, str):
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict):
                        out[str(msg["tool_call_id"])] = parsed
                except json.JSONDecodeError:
                    out[str(msg["tool_call_id"])] = {"raw": raw}
    return out


def _collect_trace_open_paths(trace_dir: Path) -> list[str]:
    open_paths: list[str] = []
    for trace_file in sorted(trace_dir.glob("*.jsonl")):
        for line in trace_file.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            ev = json.loads(line)
            if ev.get("kind") == "open":
                open_paths.append(str(ev.get("path", "")))
    return open_paths


def _list_pf_state_mounts() -> list[str]:
    mounts_text = Path("/proc/mounts").read_text(encoding="utf-8", errors="replace")
    return [line for line in mounts_text.splitlines() if "pf-state" in line]


def _list_provenancefs_containers() -> list[str]:
    proc = subprocess.run(
        [
            "docker",
            "ps",
            "-a",
            "--filter",
            "label=org.provenancefs.run-id",
            "--format",
            "{{.ID}} {{.Names}} {{.Status}}",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def _assert_host_hygiene(scope_label: str) -> None:
    containers = _list_provenancefs_containers()
    assert containers == [], f"[{scope_label}] lingering Docker containers: {containers}"
    mounts = _list_pf_state_mounts()
    assert mounts == [], f"[{scope_label}] lingering pf-state mounts: {mounts}"


def _find_root_owned_paths(root: Path) -> list[str]:
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        cur = Path(dirpath)
        for name in dirnames:
            p = cur / name
            if os.lstat(p).st_uid == 0:
                found.append(str(p.relative_to(root)))
        for name in filenames:
            p = cur / name
            if os.lstat(p).st_uid == 0:
                found.append(str(p.relative_to(root)))
    return found


def _inspect_with_swe_watch(trial_dir: Path, name: str, arm: str) -> dict[str, Any]:
    """Run `/home/feiyang/codes/swe-milestone-watch/probes.py` under isolated `/usr/bin/python3 -I`."""
    script = (
        "import dataclasses, json, sys\n"
        f"sys.path.insert(0, {str(SWE_WATCH_REPO)!r})\n"
        "import probes\n"
        f"target = {{'name': {name!r}, 'trial_dir': {str(trial_dir)!r}, 'arm': {arm!r}}}\n"
        "snapshot, alerts = probes.inspect_target(target, {})\n"
        "payload = {\n"
        "    'snapshot': snapshot,\n"
        "    'alerts': [dataclasses.asdict(a) for a in alerts],\n"
        "}\n"
        "print(json.dumps(payload, ensure_ascii=False))\n"
    )
    proc = subprocess.run(
        ["/usr/bin/python3", "-I", "-c", script],
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert proc.returncode == 0, f"swe-watch probe failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    return json.loads(proc.stdout)


@dataclass
class _TrackBArtifacts:
    ckpt_dir: Path
    prefix_res: SilentPrefixResult
    prefix_tool_results: dict[str, dict[str, Any]]
    pf_run_dir: Path
    pf_res: ForkArmRunResult
    pf_first_request_msgs: list[dict[str, Any]]
    pf_tool_results: dict[str, dict[str, Any]]
    git_run_dir: Path
    git_res: ForkArmRunResult
    git_first_request_msgs: list[dict[str, Any]]
    git_tool_results: dict[str, dict[str, Any]]


@dataclass
class _SingleAgentArtifacts:
    pf_run_dir: Path
    pf_res: SingleAgentResult
    pf_tool_results: dict[str, dict[str, Any]]
    pf_skip_prefixes_seen: tuple[str, ...]
    git_run_dir: Path
    git_res: SingleAgentResult
    git_tool_results: dict[str, dict[str, Any]]


@pytest.fixture(scope="module")
def native_bin_dir() -> Path:
    return _resolve_native_bin_dir()


@pytest.fixture(scope="module")
def btrfs_suite_root() -> Iterator[Path]:
    """Use Btrfs-backed host cache directory so `node_modules` FICLONE is O(1) fast."""
    base = Path.home() / ".cache" / "provenancefs-pytest"
    base.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="note508-real-docker-", dir=base))
    try:
        yield work
    finally:
        shutil.rmtree(work, ignore_errors=True)


@pytest.fixture(scope="module")
def track_b_artifacts(btrfs_suite_root: Path, native_bin_dir: Path) -> _TrackBArtifacts:
    """Run real `react-lead-form` Track B pipeline: `silent-prefix` -> `resume-fork` (PF & Git)."""
    tag = uuid.uuid4().hex[:6]
    ckpt_dir = btrfs_suite_root / f"ckpt-react-{tag}"
    provider = _mock_provider(tail_tokens=0)

    # 1. Real Docker `run_silent_prefix` (2 turns -> fork_checkpoint).
    prefix_turn = 0
    prefix_tool_results: dict[str, dict[str, Any]] = {}

    def _prefix_transport(_prov: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal prefix_turn
        parsed = json.loads(body)
        msgs = parsed["messages"]
        prefix_tool_results.update(_extract_tool_results(msgs))
        if "当前目标与进展" in str(msgs[0].get("content") or ""):
            return _chat_text(observed, _five_section_summary("react-lead-form silent prefix fork"))

        prefix_turn += 1
        if prefix_turn == 1:
            return _chat_tools(
                observed,
                [
                    _tool_call(
                        "sp_write",
                        "write_file",
                        {"path": "src/note508_prefix_edit.txt", "content": "PREFIX_EDIT_V1\n"},
                    )
                ],
                content="Write a marker file in /app/src during silent prefix.",
            )
        return _chat_tools(
            observed,
            [
                _tool_call(
                    "sp_probe",
                    "bash",
                    {
                        "command": (
                            'P="$PPID"; '
                            'printf "FS_APP=%s\\n" "$(stat -f -c "%T" /app)"; '
                            'printf "FS_NM=%s\\n" "$(stat -f -c "%T" /app/node_modules)"; '
                            'printf "MOUNT_NM=%s\\n" "$(grep " /app/node_modules " /proc/mounts | head -n 1)"; '
                            'printf "PID1_PF_ENV=%s\\n" "$(tr "\\0" "\\n" < /proc/1/environ | grep "^PF_" || echo NONE)"; '
                            'printf "BASH_PF_KEYS=%s\\n" "$(env | grep "^PF_" | cut -d= -f1 | sort | tr "\\n" "," || echo NONE)"; '
                            f'printf "PF_CLI=%s\\n" "$(test -e {CONTAINER_BIN_DIR}/pf && echo PRESENT || echo ABSENT)"; '
                            'printf "TRACE_CMD=%s\\n" "$(tr "\\0" " " < /proc/$P/cmdline 2>/dev/null || echo NO_CMDLINE)"; '
                            "cat /app/package.json >/dev/null && cat /app/node_modules/vite/package.json >/dev/null && echo READ_OK"
                        )
                    },
                )
            ],
            content="Inspect container mounts, env vars, and pf-trace skip-prefix.",
        )

    prefix_res = run_silent_prefix(
        task_dir=REACT_LEAD_FORM_TASK,
        checkpoint_dir=ckpt_dir,
        provider=provider,
        fork_at_turns=2,
        compact_tail_tokens=0,
        native_bin_dir=native_bin_dir,
        allow_other=True,
        host_user_fallback=False,
        run_id="TB4-R2-5.1-PF-001",
        transport=_prefix_transport,
        wait=lambda _s: None,
    )
    # Extract tool results from final prefix_state messages (turn 2 tool output arrived right before fork stop).
    prefix_tool_results.update(_extract_tool_results(prefix_res.prefix_state.get("messages") or []))
    _assert_host_hygiene("after silent-prefix")

    # 2. Real Docker `run_fork_arm(..., arm="pf", compact_tail_tokens=0)`.
    pf_run_dir = btrfs_suite_root / f"fork-pf-{tag}"
    pf_turn = 0
    pf_first_request_msgs: list[dict[str, Any]] = []
    pf_tool_results: dict[str, dict[str, Any]] = {}

    def _pf_fork_transport(_prov: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal pf_turn
        parsed = json.loads(body)
        msgs = parsed["messages"]
        pf_tool_results.update(_extract_tool_results(msgs))
        if not pf_first_request_msgs:
            pf_first_request_msgs.extend(msgs)
        pf_turn += 1
        if pf_turn == 1:
            return _chat_tools(
                observed,
                [
                    _tool_call("pf_status", "bash", {"command": "pf status"}),
                    _tool_call("pf_diff", "bash", {"command": "pf diff"}),
                    _tool_call("pf_at_base", "bash", {"command": "pf run --at-base -- ls package.json"}),
                ],
                content="Verify pf status, pf diff, and pf run --at-base inside post-fork PF container.",
            )
        if pf_turn == 2:
            return _chat_tools(
                observed,
                [
                    _tool_call(
                        "pf_probe",
                        "bash",
                        {
                            "command": (
                                'P="$PPID"; '
                                'printf "FS_APP=%s\\n" "$(stat -f -c "%T" /app)"; '
                                'printf "FS_NM=%s\\n" "$(stat -f -c "%T" /app/node_modules)"; '
                                'printf "TRACE_CMD=%s\\n" "$(tr "\\0" " " < /proc/$P/cmdline 2>/dev/null || echo NO_CMDLINE)"; '
                                "cat /app/package.json >/dev/null && cat /app/node_modules/vite/package.json >/dev/null && echo PF_READ_OK"
                            )
                        },
                    ),
                    _tool_call(
                        "pf_post_write",
                        "write_file",
                        {"path": "src/note508_post_fork_pf.txt", "content": "POST_FORK_PF_OK\n"},
                    ),
                ],
                content="Probe passthrough mount + skip-prefix and write post-fork PF marker.",
            )
        return _chat_text(observed, "PF post-fork acceptance checks complete.")

    pf_res = run_fork_arm(
        ckpt_dir,
        arm=Arm.PF,
        run_dir=pf_run_dir,
        provider=provider,
        compact_tail_tokens=0,
        native_bin_dir=native_bin_dir,
        host_user_fallback=False,
        skip_verifier=True,
        run_id="TB4-R2-5.1-PF-002",
        transport=_pf_fork_transport,
        wait=lambda _s: None,
    )
    pf_tool_results.update(_extract_tool_results(pf_res.session_state.get("messages") or []))
    _assert_host_hygiene("after resume-fork PF")

    # 3. Real Docker `run_fork_arm(..., arm="git", compact_tail_tokens=0)`.
    git_run_dir = btrfs_suite_root / f"fork-git-{tag}"
    git_turn = 0
    git_first_request_msgs: list[dict[str, Any]] = []
    git_tool_results: dict[str, dict[str, Any]] = {}

    def _git_fork_transport(_prov: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal git_turn
        parsed = json.loads(body)
        msgs = parsed["messages"]
        git_tool_results.update(_extract_tool_results(msgs))
        if not git_first_request_msgs:
            git_first_request_msgs.extend(msgs)
        git_turn += 1
        if git_turn == 1:
            return _chat_tools(
                observed,
                [
                    _tool_call("git_status", "bash", {"command": "git status -s && ls package.json"}),
                    _tool_call(
                        "git_post_write",
                        "write_file",
                        {"path": "src/note508_post_fork_git.txt", "content": "POST_FORK_GIT_OK\n"},
                    ),
                ],
                content="Check git status and write post-fork Git marker.",
            )
        return _chat_text(observed, "Git post-fork acceptance checks complete.")

    git_res = run_fork_arm(
        ckpt_dir,
        arm=Arm.GIT,
        run_dir=git_run_dir,
        provider=provider,
        compact_tail_tokens=0,
        native_bin_dir=native_bin_dir,
        host_user_fallback=False,
        skip_verifier=True,
        run_id="TB4-R2-5.1-Git-002",
        transport=_git_fork_transport,
        wait=lambda _s: None,
    )
    git_tool_results.update(_extract_tool_results(git_res.session_state.get("messages") or []))
    _assert_host_hygiene("after resume-fork Git")

    return _TrackBArtifacts(
        ckpt_dir=ckpt_dir,
        prefix_res=prefix_res,
        prefix_tool_results=prefix_tool_results,
        pf_run_dir=pf_run_dir,
        pf_res=pf_res,
        pf_first_request_msgs=pf_first_request_msgs,
        pf_tool_results=pf_tool_results,
        git_run_dir=git_run_dir,
        git_res=git_res,
        git_first_request_msgs=git_first_request_msgs,
        git_tool_results=git_tool_results,
    )


@pytest.fixture(scope="module")
def single_agent_artifacts(btrfs_suite_root: Path, native_bin_dir: Path) -> _SingleAgentArtifacts:
    """Run real `react-lead-form` `--mode single` on both PF and Git arms (zero forced commit/publish)."""
    tag = uuid.uuid4().hex[:6]
    provider = _mock_provider(tail_tokens=0)

    # 1. Single-agent PF arm.
    pf_run_dir = btrfs_suite_root / f"single-pf-{tag}"
    pf_turn = 0
    pf_tool_results: dict[str, dict[str, Any]] = {}
    pf_skip_prefixes: list[str] = []

    def _on_pf_ws_ready(ws: Any) -> None:
        base_ws = getattr(ws, "_inner", ws)
        prefixes = getattr(base_ws, "_trace_skip_prefixes", ())
        pf_skip_prefixes.extend(str(p) for p in prefixes)

    def _single_pf_transport(_prov: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal pf_turn
        parsed = json.loads(body)
        pf_tool_results.update(_extract_tool_results(parsed["messages"]))
        pf_turn += 1
        if pf_turn == 1:
            return _chat_tools(
                observed,
                [
                    _tool_call(
                        "spf_probe",
                        "bash",
                        {
                            "command": (
                                'P="$PPID"; '
                                'printf "FS_APP=%s\\n" "$(stat -f -c "%T" /app)"; '
                                'printf "FS_NM=%s\\n" "$(stat -f -c "%T" /app/node_modules)"; '
                                'printf "MOUNT_NM=%s\\n" "$(grep " /app/node_modules " /proc/mounts | head -n 1)"; '
                                f'printf "BOARD_BIN=%s\\n" "$(test -e {CONTAINER_BIN_DIR}/board && echo PRESENT || echo ABSENT)"; '
                                'printf "BOARD_ENV=%s\\n" "$(env | grep -E "^(PF_BOARD|BOARD)_" || echo NONE)"; '
                                'printf "TRACE_CMD=%s\\n" "$(tr "\\0" " " < /proc/$P/cmdline 2>/dev/null || echo NO_CMDLINE)"; '
                                "cat /app/package.json >/dev/null && cat /app/node_modules/vite/package.json >/dev/null && echo SPF_READ_OK"
                            )
                        },
                    ),
                    _tool_call(
                        "spf_write",
                        "write_file",
                        {
                            "path": "src/note508_single_live.txt",
                            "content": "SINGLE_PF_LIVE_UNPUBLISHED\n",
                        },
                    ),
                ],
                content="Probe PF single-agent container and write unpublished live edit.",
            )
        if pf_turn == 2:
            return _chat_tools(
                observed,
                [_tool_call("spf_at_base", "bash", {"command": "pf run --at-base -- ls package.json"})],
                content="Verify pf run --at-base works in single-agent PF container.",
            )
        return _chat_text(observed, "Single-agent PF done without pf publish.")

    pf_res = run_single_agent(
        REACT_LEAD_FORM_TASK,
        Arm.PF,
        pf_run_dir,
        run_id="TB4-R1-5.1-PF-001",
        provider=provider,
        native_bin_dir=native_bin_dir,
        host_user_fallback=False,
        skip_verifier=True,
        transport=_single_pf_transport,
        wait=lambda _s: None,
        on_workspace_ready=_on_pf_ws_ready,
    )
    _assert_host_hygiene("after single-agent PF")

    # 2. Single-agent Git arm.
    git_run_dir = btrfs_suite_root / f"single-git-{tag}"
    git_turn = 0
    git_tool_results: dict[str, dict[str, Any]] = {}

    def _single_git_transport(_prov: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal git_turn
        parsed = json.loads(body)
        git_tool_results.update(_extract_tool_results(parsed["messages"]))
        git_turn += 1
        if git_turn == 1:
            return _chat_tools(
                observed,
                [
                    _tool_call(
                        "sgit_probe",
                        "bash",
                        {
                            "command": (
                                f'printf "BOARD_BIN=%s\\n" "$(test -e {CONTAINER_BIN_DIR}/board && echo PRESENT || echo ABSENT)"; '
                                f'printf "PF_BIN=%s\\n" "$(test -e {CONTAINER_BIN_DIR}/pf && echo PRESENT || echo ABSENT)"; '
                                'printf "BOARD_ENV=%s\\n" "$(env | grep -E "^(PF_BOARD|BOARD)_" || echo NONE)"; '
                                "git status -s && ls package.json"
                            )
                        },
                    ),
                    _tool_call(
                        "sgit_write",
                        "write_file",
                        {
                            "path": "src/note508_single_live.txt",
                            "content": "SINGLE_GIT_LIVE_UNCOMMITTED\n",
                        },
                    ),
                ],
                content="Probe Git single-agent container and write uncommitted live edit.",
            )
        return _chat_text(observed, "Single-agent Git done without git commit.")

    git_res = run_single_agent(
        REACT_LEAD_FORM_TASK,
        Arm.GIT,
        git_run_dir,
        run_id="TB4-R1-5.1-Git-001",
        provider=provider,
        native_bin_dir=native_bin_dir,
        host_user_fallback=False,
        skip_verifier=True,
        transport=_single_git_transport,
        wait=lambda _s: None,
    )
    _assert_host_hygiene("after single-agent Git")

    return _SingleAgentArtifacts(
        pf_run_dir=pf_run_dir,
        pf_res=pf_res,
        pf_tool_results=pf_tool_results,
        pf_skip_prefixes_seen=tuple(pf_skip_prefixes),
        git_run_dir=git_run_dir,
        git_res=git_res,
        git_tool_results=git_tool_results,
    )


# ---------------------------------------------------------------------------
# 1. `react-lead-form` Track B full real Docker + FUSE pipeline
# ---------------------------------------------------------------------------


def test_real_docker_track_b_react_lead_form_silent_prefix_and_resume_fork(
    track_b_artifacts: _TrackBArtifacts,
) -> None:
    ckpt_dir = track_b_artifacts.ckpt_dir
    prefix_res = track_b_artifacts.prefix_res
    manifest = prefix_res.manifest

    # 1a. Verify silent-prefix container passthrough mount, pf-trace --skip-prefix, and zero PF leakage.
    probe = track_b_artifacts.prefix_tool_results.get("sp_probe")
    assert probe is not None, f"missing sp_probe tool result: {track_b_artifacts.prefix_tool_results}"
    assert probe.get("exit_code") == 0, probe
    probe_out = str(probe.get("output") or "")
    assert "fs_app=fuse" in probe_out.lower(), probe_out
    assert "fs_nm=fuse" not in probe_out.lower(), f"node_modules was NOT passthrough-mounted:\n{probe_out}"
    assert "/app/node_modules" in probe_out, probe_out
    assert "PID1_PF_ENV=NONE" in probe_out, f"PF_* env leaked in container PID 1 env:\n{probe_out}"
    assert PF_SHARED_DIR_ENV not in probe_out, probe_out
    for line in probe_out.splitlines():
        if line.startswith("BASH_PF_KEYS="):
            keys = {k for k in line.partition("=")[2].split(",") if k and k != "NONE"}
            unexpected = keys - {"PF_EXEC_TOKEN", "PF_TRACE_ACTIVE", "PF_ATTEMPT_ID"}
            assert unexpected == set(), f"unexpected PF_* env keys in silent-prefix bash: {unexpected}"
    assert "PF_CLI=ABSENT" in probe_out, probe_out
    assert "--skip-prefix" in probe_out and "/app/node_modules" in probe_out, (
        f"pf-trace missing --skip-prefix /app/node_modules:\n{probe_out}"
    )
    assert "READ_OK" in probe_out, probe_out

    # Verify `_prefix_run/pf-trace/*.jsonl` skipped `/app/node_modules` open events while capturing `/app/package.json`.
    prefix_trace_dir = ckpt_dir / FORK_PREFIX_RUN_DIRNAME / "pf-trace"
    prefix_opens = _collect_trace_open_paths(prefix_trace_dir)
    assert "/app/package.json" in prefix_opens, f"expected /app/package.json in pf-trace opens: {prefix_opens[:20]}"
    nm_opens = [p for p in prefix_opens if p == "/app/node_modules" or p.startswith("/app/node_modules/")]
    assert nm_opens == [], f"pf-trace leaked /app/node_modules open events: {nm_opens[:10]}"

    # Verify `_audit_zero_pf_leakage()` recorded in manifest.
    assert manifest.zero_pf_leakage_verified is True, manifest.zero_pf_leakage
    assert manifest.zero_pf_leakage.get("pf_env_in_container") == [], manifest.zero_pf_leakage
    assert manifest.zero_pf_leakage.get("pf_cli_in_container") is False, manifest.zero_pf_leakage
    assert manifest.zero_pf_leakage.get("pf_cli_in_bin") is False, manifest.zero_pf_leakage
    assert manifest.zero_pf_leakage.get("pf_context_references") == 0, manifest.zero_pf_leakage

    # 1b. Verify silent-prefix checkpoint layout & metadata.
    assert (ckpt_dir / RUN_CONFIG_FILENAME).is_file()
    ckpt_cfg = load_run_config(ckpt_dir)
    assert ckpt_cfg is not None
    for field_name in RUN_CONFIG_WP6_FIELDS:
        assert field_name in ckpt_cfg, f"missing WP-6 field {field_name!r} in silent-prefix run_config.json"
    assert ckpt_cfg["mode"] == str(RunMode.SILENT_PREFIX)

    assert (ckpt_dir / RUN_STATE_FILENAME).is_file()
    ckpt_rs = json.loads((ckpt_dir / RUN_STATE_FILENAME).read_text(encoding="utf-8"))
    assert ckpt_rs["mode"] == str(RunMode.SILENT_PREFIX)
    assert ckpt_rs["status"] == str(RunStatus.COMPLETED)

    assert (ckpt_dir / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME).is_file()
    assert (ckpt_dir / FORK_PREFIX_RUN_DIRNAME).is_dir()
    assert (ckpt_dir / FORK_PREFIX_RUN_DIRNAME / PF_STATE_DIRNAME / STORE_DB_FILENAME).is_file()
    assert (ckpt_dir / FORK_MANIFEST_FILENAME).is_file()
    assert manifest.completed_before_fork is False
    assert manifest.stop_reason == "fork_checkpoint"
    assert manifest.actual_turns == 2
    assert manifest.task_slug == "react-lead-form"

    # Pure `<checkpoint_dir>/workspace/`: contains live edit & package.json, ZERO runner/runtime files.
    ckpt_ws = ckpt_dir / FORK_WORKSPACE_DIRNAME
    assert (ckpt_ws / "package.json").is_file()
    assert (ckpt_ws / "node_modules" / "vite" / "package.json").is_file()
    assert (ckpt_ws / "src" / "note508_prefix_edit.txt").read_text(encoding="utf-8") == "PREFIX_EDIT_V1\n"
    for forbidden in (RUN_CONFIG_FILENAME, RUN_STATE_FILENAME, FORK_PREFIX_RUN_DIRNAME, ".git"):
        assert not (ckpt_ws / forbidden).exists(), f"unexpected {forbidden} inside pure checkpoint workspace"
    assert _find_root_owned_paths(ckpt_dir) == []

    # 1c. Verify `resume-fork` Git & PF arm symmetry and real PF CLI execution inside container.
    pf_res = track_b_artifacts.pf_res
    git_res = track_b_artifacts.git_res
    assert pf_res.run_state.status == RunStatus.COMPLETED
    assert git_res.run_state.status == RunStatus.COMPLETED

    # Byte-for-byte starting workspace symmetry (including passthrough `node_modules/`!).
    assert pf_res.starting_workspace_sha256 == manifest.workspace_tree_sha256
    assert git_res.starting_workspace_sha256 == manifest.workspace_tree_sha256
    assert pf_res.starting_workspace_sha256 == git_res.starting_workspace_sha256

    # Real `pf status`, `pf diff`, and `pf run --at-base -- ls package.json` inside PF post-fork container!
    for key in ("pf_status", "pf_diff", "pf_at_base", "pf_probe"):
        res_obj = track_b_artifacts.pf_tool_results.get(key)
        assert res_obj is not None, f"missing {key} tool result"
        assert res_obj.get("exit_code") == 0, f"{key} failed: {res_obj}"
        assert "RuntimeError" not in str(res_obj.get("output") or ""), f"{key} hit RuntimeError: {res_obj}"

    assert "package.json" in str(track_b_artifacts.pf_tool_results["pf_at_base"].get("output") or "")
    assert "note508_prefix_edit.txt" in str(track_b_artifacts.pf_tool_results["pf_status"].get("output") or "")
    assert "PREFIX_EDIT_V1" in str(track_b_artifacts.pf_tool_results["pf_diff"].get("output") or "")

    # Verify passthrough mount & `--skip-prefix` inside post-fork PF container as well!
    pf_probe_out = str(track_b_artifacts.pf_tool_results["pf_probe"].get("output") or "")
    assert "fs_app=fuse" in pf_probe_out.lower(), pf_probe_out
    assert "fs_nm=fuse" not in pf_probe_out.lower(), pf_probe_out
    assert "--skip-prefix" in pf_probe_out and "/app/node_modules" in pf_probe_out, pf_probe_out
    assert "PF_READ_OK" in pf_probe_out, pf_probe_out
    pf_fork_opens = _collect_trace_open_paths(track_b_artifacts.pf_run_dir / WORKERS_DIRNAME / "w1" / "pf-trace")
    assert "/app/package.json" in pf_fork_opens
    assert [p for p in pf_fork_opens if p == "/app/node_modules" or p.startswith("/app/node_modules/")] == []

    # Verify post-fork initial messages (exact 4-block structure, zero raw_tail, symmetric across Git & PF!).
    for arm_name, initial_msgs, first_req in (
        ("pf", pf_res.initial_messages, track_b_artifacts.pf_first_request_msgs),
        ("git", git_res.initial_messages, track_b_artifacts.git_first_request_msgs),
    ):
        assert len(initial_msgs) == 2, f"{arm_name} expected zero raw_tail (2 msgs), got {len(initial_msgs)}"
        assert len(first_req) == 2, f"{arm_name} first LLM request expected 2 msgs, got {len(first_req)}"
        user_msg = str(first_req[1].get("content") or "")
        i_cont = user_msg.index(FORK_CONTINUATION_HEADER)
        i_orig = user_msg.index(ORIGINAL_TASK_HEADER)
        i_sum = user_msg.index(_COMPACTION_SUMMARY_HEADER)
        i_snap = user_msg.index(_WORKSPACE_SNAPSHOT_HEADER)
        assert i_cont < i_orig < i_sum < i_snap, f"{arm_name} handoff headers out of order"
        # Full `react-lead-form` instruction & deliverables anchored in `[Original Task Requirements]`.
        assert "submitLead" in user_msg
        assert "/app/src/spec/lead_schema.json" in user_msg
        assert "npm run submit" in user_msg
        assert "/app/package.json" in user_msg

    pf_user = str(track_b_artifacts.pf_first_request_msgs[1]["content"])
    git_user = str(track_b_artifacts.git_first_request_msgs[1]["content"])
    pf_pre, _, pf_snap = pf_user.partition(_WORKSPACE_SNAPSHOT_HEADER)
    git_pre, _, git_snap = git_user.partition(_WORKSPACE_SNAPSHOT_HEADER)
    assert pf_pre == git_pre, "Post-fork prompt prefix must be byte-for-byte identical between PF and Git"
    assert "### pf status" in pf_snap, pf_snap
    assert "### git status -s" in git_snap, git_snap

    # Verify `run_config.json`, `run_state.json`, `recovery_tax.json`, `summary.json`, and final exports.
    for arm_val, run_dir, post_file, post_content in (
        (Arm.PF, track_b_artifacts.pf_run_dir, "src/note508_post_fork_pf.txt", "POST_FORK_PF_OK\n"),
        (Arm.GIT, track_b_artifacts.git_run_dir, "src/note508_post_fork_git.txt", "POST_FORK_GIT_OK\n"),
    ):
        cfg = load_run_config(run_dir)
        assert cfg is not None
        for field_name in RUN_CONFIG_WP6_FIELDS:
            assert field_name in cfg, f"missing {field_name!r} in {arm_val} resume-fork run_config.json"
        assert cfg["mode"] == str(RunMode.RESUME_FORK)
        assert cfg["arm"] == str(arm_val)

        rs = json.loads((run_dir / RUN_STATE_FILENAME).read_text(encoding="utf-8"))
        assert rs["mode"] == str(RunMode.RESUME_FORK)
        assert rs["status"] == str(RunStatus.COMPLETED)

        rtax = json.loads((run_dir / RECOVERY_TAX_FILENAME).read_text(encoding="utf-8"))
        assert rtax["checkpoint_id"] == manifest.checkpoint_id
        assert rtax["fork_checkpoint_sha256"] == manifest.workspace_tree_sha256

        summary = json.loads((run_dir / SUMMARY_FILENAME).read_text(encoding="utf-8"))
        assert summary["mode"] == str(RunMode.RESUME_FORK)
        assert summary["status"] == str(RunStatus.COMPLETED)

        assert (run_dir / FINAL_WORKSPACE_DIRNAME / post_file).read_text(encoding="utf-8") == post_content
        assert (
            run_dir / FINAL_WORKSPACE_DIRNAME / "src" / "note508_prefix_edit.txt"
        ).read_text(encoding="utf-8") == "PREFIX_EDIT_V1\n"
        assert _find_root_owned_paths(run_dir) == []


# ---------------------------------------------------------------------------
# 2. `react-lead-form` `--mode single` real Docker + FUSE (Git & PF)
# ---------------------------------------------------------------------------


def test_real_docker_single_agent_react_lead_form_git_and_pf(
    single_agent_artifacts: _SingleAgentArtifacts,
) -> None:
    pf_run_dir = single_agent_artifacts.pf_run_dir
    git_run_dir = single_agent_artifacts.git_run_dir
    pf_res = single_agent_artifacts.pf_res
    git_res = single_agent_artifacts.git_res

    assert pf_res.run_state.status == RunStatus.COMPLETED
    assert git_res.run_state.status == RunStatus.COMPLETED

    # Zero `board.sqlite3` on host and zero `board` binary/env inside BOTH containers.
    assert not (pf_run_dir / BOARD_DB_FILENAME).exists()
    assert not (git_run_dir / BOARD_DB_FILENAME).exists()

    spf_probe = single_agent_artifacts.pf_tool_results.get("spf_probe")
    assert spf_probe is not None and spf_probe.get("exit_code") == 0, spf_probe
    spf_out = str(spf_probe.get("output") or "")
    assert "BOARD_BIN=ABSENT" in spf_out, spf_out
    assert "BOARD_ENV=NONE" in spf_out, spf_out
    assert "fs_app=fuse" in spf_out.lower(), spf_out
    assert "fs_nm=fuse" not in spf_out.lower(), f"node_modules NOT passthrough-mounted in single PF:\n{spf_out}"
    assert "/app/node_modules" in spf_out, spf_out
    assert "--skip-prefix" in spf_out and "/app/node_modules" in spf_out, spf_out
    assert "SPF_READ_OK" in spf_out, spf_out
    assert "/app/node_modules" in single_agent_artifacts.pf_skip_prefixes_seen

    spf_opens = _collect_trace_open_paths(pf_run_dir / WORKERS_DIRNAME / "w1" / "pf-trace")
    assert "/app/package.json" in spf_opens
    assert [p for p in spf_opens if p == "/app/node_modules" or p.startswith("/app/node_modules/")] == []

    # Real `pf run --at-base -- ls package.json` in single-agent PF container: exit 0 & NO RuntimeError!
    spf_at_base = single_agent_artifacts.pf_tool_results.get("spf_at_base")
    assert spf_at_base is not None and spf_at_base.get("exit_code") == 0, spf_at_base
    spf_ab_out = str(spf_at_base.get("output") or "")
    assert "package.json" in spf_ab_out, spf_ab_out
    assert "RuntimeError" not in spf_ab_out, spf_ab_out

    sgit_probe = single_agent_artifacts.git_tool_results.get("sgit_probe")
    assert sgit_probe is not None and sgit_probe.get("exit_code") == 0, sgit_probe
    sgit_out = str(sgit_probe.get("output") or "")
    assert "BOARD_BIN=ABSENT" in sgit_out, sgit_out
    assert "PF_BIN=ABSENT" in sgit_out, sgit_out
    assert "BOARD_ENV=NONE" in sgit_out, sgit_out
    assert "package.json" in sgit_out, sgit_out

    # Both arms exported their live edit into `<run_dir>/final-workspace/` WITHOUT `git commit` or `pf publish`!
    assert (
        pf_run_dir / FINAL_WORKSPACE_DIRNAME / "src" / "note508_single_live.txt"
    ).read_text(encoding="utf-8") == "SINGLE_PF_LIVE_UNPUBLISHED\n"
    assert (
        git_run_dir / FINAL_WORKSPACE_DIRNAME / "src" / "note508_single_live.txt"
    ).read_text(encoding="utf-8") == "SINGLE_GIT_LIVE_UNCOMMITTED\n"

    # Verify `run_config.json` (`mode="single"`), `run_state.json`, and `summary.json` for BOTH arms.
    for arm_val, run_dir in ((Arm.PF, pf_run_dir), (Arm.GIT, git_run_dir)):
        cfg = load_run_config(run_dir)
        assert cfg is not None
        for field_name in RUN_CONFIG_WP6_FIELDS:
            assert field_name in cfg, f"missing {field_name!r} in single {arm_val} run_config.json"
        assert cfg["mode"] == str(RunMode.SINGLE)
        assert cfg["arm"] == str(arm_val)
        assert cfg["workers_count"] == 1

        rs = json.loads((run_dir / RUN_STATE_FILENAME).read_text(encoding="utf-8"))
        assert rs["mode"] == str(RunMode.SINGLE)
        assert rs["status"] == str(RunStatus.COMPLETED)

        summary = json.loads((run_dir / SUMMARY_FILENAME).read_text(encoding="utf-8"))
        assert summary["mode"] == str(RunMode.SINGLE)
        assert summary["status"] == str(RunStatus.COMPLETED)
        assert _find_root_owned_paths(run_dir) == []


# ---------------------------------------------------------------------------
# 3. Real interrupt (`wall_timeout`) + `--resume` on `single` & `resume-fork`
# ---------------------------------------------------------------------------


def test_real_docker_interrupt_and_resume_single_and_resume_fork(
    btrfs_suite_root: Path,
    native_bin_dir: Path,
    track_b_artifacts: _TrackBArtifacts,
) -> None:
    tag = uuid.uuid4().hex[:6]
    provider = _mock_provider(tail_tokens=0)

    # --- 3a. `--mode single` (real Docker PF on react-lead-form): wall_timeout -> in-place resume ---
    single_dir = btrfs_suite_root / f"resume-single-pf-{tag}"
    seg1_calls = 0

    def _single_seg1_transport(_prov: Provider, _sid: str, _body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal seg1_calls
        seg1_calls += 1
        if seg1_calls == 1:
            return _chat_tools(
                observed,
                [
                    _tool_call(
                        "s_pre",
                        "write_file",
                        {"path": "src/single_before_timeout.txt", "content": "SINGLE_BEFORE_TIMEOUT\n"},
                    )
                ],
                content="Write pre-timeout file in single-agent container.",
            )
        # Exceed small wall_timeout_sec=1.5 so host_loop pauses cleanly at wall_timeout before queued tool runs.
        time.sleep(1.7)
        return _chat_tools(
            observed,
            [_tool_call("s_read_pre", "read_file", {"path": "src/single_before_timeout.txt"})],
            content="Read pre-timeout file.",
        )

    s_res1 = run_single_agent(
        REACT_LEAD_FORM_TASK,
        Arm.PF,
        single_dir,
        run_id="TB4-R1-5.2-PF-001",
        provider=provider,
        native_bin_dir=native_bin_dir,
        host_user_fallback=False,
        wall_timeout_sec=1.5,
        skip_verifier=True,
        transport=_single_seg1_transport,
        wait=lambda _s: None,
    )
    assert s_res1.run_state.status == RunStatus.CAP_REACHED
    assert s_res1.run_state.pause_reason == PauseReason.WALL_TIMEOUT
    assert (single_dir / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME).is_file()
    _assert_host_hygiene("after single wall_timeout pause")

    s_seg2_calls = 0
    s_seg2_tools: dict[str, dict[str, Any]] = {}

    def _single_seg2_transport(_prov: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal s_seg2_calls
        parsed = json.loads(body)
        s_seg2_tools.update(_extract_tool_results(parsed["messages"]))
        s_seg2_calls += 1
        if s_seg2_calls == 1:
            return _chat_tools(
                observed,
                [
                    _tool_call(
                        "s_post",
                        "write_file",
                        {"path": "src/single_after_resume.txt", "content": "SINGLE_AFTER_RESUME\n"},
                    )
                ],
                content="Write post-resume file.",
            )
        return _chat_text(observed, "Single-agent resumed and completed cleanly.")

    s_res2 = run_single_agent(
        REACT_LEAD_FORM_TASK,
        Arm.PF,
        single_dir,
        run_id="TB4-R1-5.2-PF-001",
        provider=provider,
        native_bin_dir=native_bin_dir,
        host_user_fallback=False,
        wall_timeout_sec=60.0,
        resume=True,
        acknowledge_uncertain=True,
        skip_verifier=True,
        transport=_single_seg2_transport,
        wait=lambda _s: None,
    )
    assert s_res2.run_state.status == RunStatus.COMPLETED
    assert "SINGLE_BEFORE_TIMEOUT" in str(s_seg2_tools.get("s_read_pre", {}))
    assert (
        single_dir / FINAL_WORKSPACE_DIRNAME / "src" / "single_before_timeout.txt"
    ).read_text(encoding="utf-8") == "SINGLE_BEFORE_TIMEOUT\n"
    assert (
        single_dir / FINAL_WORKSPACE_DIRNAME / "src" / "single_after_resume.txt"
    ).read_text(encoding="utf-8") == "SINGLE_AFTER_RESUME\n"
    with sqlite3.connect(single_dir / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME) as con:
        receipt_count = int(con.execute("SELECT COUNT(*) FROM receipts").fetchone()[0])
        assert receipt_count >= 3
    _assert_host_hygiene("after single resume completion")

    # --- 3b. `--mode resume-fork` (real Docker PF from Track B checkpoint): wall_timeout -> in-place resume ---
    fork_resume_dir = btrfs_suite_root / f"resume-fork-pf-{tag}"
    f_seg1_calls = 0

    def _fork_seg1_transport(_prov: Provider, _sid: str, _body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal f_seg1_calls
        f_seg1_calls += 1
        if f_seg1_calls == 1:
            return _chat_tools(
                observed,
                [
                    _tool_call(
                        "f_pre",
                        "write_file",
                        {"path": "src/fork_before_timeout.txt", "content": "FORK_BEFORE_TIMEOUT\n"},
                    )
                ],
                content="Write pre-timeout file in resume-fork container.",
            )
        time.sleep(1.7)
        return _chat_tools(
            observed,
            [_tool_call("f_read_pre", "read_file", {"path": "src/fork_before_timeout.txt"})],
            content="Read pre-timeout file in resume-fork container.",
        )

    f_res1 = run_fork_arm(
        track_b_artifacts.ckpt_dir,
        arm=Arm.PF,
        run_dir=fork_resume_dir,
        provider=provider,
        compact_tail_tokens=0,
        native_bin_dir=native_bin_dir,
        host_user_fallback=False,
        wall_timeout_sec=1.5,
        skip_verifier=True,
        run_id="TB4-R2-5.2-PF-001",
        transport=_fork_seg1_transport,
        wait=lambda _s: None,
    )
    assert f_res1.run_state.status == RunStatus.CAP_REACHED
    assert f_res1.run_state.pause_reason == PauseReason.WALL_TIMEOUT
    assert (fork_resume_dir / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME).is_file()
    _assert_host_hygiene("after resume-fork wall_timeout pause")

    f_seg2_calls = 0
    f_seg2_tools: dict[str, dict[str, Any]] = {}

    def _fork_seg2_transport(_prov: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal f_seg2_calls
        parsed = json.loads(body)
        f_seg2_tools.update(_extract_tool_results(parsed["messages"]))
        f_seg2_calls += 1
        if f_seg2_calls == 1:
            return _chat_tools(
                observed,
                [
                    _tool_call(
                        "f_post",
                        "write_file",
                        {"path": "src/fork_after_resume.txt", "content": "FORK_AFTER_RESUME\n"},
                    )
                ],
                content="Write post-resume file in resume-fork container.",
            )
        return _chat_text(observed, "Resume-fork arm resumed and completed cleanly.")

    f_res2 = run_fork_arm(
        track_b_artifacts.ckpt_dir,
        arm=Arm.PF,
        run_dir=fork_resume_dir,
        provider=provider,
        compact_tail_tokens=0,
        native_bin_dir=native_bin_dir,
        host_user_fallback=False,
        wall_timeout_sec=60.0,
        resume=True,
        acknowledge_uncertain=True,
        skip_verifier=True,
        run_id="TB4-R2-5.2-PF-001",
        transport=_fork_seg2_transport,
        wait=lambda _s: None,
    )
    assert f_res2.run_state.status == RunStatus.COMPLETED
    assert "FORK_BEFORE_TIMEOUT" in str(f_seg2_tools.get("f_read_pre", {}))
    assert (
        fork_resume_dir / FINAL_WORKSPACE_DIRNAME / "src" / "note508_prefix_edit.txt"
    ).read_text(encoding="utf-8") == "PREFIX_EDIT_V1\n"
    assert (
        fork_resume_dir / FINAL_WORKSPACE_DIRNAME / "src" / "fork_before_timeout.txt"
    ).read_text(encoding="utf-8") == "FORK_BEFORE_TIMEOUT\n"
    assert (
        fork_resume_dir / FINAL_WORKSPACE_DIRNAME / "src" / "fork_after_resume.txt"
    ).read_text(encoding="utf-8") == "FORK_AFTER_RESUME\n"
    with sqlite3.connect(fork_resume_dir / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME) as con:
        receipt_count = int(con.execute("SELECT COUNT(*) FROM receipts").fetchone()[0])
        assert receipt_count >= 3
    _assert_host_hygiene("after resume-fork resume completion")


# ---------------------------------------------------------------------------
# 4. Cross-repo `swe-milestone-watch` read-only inspection
# ---------------------------------------------------------------------------


def test_cross_repo_swe_watch_probes_zero_schema_drift_and_zero_false_alerts(
    track_b_artifacts: _TrackBArtifacts,
    single_agent_artifacts: _SingleAgentArtifacts,
) -> None:
    if not (SWE_WATCH_REPO / "probes.py").is_file():
        pytest.skip(f"swe-milestone-watch missing at {SWE_WATCH_REPO}")

    cases: list[tuple[str, Path, str, str]] = [
        ("TB4-R1-5.1-PF-001", single_agent_artifacts.pf_run_dir, "pf", "single"),
        ("TB4-R1-5.1-Git-001", single_agent_artifacts.git_run_dir, "git", "single"),
        ("TB4-R2-N508-PREFIX-001", track_b_artifacts.ckpt_dir, "pf", "silent-prefix"),
        ("TB4-R2-N508-PF-001", track_b_artifacts.pf_run_dir, "pf", "resume-fork"),
        ("TB4-R2-N508-Git-001", track_b_artifacts.git_run_dir, "git", "resume-fork"),
    ]

    for target_name, trial_dir, arm, expected_mode in cases:
        result = _inspect_with_swe_watch(trial_dir, target_name, arm)
        snap = result["snapshot"]
        alerts = result["alerts"]

        assert snap["layout"] == "tb4", (target_name, snap)
        assert snap["mode"] == expected_mode, (target_name, snap)
        assert snap["board_expected"] is False, (target_name, snap)
        assert snap["run_status"] == "completed", (target_name, snap)
        assert snap["task_slug"] == "react-lead-form", (target_name, snap)

        schema_drifts = [a for a in alerts if a.get("event_type") == "schema_drift"]
        assert schema_drifts == [], f"[{target_name}] unexpected schema_drift: {schema_drifts}"

        non_complete_alerts = [a for a in alerts if a.get("event_type") != "trial_complete"]
        assert non_complete_alerts == [], f"[{target_name}] unexpected false alerts: {non_complete_alerts}"

        complete_alerts = [a for a in alerts if a.get("event_type") == "trial_complete"]
        assert len(complete_alerts) == 1, f"[{target_name}] expected exactly 1 trial_complete alert: {alerts}"
        assert complete_alerts[0]["severity"] == "info"
        assert not complete_alerts[0]["metrics"].get("summary_missing"), complete_alerts[0]

        if expected_mode == "silent-prefix":
            assert snap.get("manifest"), f"[{target_name}] missing manifest in watch snapshot"
        elif expected_mode == "resume-fork":
            assert snap.get("recovery_tax"), f"[{target_name}] missing recovery_tax in watch snapshot"


# ---------------------------------------------------------------------------
# 5. Host hygiene assertion
# ---------------------------------------------------------------------------


def test_host_hygiene_zero_lingering_containers_and_fuse_mounts(
    track_b_artifacts: _TrackBArtifacts,
    single_agent_artifacts: _SingleAgentArtifacts,
) -> None:
    _ = track_b_artifacts, single_agent_artifacts
    _assert_host_hygiene("final suite hygiene check")
