"""TB4-R3-2.7 Stage 2 acceptance suite: four-group real-runtime E2E, fault injection,
static C11 Python-less verification, and cross-repo watch contract parity.

Zero paid LLM calls: drives all four comparison groups (`N=1 Git`, `N=1 PF`,
`N=3 Git`, `N=3 PF`) with a deterministic scripted transport inside real Docker
containers (`swe-milestone-preflight/busybox:1.37.0`), real `libfuse3` FUSE mounts,
real `pf-trace` (`ptrace`), real Git worktrees + `GitRpcServer`, real C11 static
`pf`/`board`/`pf-fsop`/`pf-trace` binaries, and real read-only `swe-milestone-watch`
probes.

When `TB4_R3_2_7_ARCHIVE_DIR` is set in the environment, persists structured
acceptance artifacts (four-group exports, first-round and recovery model inputs,
fault-injection records, static C11 & watch audit outputs) into that directory.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pf_core.contracts import STORE_DB_FILENAME
from pf_plugins.harbor.adapter import HarborAdapter
from pf_plugins.harbor.docker import ImageRuntimeInfo
from pf_plugins.harbor.results import VerificationResult
from pf_runner.board import FreeCollabBoardService
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    DEFAULT_COMPACT_TAIL_TOKENS,
    PF_STATE_DIRNAME,
    RUN_CONFIG_FILENAME,
    RUN_STATE_FILENAME,
    RUNNER_REQUIRED_TABLES,
    SESSION_DB_FILENAME,
    SUMMARY_FILENAME,
    VERIFIER_DIRNAME,
    WORKERS_DIRNAME,
    Arm,
    MemberLogicalState,
    PauseReason,
    RunMode,
    RunStatus,
    WorkerStatus,
)
from pf_runner.host_provider import GoUsageLimitError, Provider
from pf_runner.ledger import (
    compute_workspace_manifest_digest,
    resolve_attempt_model_inputs,
)
from pf_runner.orchestrator import MultiWorkerOrchestrator, RunConfig
from pf_runner.single_agent import (
    FINAL_WORKSPACE_DIRNAME,
    SingleAgentConfig,
    _SingleAgentRunner,
)
from pf_runner.trunk_gate import diff_workspace_manifests

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_BUILD_DIR = REPO_ROOT / "native" / "build"
WATCH_REPO = REPO_ROOT.parent / "swe-milestone-watch"
TERMINAL_BENCH_REPO = REPO_ROOT.parent / "terminal-bench"
MULTI_STEP_SWE_REPO = REPO_ROOT.parent / "Multi-step-SWE"
PYTHONLESS_IMAGE = "swe-milestone-preflight/busybox:1.37.0"

_BANNED_HEURISTIC_KEYS = frozenset(
    {
        "conflict_resolution_turns",
        "repeated_builds_or_sims",
        "stale_triggered_reruns",
        "integration_stale_detections",
        "passive_causal_hits_within_3_turns",
        "passive_causal_hit_rate",
        "post_compaction_rereads",
        "post_compaction_repeats",
        "adopted",
        "notice_adopted",
        "effective_query",
        "causal_attribution",
        "agent_intent",
        "inferred_intent",
    }
)

_BANNED_OLD_PROMPT_TERMS = (
    "board post",
    "board claim",
    "board done",
    "board release",
    "[INTEGRATION]",
    "claim-board",
)


def _archive_root() -> Path | None:
    raw = os.environ.get("TB4_R3_2_7_ARCHIVE_DIR", "").strip()
    if not raw:
        return None
    p = Path(raw).expanduser().resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def _write_archive_json(relpath: str, payload: Any) -> None:
    root = _archive_root()
    if root is None:
        return
    dst = root / relpath
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def _copy_archive_tree(src: Path, relpath: str) -> None:
    root = _archive_root()
    if root is None or not src.is_dir():
        return
    dst = root / relpath
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst, symlinks=True)


def _has_docker_image(image: str) -> bool:
    if shutil.which("docker") is None:
        return False
    proc = subprocess.run(["docker", "image", "inspect", image], capture_output=True, check=False)
    return proc.returncode == 0


def _has_fuse_support() -> bool:
    if shutil.which("fusermount3") is None or not Path("/dev/fuse").exists():
        return False
    fuse_conf = Path("/etc/fuse.conf")
    if fuse_conf.is_file():
        return any(
            line.strip() == "user_allow_other"
            for line in fuse_conf.read_text(encoding="utf-8", errors="ignore").splitlines()
        )
    return False


def _has_native_binaries() -> bool:
    return all((NATIVE_BUILD_DIR / name).is_file() for name in ("pf", "board", "pf-fsop", "pf-trace"))


def _load_swe_watch_modules() -> tuple[Any, Any, Any]:
    assert WATCH_REPO.is_dir(), f"swe-milestone-watch repo missing at {WATCH_REPO}"
    watch_str = str(WATCH_REPO)
    added = False
    if watch_str not in sys.path:
        sys.path.insert(0, watch_str)
        added = True
    saved = {k: sys.modules.get(k) for k in ("contracts", "probes", "swe_watch", "wake")}
    try:
        for k in ("swe_watch", "probes", "wake", "contracts"):
            sys.modules.pop(k, None)

        def _load(name: str, path: Path) -> Any:
            spec = importlib.util.spec_from_file_location(name, path)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
            return mod

        c_mod = _load("contracts", WATCH_REPO / "contracts.py")
        p_mod = _load("probes", WATCH_REPO / "probes.py")
        _load("wake", WATCH_REPO / "wake.py")
        w_mod = _load("swe_watch", WATCH_REPO / "swe_watch.py")
        return c_mod, p_mod, w_mod
    finally:
        for k, old in saved.items():
            if old is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = old
        if added:
            with contextlib.suppress(ValueError):
                sys.path.remove(watch_str)


def _walk_keys(obj: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            found.add(str(k))
            found.update(_walk_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            found.update(_walk_keys(item))
    return found


def _assert_wal_truncated(db_path: Path) -> None:
    assert db_path.is_file(), f"Missing SQLite DB: {db_path}"
    wal = Path(f"{db_path}-wal")
    if wal.exists():
        assert wal.stat().st_size == 0, f"WAL not truncated for {db_path}: {wal.stat().st_size} bytes"


def _assert_zero_orphan_containers_and_mounts(run_id: str, run_dir: Path) -> None:
    ps = subprocess.run(
        ["docker", "ps", "-a", "--filter", f"label=org.provenancefs.run-id={run_id}", "--format", "{{.Names}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ps.stdout.strip() == "", f"Residual containers for {run_id}: {ps.stdout}"
    mounts_txt = Path("/proc/mounts").read_text(encoding="utf-8", errors="ignore")
    assert str(run_dir) not in mounts_txt, f"Residual FUSE mount found under {run_dir}"


def _make_dummy_spec(tmp_path: Path, slug: str) -> Any:
    task_dir = tmp_path / f"task-spec-{slug}"
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "task.toml").write_text('version = "1.0"\n', encoding="utf-8")
    instr = task_dir / "instruction.md"
    instr.write_text(
        "Update module_a.txt to A_V1, module_b.txt to B_V2_FIXED, and module_c.txt to C_V1.\n"
        "Verify the final workspace state matches the requirements.\n",
        encoding="utf-8",
    )
    return SimpleNamespace(
        task_dir=task_dir,
        slug=slug,
        instruction_path=instr,
        instruction_text=instr.read_text(encoding="utf-8"),
        workdir="/app",
        artifacts=(),
        environment=SimpleNamespace(env={}, cpus=1, memory_mb=512, storage_mb=1024, gpus=0),
    )


def _dummy_provider(model: str = "mock-stage2-model", provider: str = "mock") -> Provider:
    return Provider(
        provider=provider,
        model=model,
        endpoint="http://127.0.0.1:9/v1/chat/completions",
        api_key_env="MOCK_KEY",
        protocol="chat_completions",
        token_fuse=10_000_000,
        allow_insecure_local=True,
    )


def _seed_source_tree(root: Path, files: dict[str, str]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    return root


def _tool_call_msg(call_id: str, cmd: str) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": "bash", "arguments": json.dumps({"command": cmd})},
            }
        ],
    }


def _final_text_msg(text: str) -> dict[str, Any]:
    return {"role": "assistant", "content": text}


class _ValidatingHarborAdapter(HarborAdapter):
    """Real-Docker image adapter with deterministic seed extraction and content-checking verifier."""

    def __init__(
        self,
        spec: Any,
        seed_dir: Path,
        expected_files: dict[str, str],
        *,
        image: str = PYTHONLESS_IMAGE,
    ) -> None:
        super().__init__(docker_bin="docker")
        self.spec = spec
        self.seed_dir = seed_dir
        self.expected_files = dict(expected_files)
        self.image = image
        self.verify_calls: list[Path] = []

    def load_task(self, _task_dir: Path) -> Any:
        return self.spec

    def build_agent_image(self, _spec: Any) -> str:
        return self.image

    def ensure_agent_image(self, _spec: Any, **_kwargs: Any) -> str:
        return self.image

    def inspect_agent_runtime(self, image: str, workdir: str = "/app", *, refresh: bool = False) -> ImageRuntimeInfo:
        _ = refresh
        return super().inspect_agent_runtime(image, workdir=workdir)

    def extract_seed_workspace(self, spec: Any, dest_dir: Path, *, image: str | None = None, **_kwargs: Any) -> Any:
        dest_dir.mkdir(parents=True, exist_ok=True)
        for src in self.seed_dir.rglob("*"):
            rel = src.relative_to(self.seed_dir)
            dst = dest_dir / rel
            if src.is_dir():
                dst.mkdir(parents=True, exist_ok=True)
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        return SimpleNamespace(
            image=image or self.image,
            workdir=getattr(spec, "workdir", "/app"),
            dest_dir=dest_dir,
            runtime_info=SimpleNamespace(user="0:0", uid=0, gid=0, env={}),
            extracted_entries=len(list(self.seed_dir.rglob("*"))),
            skipped_protected_relpaths=(),
            anti_cheat_mounts=(),
        )

    def verify_workspace(self, _spec: Any, workspace_dir: Path, **kwargs: Any) -> VerificationResult:
        self.verify_calls.append(workspace_dir)
        log_dir = kwargs.get("log_dir")
        if log_dir is not None:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
        mismatches: dict[str, Any] = {}
        for rel, want in self.expected_files.items():
            p = workspace_dir / rel
            got = p.read_text(encoding="utf-8") if p.is_file() else None
            if got != want:
                mismatches[rel] = {"expected": want, "got": got}
        ok = len(mismatches) == 0
        reward = 1.0 if ok else 0.0
        return VerificationResult(
            reward=reward,
            verified=True,
            exit_code=0 if ok else 1,
            timed_out=False,
            ctrf_passed=len(self.expected_files) - len(mismatches),
            ctrf_failed=len(mismatches),
            ctrf_skipped=0,
            ctrf_pending=0,
            ctrf_other=0,
            ctrf_total=len(self.expected_files),
            ctrf_tests=(),
            reward_details={"reward": reward, "mismatches": mismatches},
            reward_source="stage2-acceptance-verifier",
            duration_ms=4,
            artifacts_extracted=(),
            log_dir=Path(log_dir) if log_dir else None,
        )


def _extract_worker_inputs(run_dir: Path, worker_ids: tuple[str, ...]) -> dict[str, list[dict[str, Any]]]:
    """Resolve exact persisted model request inputs for each worker via `resolve_attempt_model_inputs`."""
    out: dict[str, list[dict[str, Any]]] = {}
    for wid in worker_ids:
        sess_db = run_dir / WORKERS_DIRNAME / wid / SESSION_DB_FILENAME
        assert sess_db.is_file(), f"Missing session DB for {wid}: {sess_db}"
        with sqlite3.connect(f"file:{sess_db}?mode=ro", uri=True) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT id, logical_id, status FROM attempts ORDER BY id ASC"
            ).fetchall()
        attempts_resolved: list[dict[str, Any]] = []
        for row in rows:
            resolved = resolve_attempt_model_inputs(sess_db, int(row["id"]))
            assert resolved is not None, f"Failed to resolve model inputs for {wid} attempt {row['id']}"
            attempts_resolved.append(
                {
                    "attempt_id": int(row["id"]),
                    "logical_id": str(row["logical_id"]),
                    "status": str(row["status"]),
                    "model": resolved.get("model"),
                    "messages_count": len(resolved.get("messages") or []),
                    "messages": resolved.get("messages") or [],
                }
            )
        out[wid] = attempts_resolved
    return out


def _assert_no_old_prompts_or_secrets(messages: list[dict[str, Any]]) -> None:
    blob = json.dumps(messages, ensure_ascii=False)
    for banned in _BANNED_OLD_PROMPT_TERMS:
        assert banned not in blob, f"Legacy prompt term {banned!r} leaked into model input"
    assert "MOCK_KEY" not in blob
    assert "sk-" not in blob


# ===========================================================================
# 1. Four-Group Real-Runtime E2E Acceptance (N=1 Git/PF, N=3 Git/PF)
# ===========================================================================


@pytest.mark.skipif(
    not (_has_docker_image(PYTHONLESS_IMAGE) and _has_fuse_support() and _has_native_binaries()),
    reason="Real Docker busybox image, FUSE user_allow_other, or C11 static binaries unavailable",
)
def test_tb4_r3_2_7_four_group_real_runtime_acceptance(tmp_path: Path) -> None:
    """Drive all four groups (N=1 Git, N=1 PF, N=3 Git, N=3 PF) on one shared task & seed."""
    seed_files = {
        "app.txt": "SEED_V0\n",
        "module_a.txt": "A_SEED\n",
        "module_b.txt": "B_SEED\n",
        "module_c.txt": "C_SEED\n",
    }
    expected_final = {
        "app.txt": "SEED_V0\n",
        "module_a.txt": "A_V1\n",
        "module_b.txt": "B_V2_FIXED\n",
        "module_c.txt": "C_V1\n",
    }
    seed_dir = _seed_source_tree(tmp_path / "shared-seed", seed_files)
    spec = _make_dummy_spec(tmp_path, slug="stage2-four-group")

    unit_id = "tb4-r3-2.7-unit-001"
    batch_id = "mock-stage2-batch-001"
    order_seed = "tb4-r3-2.7-seed"

    contracts_w, _probes_w, swe_watch_w = _load_swe_watch_modules()

    group_exports: dict[str, Path] = {}
    group_first_inputs: dict[str, dict[str, Any]] = {}
    group_summaries: dict[str, dict[str, Any]] = {}
    group_watch_replays: dict[str, dict[str, Any]] = {}

    # -----------------------------------------------------------------------
    # Group 1 & 2: N=1 Git and N=1 PF (direct delivery without commit/publish)
    # -----------------------------------------------------------------------
    for slot, arm in enumerate((Arm.GIT, Arm.PF), start=1):
        label = f"n1_{arm.value}"
        arm_tag = "Git" if arm == Arm.GIT else "PF"
        run_id = f"TB4-R3-2.7-demo-n1-{arm_tag}-001"
        run_dir = tmp_path / f"run-{label}"
        adapter = _ValidatingHarborAdapter(spec, seed_dir, expected_final)
        turn = {"n": 0}

        def _make_n1_transport(cur_arm: Arm, counter: dict[str, int]):
            def _send(_p: Provider, _s: str, _b: str, obs: dict[str, Any]) -> dict[str, Any]:
                counter["n"] += 1
                obs.update(
                    http_status=200,
                    done=True,
                    finish="tool_calls" if counter["n"] <= 2 else "stop",
                    usage={"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
                )
                if counter["n"] == 1:
                    if cur_arm == Arm.GIT:
                        cmd = (
                            "set -eu; "
                            "! command -v board >/dev/null 2>&1; "
                            "! command -v pf >/dev/null 2>&1; "
                            "! command -v pf-trace >/dev/null 2>&1; "
                            "printf 'A_V1\\n' > module_a.txt; "
                            "git status -sb"
                        )
                    else:
                        cmd = (
                            "set -eu; "
                            "! command -v board >/dev/null 2>&1; "
                            "command -v pf >/dev/null 2>&1; "
                            "command -v pf-trace >/dev/null 2>&1; "
                            "printf 'A_V1\\n' > module_a.txt; "
                            "pf status"
                        )
                    return _tool_call_msg(f"n1-{cur_arm.value}-1", cmd)
                if counter["n"] == 2:
                    # Deliberately leave edits UNCOMMITTED / UNPUBLISHED to verify direct live export.
                    cmd = (
                        "set -eu; "
                        "printf 'B_V2_FIXED\\n' > module_b.txt; "
                        "printf 'C_V1\\n' > module_c.txt; "
                        "cat module_a.txt module_b.txt module_c.txt"
                    )
                    return _tool_call_msg(f"n1-{cur_arm.value}-2", cmd)
                return _final_text_msg("Single-agent direct delivery complete.")

            return _send

        res = _SingleAgentRunner(
            SingleAgentConfig(
                task_dir=spec.task_dir,
                arm=arm,
                run_dir=run_dir,
                run_id=run_id,
                provider=_dummy_provider(),
                wall_timeout_sec=90.0,
                compact_tail_tokens=DEFAULT_COMPACT_TAIL_TOKENS,
                skip_verifier=False,
                comparison_unit_id=unit_id,
                model_batch_id=batch_id,
                order_seed=order_seed,
                order_slot=slot,
                run_kind="primary",
                repeat_idx=1,
                step_index=1,
                step_name="stage2-demo",
                use_local_workspace=False,
                transport=_make_n1_transport(arm, turn),
                wait=lambda _s: None,
            ),
            adapter=adapter,
        ).run()

        assert res.run_state.status == RunStatus.COMPLETED
        assert res.verification is not None and res.verification.reward == 1.0
        assert not (run_dir / BOARD_DB_FILENAME).exists(), f"{label}: N=1 must NOT create board.sqlite3"
        final_ws = run_dir / FINAL_WORKSPACE_DIRNAME
        assert final_ws.is_dir()
        for rel, want in expected_final.items():
            assert (final_ws / rel).read_text(encoding="utf-8") == want

        _assert_zero_orphan_containers_and_mounts(run_id, run_dir)
        if arm == Arm.PF:
            _assert_wal_truncated(run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME)
            # Verify real ptrace activity capture inside N=1 PF store!
            with sqlite3.connect(f"file:{run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME}?mode=ro", uri=True) as con:
                act_count = con.execute("SELECT COUNT(*) FROM activities").fetchone()[0]
                write_paths = {
                    r[0] for r in con.execute("SELECT path FROM pf_activity_writes").fetchall()
                }
            assert act_count >= 2, f"Expected real ptrace activities in N=1 PF, got {act_count}"
            assert "module_a.txt" in write_paths and "module_b.txt" in write_paths

        summary_raw = json.loads((run_dir / SUMMARY_FILENAME).read_text(encoding="utf-8"))
        assert _walk_keys(summary_raw).isdisjoint(_BANNED_HEURISTIC_KEYS)
        assert summary_raw["comparison_unit_id"] == unit_id
        assert summary_raw["workers_count"] == 1
        assert summary_raw["cost_timing"]["billed_cost_usd"] is None
        if arm == Arm.GIT:
            assert summary_raw.get("pf_evidence") is None
        else:
            assert summary_raw.get("pf_evidence") is not None

        inputs = _extract_worker_inputs(run_dir, ("w1",))
        first_msgs = inputs["w1"][0]["messages"]
        _assert_no_old_prompts_or_secrets(first_msgs)

        rep = swe_watch_w.run_replay(trial_dir=run_dir, name=run_id)
        assert rep["layout"] == contracts_w.LAYOUT_TB4
        assert "schema_drift" not in [a["event_type"] for a in rep["alerts"]]
        assert [a["event_type"] for a in rep["alerts"]] == ["trial_complete"]

        group_exports[label] = final_ws
        group_first_inputs[label] = {
            "run_id": run_id,
            "first_attempt_by_worker": {"w1": inputs["w1"][0]},
            "export_manifest_digest": compute_workspace_manifest_digest(final_ws),
        }
        group_summaries[label] = summary_raw
        group_watch_replays[label] = rep

        _copy_archive_tree(final_ws, f"four_group_exports/{label}")
        _write_archive_json(f"four_group_exports/{label}_summary.json", summary_raw)
        _write_archive_json(f"four_group_exports/{label}_watch_replay.json", rep)

    # Confirm N=1 Git vs N=1 PF initial user prompt byte-for-byte identity and identical exported trees!
    n1_git_user = [m["content"] for m in group_first_inputs["n1_git"]["first_attempt_by_worker"]["w1"]["messages"] if m["role"] == "user"][0]
    n1_pf_user = [m["content"] for m in group_first_inputs["n1_pf"]["first_attempt_by_worker"]["w1"]["messages"] if m["role"] == "user"][0]
    assert n1_git_user == n1_pf_user
    assert diff_workspace_manifests(group_exports["n1_git"], group_exports["n1_pf"]) == []

    # -----------------------------------------------------------------------
    # Group 3 & 4: N=3 Git and N=3 PF
    # Interleaved publishing -> board wait idle/wakeup -> epoch 1 review ->
    # board wake rework (revoking epoch 1, w1 parked in READY) ->
    # stale epoch 1 finalize rejection -> epoch 2 finalize & byte-exact export
    # -----------------------------------------------------------------------
    def _run_one_n3_arm(slot: int, arm: Arm) -> None:
        label = f"n3_{arm.value}"
        arm_tag = "Git" if arm == Arm.GIT else "PF"
        run_id = f"TB4-R3-2.7-demo-n3-{arm_tag}-001"
        run_dir = tmp_path / f"run-{label}"
        adapter = _ValidatingHarborAdapter(spec, seed_dir, expected_final)

        w2_entered_wait = threading.Event()
        w1_ready = threading.Event()
        w2_ready_v1 = threading.Event()
        w3_woke_w2 = threading.Event()
        w3_waiting_for_fix = threading.Event()
        w2_ready_v2 = threading.Event()
        calls: dict[str, int] = {"w1": 0, "w2": 0, "w3": 0}
        seen_containers: dict[str, str] = {}
        orch_ref: list[MultiWorkerOrchestrator] = []

        def _wait_member_state(target_wid: str, want_state: MemberLogicalState, timeout: float = 15.0) -> None:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline and orch_ref:
                b = orch_ref[0]._board
                if isinstance(b, FreeCollabBoardService):
                    rec = b.get_member(target_wid)
                    if rec is not None and rec.state == want_state:
                        return
                time.sleep(0.05)

        def _on_ready(handles: dict[str, Any]) -> None:
            for h_wid, h in handles.items():
                seen_containers[h_wid] = h.container_name

        def _n3_transport_factory(worker_id: str):
            def _send(_p: Provider, _s: str, _b: str, obs: dict[str, Any]) -> dict[str, Any]:
                calls[worker_id] += 1
                obs.update(
                    http_status=200,
                    done=True,
                    finish="tool_calls",
                    usage={"prompt_tokens": 180, "completion_tokens": 45, "total_tokens": 225},
                )
                n = calls[worker_id]

                # ----- w1: publishes module_a.txt -> board note -> board ready (MUST stay parked during rework!) -----
                if worker_id == "w1":
                    if n == 1:
                        w2_entered_wait.wait(timeout=15.0)
                        _wait_member_state("w2", MemberLogicalState.WAITING, timeout=10.0)
                        if arm == Arm.GIT:
                            cmd = (
                                "set -eu; "
                                "printf 'A_V1\\n' > module_a.txt; "
                                "git add module_a.txt && git commit -m 'w1: update module_a' && "
                                "git push origin HEAD:main; "
                                'board note "w1 published module_a=A_V1"'
                            )
                        else:
                            cmd = (
                                "set -eu; "
                                "printf 'A_V1\\n' > module_a.txt; "
                                "pf publish module_a.txt -m 'w1: update module_a'; "
                                'board note "w1 published module_a=A_V1"'
                            )
                        return _tool_call_msg("w1-pub", cmd)
                    if n == 2:
                        w1_ready.set()
                        return _tool_call_msg("w1-rdy", 'board ready -m "w1 ready after module_a"')
                    raise AssertionError(f"w1 must stay parked in READY (unexpected turn {n})")

                # ----- w2: starts by `board wait` (idle), wakes on w1 publish, reads module_a before sync
                #           (triggering real pf_context peer_update notice on PF), publishes BUGGY module_b,
                #           gets woken by w3 rework (`board wake`), fixes module_b -> B_V2_FIXED, readies -----
                if worker_id == "w2":
                    if n == 1:
                        w2_entered_wait.set()
                        return _tool_call_msg("w2-wait", 'board wait -m "waiting for w1 module_a"')
                    if n == 2:
                        return _tool_call_msg("w2-read-stale", "cat module_a.txt")
                    if n == 3:
                        if arm == Arm.GIT:
                            cmd = (
                                "set -eu; "
                                "git pull --no-edit origin main; "
                                "test \"$(cat module_a.txt)\" = 'A_V1'; "
                                "printf 'B_V1_BUGGY\\n' > module_b.txt; "
                                "git add module_b.txt && git commit -m 'w2: initial module_b' && "
                                "git push origin HEAD:main"
                            )
                        else:
                            cmd = (
                                "set -eu; "
                                "pf sync; "
                                "test \"$(cat module_a.txt)\" = 'A_V1'; "
                                "pf status; "
                                "printf 'B_V1_BUGGY\\n' > module_b.txt; "
                                "pf publish module_b.txt -m 'w2: initial module_b'"
                            )
                        return _tool_call_msg("w2-pub-v1", cmd)
                    if n == 4:
                        w2_ready_v1.set()
                        return _tool_call_msg("w2-rdy-v1", 'board ready -m "w2 ready v1"')
                    if n == 5:
                        w3_woke_w2.wait(timeout=15.0)
                        w3_waiting_for_fix.wait(timeout=15.0)
                        _wait_member_state("w3", MemberLogicalState.WAITING, timeout=10.0)
                        if arm == Arm.GIT:
                            cmd = (
                                "set -eu; "
                                "git pull --no-edit origin main; "
                                "printf 'B_V2_FIXED\\n' > module_b.txt; "
                                "git add module_b.txt && git commit -m 'w2: fix module_b' && "
                                "git push origin HEAD:main; "
                                'board note "w2 fixed module_b=B_V2_FIXED"'
                            )
                        else:
                            cmd = (
                                "set -eu; "
                                "pf sync; "
                                "printf 'B_V2_FIXED\\n' > module_b.txt; "
                                "pf diff module_b.txt; "
                                "pf publish module_b.txt -m 'w2: fix module_b'; "
                                'board note "w2 fixed module_b=B_V2_FIXED"'
                            )
                        return _tool_call_msg("w2-fix", cmd)
                    if n == 6:
                        w2_ready_v2.set()
                        return _tool_call_msg("w2-rdy-v2", 'board ready -m "w2 ready after rework"')
                    raise AssertionError(f"w2 unexpected turn {n}")

                # ----- w3: publishes module_c, readies LAST -> epoch 1 verifier -> detects B_V1_BUGGY ->
                #           `board wake w2` (revokes epoch 1) -> `board wait` -> woken by w2 fix ->
                #           readies LAST -> epoch 2 verifier -> tests stale epoch 1 rejection ->
                #           `board finalize --epoch 2` -----
                if n == 1:
                    w1_ready.wait(timeout=15.0)
                    w2_ready_v1.wait(timeout=15.0)
                    _wait_member_state("w1", MemberLogicalState.READY, timeout=10.0)
                    _wait_member_state("w2", MemberLogicalState.READY, timeout=10.0)
                    if arm == Arm.GIT:
                        cmd = (
                            "set -eu; "
                            "git pull --no-edit origin main; "
                            "printf 'C_V1\\n' > module_c.txt; "
                            "git add module_c.txt && git commit -m 'w3: update module_c' && "
                            "git push origin HEAD:main"
                        )
                    else:
                        cmd = (
                            "set -eu; "
                            "pf sync; "
                            "printf 'C_V1\\n' > module_c.txt; "
                            "pf publish module_c.txt -m 'w3: update module_c'"
                        )
                    return _tool_call_msg("w3-pub", cmd)
                if n == 2:
                    return _tool_call_msg("w3-rdy-e1", 'board ready -m "w3 ready for epoch 1"')
                if n == 3:
                    w3_woke_w2.set()
                    cmd = (
                        "set -eu; "
                        "test \"$(cat /e2e_workspace/review/epoch-1/module_b.txt)\" = 'B_V1_BUGGY'; "
                        'board wake w2 -m "module_b has B_V1_BUGGY; please fix to B_V2_FIXED"'
                    )
                    return _tool_call_msg("w3-wake", cmd)
                if n == 4:
                    w3_waiting_for_fix.set()
                    return _tool_call_msg("w3-wait-fix", 'board wait -m "waiting for w2 rework"')
                if n == 5:
                    w2_ready_v2.wait(timeout=15.0)
                    _wait_member_state("w2", MemberLogicalState.READY, timeout=10.0)
                    if arm == Arm.GIT:
                        cmd = "set -eu; git pull --no-edit origin main; board ready -m 'w3 ready for epoch 2'"
                    else:
                        cmd = "set -eu; pf sync; pf log --limit 5; board ready -m 'w3 ready for epoch 2'"
                    return _tool_call_msg("w3-rdy-e2", cmd)
                if n == 6:
                    cmd = (
                        "set -eu; "
                        "test \"$(cat /e2e_workspace/review/epoch-2/module_a.txt)\" = 'A_V1'; "
                        "test \"$(cat /e2e_workspace/review/epoch-2/module_b.txt)\" = 'B_V2_FIXED'; "
                        "test \"$(cat /e2e_workspace/review/epoch-2/module_c.txt)\" = 'C_V1'; "
                        'if board finalize --epoch 1 -m "stale epoch must fail" >/dev/null 2>&1; then exit 99; fi; '
                        'board finalize --epoch 2 -m "epoch 2 verified after rework"'
                    )
                    return _tool_call_msg("w3-fin-e2", cmd)
                raise AssertionError(f"w3 unexpected turn {n}")

            return _send

        orch = MultiWorkerOrchestrator(
            RunConfig(
                run_id=run_id,
                task_dir=spec.task_dir,
                run_dir=run_dir,
                arm=arm,
                provider=_dummy_provider(),
                mode=RunMode.FREE_COLLAB,
                workers_count=3,
                wall_timeout_sec=120,
                compact_tail_tokens=DEFAULT_COMPACT_TAIL_TOKENS,
                skip_verifier=False,
                watchdog_interval_sec=0.05,
                shutdown_grace_sec=10.0,
                comparison_unit_id=unit_id,
                model_batch_id=batch_id,
                order_seed=order_seed,
                order_slot=slot,
                run_kind="primary",
                repeat_idx=1,
                step_index=1,
                step_name="stage2-demo",
                transport_factory=_n3_transport_factory,
                wait=lambda _s: None,
                on_workers_ready=_on_ready,
            ),
            adapter=adapter,
        )
        orch_ref.append(orch)
        res = orch.run()

        assert res.run_state.status == RunStatus.COMPLETED
        assert res.verification is not None and res.verification.reward == 1.0
        assert calls["w1"] == 2, f"{label}: w1 must stay parked in READY during rework (got {calls['w1']} turns)"
        assert calls["w2"] == 6
        assert calls["w3"] == 6
        for wid, cname in seen_containers.items():
            assert cname.startswith("tb4-r3-"), f"{label}/{wid}: expected tb4-r3- prefix, got {cname}"

        # Confirm board recorded epoch 1 revoked (reason=wake) and epoch 2 finalized & verified!
        with FreeCollabBoardService(run_dir / BOARD_DB_FILENAME) as b:
            ep1 = b.get_acceptance_epoch(1)
            ep2 = b.get_acceptance_epoch(2)
            assert ep1 is not None and ep1.status == "revoked" and ep1.revoked_reason == "wake"
            assert ep2 is not None and ep2.status == "finalized" and ep2.export_state == "verified"

        export_dir = run_dir / VERIFIER_DIRNAME / "trunk-export"
        review_e2 = run_dir / "runtime" / "review" / "epoch-2"
        assert diff_workspace_manifests(review_e2, export_dir) == []
        for rel, want in expected_final.items():
            assert (export_dir / rel).read_text(encoding="utf-8") == want

        _assert_zero_orphan_containers_and_mounts(run_id, run_dir)
        _assert_wal_truncated(run_dir / BOARD_DB_FILENAME)
        if arm == Arm.PF:
            _assert_wal_truncated(run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME)

        summary_raw = json.loads((run_dir / SUMMARY_FILENAME).read_text(encoding="utf-8"))
        assert _walk_keys(summary_raw).isdisjoint(_BANNED_HEURISTIC_KEYS)
        assert summary_raw["comparison_unit_id"] == unit_id
        assert summary_raw["workers_count"] == 3
        assert summary_raw["cost_timing"]["billed_cost_usd"] is None
        if arm == Arm.GIT:
            assert summary_raw.get("pf_evidence") is None
        else:
            pf_ev = summary_raw.get("pf_evidence")
            assert pf_ev is not None
            # Confirm real ptrace activities AND real pf_context passive notice delivery traceability!
            with sqlite3.connect(f"file:{run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME}?mode=ro", uri=True) as con:
                act_count = con.execute("SELECT COUNT(*) FROM activities").fetchone()[0]
            assert act_count >= 3, f"Expected real ptrace activities in N=3 PF, got {act_count}"
            deliveries = pf_ev.get("passive_notice_anchors") or []
            assert len(deliveries) >= 1, f"Expected at least 1 pf_context notice anchor in N=3 PF, got {pf_ev}"
            assert all(d.get("notice_sha256") for d in deliveries)
            assert pf_ev["passive_notices_by_kind"]["peer_update"] >= 1

        inputs = _extract_worker_inputs(run_dir, ("w1", "w2", "w3"))
        for wid in ("w1", "w2", "w3"):
            _assert_no_old_prompts_or_secrets(inputs[wid][0]["messages"])

        rep = swe_watch_w.run_replay(trial_dir=run_dir, name=run_id)
        assert rep["layout"] == contracts_w.LAYOUT_TB4
        assert "schema_drift" not in [a["event_type"] for a in rep["alerts"]]
        assert [a["event_type"] for a in rep["alerts"]] == ["trial_complete"]
        assert rep["snapshot"]["board_protocol"] == "free-collab"

        group_exports[label] = export_dir
        group_first_inputs[label] = {
            "run_id": run_id,
            "first_attempt_by_worker": {wid: inputs[wid][0] for wid in ("w1", "w2", "w3")},
            "export_manifest_digest": compute_workspace_manifest_digest(export_dir),
            "turns_by_worker": dict(calls),
        }
        group_summaries[label] = summary_raw
        group_watch_replays[label] = rep

        _copy_archive_tree(export_dir, f"four_group_exports/{label}")
        _write_archive_json(f"four_group_exports/{label}_summary.json", summary_raw)
        _write_archive_json(f"four_group_exports/{label}_watch_replay.json", rep)

    for slot, arm in enumerate((Arm.GIT, Arm.PF), start=3):
        _run_one_n3_arm(slot, arm)

    # Confirm N=3 Git vs N=3 PF initial user prompt byte-for-byte identity & identical exported trunks!
    for wid in ("w1", "w2", "w3"):
        g_user = [m["content"] for m in group_first_inputs["n3_git"]["first_attempt_by_worker"][wid]["messages"] if m["role"] == "user"][0]
        p_user = [m["content"] for m in group_first_inputs["n3_pf"]["first_attempt_by_worker"][wid]["messages"] if m["role"] == "user"][0]
        assert g_user == p_user, f"N=3 initial user prompt mismatch for {wid}"
    assert diff_workspace_manifests(group_exports["n3_git"], group_exports["n3_pf"]) == []
    assert diff_workspace_manifests(group_exports["n1_git"], group_exports["n3_pf"]) == []

    _write_archive_json("model_inputs/four_group_first_round_inputs.json", group_first_inputs)


# ===========================================================================
# 2. Fault Injection: HOLD + Container Kill Isolation + Drift Resume +
#    All-Waiting Deadlock + Watch Probes (Git & PF Real Docker/FUSE)
# ===========================================================================


@pytest.mark.skipif(
    not (_has_docker_image(PYTHONLESS_IMAGE) and _has_fuse_support() and _has_native_binaries()),
    reason="Real Docker busybox image, FUSE user_allow_other, or C11 static binaries unavailable",
)
@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_tb4_r3_2_7_fault_injection_resume_deadlock_and_watch(
    tmp_path: Path,
    arm: Arm,
) -> None:
    """Inject real faults (HOLD + container kill + tampered drift resume + all-waiting deadlock) on Git & PF."""
    contracts_w, _probes_w, swe_watch_w = _load_swe_watch_modules()
    seed_files = {"app.txt": "V0\n"}
    seed_dir = _seed_source_tree(tmp_path / f"seed-fi-{arm.value}", seed_files)

    # -----------------------------------------------------------------------
    # Fault A: Real container kill (w3) + HOLD + tampered checksum/commit/model -> --resume
    # -----------------------------------------------------------------------
    expected_fi = {"app.txt": "V0\n", "w2.txt": "W2_OK\n", "w1.txt": "W1_RESUMED\n"}
    spec_a = _make_dummy_spec(tmp_path, slug=f"fi-hold-{arm.value}")
    adapter_a = _ValidatingHarborAdapter(spec_a, seed_dir, expected_fi)
    arm_tag = "Git" if arm == Arm.GIT else "PF"
    run_id_a = f"TB4-R3-2.7-fi-hold-n3-{arm_tag}-001"
    run_dir_a = tmp_path / f"run-fi-hold-{arm.value}"

    w2_done = threading.Event()
    w3_killed = threading.Event()
    orch_ref: list[MultiWorkerOrchestrator] = []
    calls1: dict[str, int] = {"w1": 0, "w2": 0, "w3": 0}
    seen_ctrs: dict[str, str] = {}

    def _on_ready_a(handles: dict[str, Any]) -> None:
        for wid, h in handles.items():
            seen_ctrs[wid] = h.container_name

    def _phase1_transport(wid: str):
        def _send(_p: Provider, _s: str, _b: str, obs: dict[str, Any]) -> dict[str, Any]:
            calls1[wid] += 1
            obs.update(
                http_status=200,
                done=True,
                finish="tool_calls",
                usage={"prompt_tokens": 110, "completion_tokens": 25, "total_tokens": 135},
            )
            if wid == "w2":
                if calls1["w2"] == 1:
                    if arm == Arm.GIT:
                        cmd = "printf 'W2_OK\\n' > w2.txt && git add w2.txt && git commit -m 'w2' && git push origin HEAD:main"
                    else:
                        cmd = "printf 'W2_OK\\n' > w2.txt && pf publish w2.txt -m 'w2'"
                    return _tool_call_msg("w2-pub", cmd)
                if calls1["w2"] == 2:
                    w2_done.set()
                    return _tool_call_msg("w2-rdy", 'board ready -m "w2 ready"')
                raise AssertionError("w2 must stay parked")
            if wid == "w3":
                w2_done.wait(timeout=15.0)
                cname = seen_ctrs["w3"]
                subprocess.run(["docker", "rm", "-f", cname], capture_output=True, check=False)
                w3_killed.set()
                return _tool_call_msg("w3-dead", "echo unreachable")
            if calls1["w1"] == 1:
                return _tool_call_msg("w1-draft", "printf 'PRIVATE_DRAFT\\n' > w1_draft.txt")
            if calls1["w1"] == 2:
                return _tool_call_msg("w1-note", 'board note "w1 saved draft before HOLD"')
            w2_done.wait(timeout=15.0)
            w3_killed.wait(timeout=15.0)
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline and orch_ref:
                b = orch_ref[0]._board
                if isinstance(b, FreeCollabBoardService):
                    m3 = b.get_member("w3")
                    m2 = b.get_member("w2")
                    if m3 and m3.state == MemberLogicalState.ISOLATED and m2 and m2.state == MemberLogicalState.READY:
                        break
                time.sleep(0.05)
            raise GoUsageLimitError("injected HOLD for TB4-R3-2.7")

        return _send

    orch1 = MultiWorkerOrchestrator(
        RunConfig(
            run_id=run_id_a,
            task_dir=spec_a.task_dir,
            run_dir=run_dir_a,
            arm=arm,
            provider=_dummy_provider(model="mock-m1"),
            mode=RunMode.FREE_COLLAB,
            workers_count=3,
            wall_timeout_sec=90,
            skip_verifier=True,
            watchdog_interval_sec=0.05,
            shutdown_grace_sec=10.0,
            transport_factory=_phase1_transport,
            wait=lambda _s: None,
            on_workers_ready=_on_ready_a,
        ),
        adapter=adapter_a,
    )
    orch_ref.append(orch1)
    res1 = orch1.run()
    assert res1.run_state.status == RunStatus.HOLD
    assert res1.run_state.pause_reason == PauseReason.USAGE_LIMIT
    assert res1.run_state.degraded is True
    assert res1.run_state.isolated_workers == ("w3",)
    _assert_zero_orphan_containers_and_mounts(run_id_a, run_dir_a)
    _assert_wal_truncated(run_dir_a / BOARD_DB_FILENAME)

    rep_hold = swe_watch_w.run_replay(trial_dir=run_dir_a, name=run_id_a)
    assert [a["event_type"] for a in rep_hold["alerts"]] == ["run_hold"]
    assert rep_hold["snapshot"]["degraded"] is True

    pre_resume_attempts = _extract_worker_inputs(run_dir_a, ("w1",))["w1"]
    pre_count = len(pre_resume_attempts)

    # Deliberately tamper checksum + commit + model to verify warn-only Operator Sovereignty!
    rc_path = run_dir_a / RUN_CONFIG_FILENAME
    rc_raw = json.loads(rc_path.read_text(encoding="utf-8"))
    rc_raw["state_checksum"] = "deadbeef" * 8
    rc_raw["git_commit_short"] = "0000000"
    rc_path.write_text(json.dumps(rc_raw, indent=2) + "\n", encoding="utf-8")
    rs_path = run_dir_a / RUN_STATE_FILENAME
    rs_raw = json.loads(rs_path.read_text(encoding="utf-8"))
    rs_raw["git_commit_short"] = "0000000"
    rs_path.write_text(json.dumps(rs_raw, indent=2) + "\n", encoding="utf-8")

    calls2: dict[str, int] = {"w1": 0, "w2": 0, "w3": 0}
    resumed_ctrs: dict[str, str] = {}

    def _on_ready_a2(handles: dict[str, Any]) -> None:
        for wid, h in handles.items():
            resumed_ctrs[wid] = h.container_name

    def _phase2_transport(wid: str):
        def _send(_p: Provider, _s: str, _b: str, obs: dict[str, Any]) -> dict[str, Any]:
            calls2[wid] += 1
            obs.update(
                http_status=200,
                done=True,
                finish="tool_calls",
                usage={"prompt_tokens": 130, "completion_tokens": 30, "total_tokens": 160},
            )
            if wid in ("w2", "w3"):
                raise AssertionError(f"{wid} must NOT call LLM on resume")
            if calls2["w1"] == 1:
                if arm == Arm.GIT:
                    cmd = (
                        "set -eu; test \"$(cat w1_draft.txt)\" = 'PRIVATE_DRAFT'; "
                        "git pull --no-edit origin main; "
                        "printf 'W1_RESUMED\\n' > w1.txt && git add w1.txt && "
                        "git commit -m 'w1 resumed' && git push origin HEAD:main"
                    )
                else:
                    cmd = (
                        "set -eu; test \"$(cat w1_draft.txt)\" = 'PRIVATE_DRAFT'; "
                        "pf sync; printf 'W1_RESUMED\\n' > w1.txt && pf publish w1.txt -m 'w1 resumed'"
                    )
                return _tool_call_msg("w1-res-pub", cmd)
            if calls2["w1"] == 2:
                return _tool_call_msg("w1-res-rdy", 'board ready -m "w1 ready resumed"')
            return _tool_call_msg(
                "w1-res-fin",
                "set -eu; cat /e2e_workspace/review/epoch-1/w2.txt /e2e_workspace/review/epoch-1/w1.txt; "
                'board finalize --epoch 1 -m "verified after degraded resume"',
            )

        return _send

    res2 = MultiWorkerOrchestrator(
        RunConfig(
            run_id=run_id_a,
            task_dir=spec_a.task_dir,
            run_dir=run_dir_a,
            arm=arm,
            provider=_dummy_provider(model="mock-m2-drift"),
            mode=RunMode.FREE_COLLAB,
            workers_count=3,
            wall_timeout_sec=90,
            skip_verifier=False,
            resume=True,
            watchdog_interval_sec=0.05,
            shutdown_grace_sec=10.0,
            transport_factory=_phase2_transport,
            wait=lambda _s: None,
            on_workers_ready=_on_ready_a2,
        ),
        adapter=adapter_a,
    ).run()

    assert res2.run_state.status == RunStatus.COMPLETED
    assert res2.verification is not None and res2.verification.reward == 1.0
    assert "w3" not in resumed_ctrs
    assert calls2["w2"] == 0 and calls2["w3"] == 0
    warn_codes = {w.code for w in res2.run_state.warnings}
    assert {"checkpoint_checksum_drift", "git_commit_drift", "model_config_drift"}.issubset(warn_codes)
    _assert_zero_orphan_containers_and_mounts(run_id_a, run_dir_a)

    post_resume_attempts = _extract_worker_inputs(run_dir_a, ("w1",))["w1"]
    assert len(post_resume_attempts) > pre_count
    first_recovery_attempt = post_resume_attempts[pre_count]
    _assert_no_old_prompts_or_secrets(first_recovery_attempt["messages"])

    rep_resumed = swe_watch_w.run_replay(trial_dir=run_dir_a, name=run_id_a)
    assert [a["event_type"] for a in rep_resumed["alerts"]] == ["trial_complete"]
    assert rep_resumed["snapshot"]["degraded"] is True

    # -----------------------------------------------------------------------
    # Fault B: Persistent all-waiting deadlock -> single-worker nudge -> safe HOLD
    # -----------------------------------------------------------------------
    spec_b = _make_dummy_spec(tmp_path, slug=f"fi-deadlock-{arm.value}")
    adapter_b = _ValidatingHarborAdapter(spec_b, seed_dir, seed_files)
    run_id_b = f"TB4-R3-2.7-fi-deadlock-n3-{arm_tag}-001"
    run_dir_b = tmp_path / f"run-fi-deadlock-{arm.value}"
    dl_calls: dict[str, int] = {"w1": 0, "w2": 0, "w3": 0}

    def _deadlock_transport(wid: str):
        def _send(_p: Provider, _s: str, _b: str, obs: dict[str, Any]) -> dict[str, Any]:
            dl_calls[wid] += 1
            obs.update(
                http_status=200,
                done=True,
                finish="tool_calls",
                usage={"prompt_tokens": 90, "completion_tokens": 20, "total_tokens": 110},
            )
            return _tool_call_msg(f"{wid}-wait-{dl_calls[wid]}", f'board wait -m "{wid} waiting turn {dl_calls[wid]}"')

        return _send

    res_dl = MultiWorkerOrchestrator(
        RunConfig(
            run_id=run_id_b,
            task_dir=spec_b.task_dir,
            run_dir=run_dir_b,
            arm=arm,
            provider=_dummy_provider(),
            mode=RunMode.FREE_COLLAB,
            workers_count=3,
            wall_timeout_sec=60,
            max_all_waiting_nudges=1,
            skip_verifier=True,
            watchdog_interval_sec=0.05,
            shutdown_grace_sec=10.0,
            transport_factory=_deadlock_transport,
            wait=lambda _s: None,
        ),
        adapter=adapter_b,
    ).run()

    assert res_dl.run_state.status == RunStatus.HOLD
    assert res_dl.run_state.pause_reason == PauseReason.ALL_WAITING_DEADLOCK
    # Exactly 1 worker received the single-worker deadlock nudge (3 initial waits + 1 nudged wait = 4 total turns).
    assert sum(dl_calls.values()) == 4, f"Expected single-worker nudge (total 4 calls), got {dl_calls}"
    assert sorted(dl_calls.values()) == [1, 1, 2], f"Only ONE worker should be nudged, got {dl_calls}"
    _assert_zero_orphan_containers_and_mounts(run_id_b, run_dir_b)
    _assert_wal_truncated(run_dir_b / BOARD_DB_FILENAME)

    rep_dl = swe_watch_w.run_replay(trial_dir=run_dir_b, name=run_id_b)
    assert rep_dl["layout"] == contracts_w.LAYOUT_TB4
    assert [a["event_type"] for a in rep_dl["alerts"]] == ["run_hold"]
    assert rep_dl["snapshot"]["pause_reason"] == "all_waiting_deadlock"
    assert rep_dl["alerts"][0]["metrics"]["pause_reason"] == "all_waiting_deadlock"
    assert "schema_drift" not in [a["event_type"] for a in rep_dl["alerts"]]

    _write_archive_json(
        f"model_inputs/recovery_input_{arm.value}.json",
        {
            "run_id": run_id_a,
            "arm": arm.value,
            "pre_resume_attempt_count": pre_count,
            "first_recovery_attempt": first_recovery_attempt,
            "drift_warning_codes": sorted(warn_codes),
        },
    )
    _write_archive_json(
        f"fault_injection/fault_injection_{arm.value}.json",
        {
            "arm": arm.value,
            "fault_a_hold_kill_resume": {
                "run_id": run_id_a,
                "hold_status": str(res1.run_state.status),
                "hold_pause_reason": str(res1.run_state.pause_reason),
                "isolated_workers": list(res1.run_state.isolated_workers),
                "watch_hold_alerts": [a["event_type"] for a in rep_hold["alerts"]],
                "resume_status": str(res2.run_state.status),
                "resume_warnings": sorted(warn_codes),
                "resume_reward": res2.verification.reward,
                "resumed_containers": resumed_ctrs,
                "watch_resumed_alerts": [a["event_type"] for a in rep_resumed["alerts"]],
            },
            "fault_b_all_waiting_deadlock": {
                "run_id": run_id_b,
                "status": str(res_dl.run_state.status),
                "pause_reason": str(res_dl.run_state.pause_reason),
                "worker_turn_counts": dl_calls,
                "watch_deadlock_alerts": [a["event_type"] for a in rep_dl["alerts"]],
            },
        },
    )


# ===========================================================================
# 3. Static C11 Python-less Container Check & Cross-Repo Contract Parity
# ===========================================================================


@pytest.mark.skipif(
    not (_has_docker_image(PYTHONLESS_IMAGE) and _has_native_binaries()),
    reason="Real Docker busybox image or C11 static binaries unavailable",
)
def test_tb4_r3_2_7_static_c11_and_cross_repo_contracts() -> None:
    """Verify static C11 binaries in a Python-less container, watch contract parity, and read-only repos."""
    binaries = ("pf", "board", "pf-fsop", "pf-trace")
    elf_report: dict[str, Any] = {}
    for name in binaries:
        p = NATIVE_BUILD_DIR / name
        assert p.is_file(), f"Missing native binary: {p}"
        file_out = subprocess.run(["file", str(p)], capture_output=True, text=True, check=True).stdout.strip()
        assert "statically linked" in file_out, f"{name} is not statically linked: {file_out}"
        ldd_proc = subprocess.run(["ldd", str(p)], capture_output=True, text=True, check=False)
        ldd_combined = (ldd_proc.stdout + ldd_proc.stderr).strip()
        assert "not a dynamic executable" in ldd_combined or "statically linked" in ldd_combined, (
            f"{name} has dynamic deps: {ldd_combined}"
        )
        elf_report[name] = {"size_bytes": p.stat().st_size, "file": file_out, "ldd": ldd_combined}

    # Execute inside Python-less BusyBox container and verify python/python3 is absent.
    probe = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{NATIVE_BUILD_DIR}:/opt/pf/bin:ro",
            PYTHONLESS_IMAGE,
            "sh",
            "-c",
            (
                "set -eu; "
                "! command -v python >/dev/null 2>&1; "
                "! command -v python3 >/dev/null 2>&1; "
                "pf_out=$(/opt/pf/bin/pf --help 2>&1 || true); "
                "echo \"$pf_out\" | grep -q 'host RPC unavailable'; "
                "bd_out=$(/opt/pf/bin/board --help 2>&1 || true); "
                "echo \"$bd_out\" | grep -Eq 'usage:|host RPC unavailable'; "
                "fs_out=$(/opt/pf/bin/pf-fsop --help 2>&1 || true); "
                "test -n \"$fs_out\"; "
                "tr_out=$(/opt/pf/bin/pf-trace --help 2>&1 || true); "
                "test -n \"$tr_out\"; "
                "echo PYTHONLESS_OK"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0 and "PYTHONLESS_OK" in probe.stdout, (
        f"Python-less container check failed:\nSTDOUT={probe.stdout}\nSTDERR={probe.stderr}"
    )

    # Cross-repo contract parity with ~/codes/swe-milestone-watch/contracts.py
    contracts_w, _probes_w, _swe_watch_w = _load_swe_watch_modules()
    assert set(contracts_w.REQUIRED_TABLES["tb4_board_v2"]) == set(RUNNER_REQUIRED_TABLES["board_v2"])
    assert {str(m) for m in RunMode} == set(contracts_w.TB4_RUN_MODES)
    assert {str(s) for s in RunStatus} == set(contracts_w.TB4_RUN_VALID_STATUSES)
    assert {str(w) for w in WorkerStatus} == set(contracts_w.TB4_WORKER_VALID_STATUSES)
    assert "all_waiting_deadlock" in set(contracts_w.TB4_IMMEDIATE_PAUSE_REASONS)

    # External read-only benchmark repos must stay clean at pinned commits.
    tb_head = subprocess.run(
        ["git", "-C", str(TERMINAL_BENCH_REPO), "rev-parse", "--short=7", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    tb_dirty = subprocess.run(
        ["git", "-C", str(TERMINAL_BENCH_REPO), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    ms_head = subprocess.run(
        ["git", "-C", str(MULTI_STEP_SWE_REPO), "rev-parse", "--short=7", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    ms_dirty = subprocess.run(
        ["git", "-C", str(MULTI_STEP_SWE_REPO), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert tb_head == "def9e92" and tb_dirty == ""
    assert ms_head == "346719b" and ms_dirty == ""

    _write_archive_json(
        "special_checks/static_c11_and_contracts.json",
        {
            "static_c11_binaries": elf_report,
            "pythonless_image": PYTHONLESS_IMAGE,
            "pythonless_probe_ok": True,
            "watch_contract_parity": {
                "board_v2_tables_match": True,
                "run_modes_match": True,
                "run_statuses_match": True,
                "worker_statuses_match": True,
                "all_waiting_deadlock_immediate": True,
            },
            "external_readonly_repos": {
                "terminal_bench_head": tb_head,
                "terminal_bench_dirty": bool(tb_dirty),
                "multi_step_swe_head": ms_head,
                "multi_step_swe_dirty": bool(ms_dirty),
            },
        },
    )
