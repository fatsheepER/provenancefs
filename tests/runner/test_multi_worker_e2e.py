"""Real N=3 dual-arm (Git worktree vs PF v2) Mock Provider E2E, timeout/resume, and fault isolation tests.

Exercises the complete TB4-R1-3.3 acceptance suite with ZERO mocks for Docker, libfuse3,
Btrfs CAS, C11 static binaries (`pf`, `board`, `pf-fsop`, `pf-trace`), SQLite WAL, or
Harbor clean separate verifier containers:
1. N=3 Git & PF full E2E on `biped-contact-dynamics` (subtasks -> concurrent edits &
   binary `.npz` writes -> `git push/pull` vs `pf publish/sync/discard` -> `[INTEGRATION]`
   -> `board finalize` -> trunk export -> clean verifier -> `summary.json`).
2. N=3 Git & PF full E2E on `wal-recovery-ordering`.
3. `--wall-timeout-sec 15` timeout exit -> full on-disk flush + `cap_reached` fallback
   verification -> tampered `run_state.json` (git commit + checksum drift) -> Operator
   Sovereignty warn-only `--resume` completing the run cleanly.
4. External `docker rm -f` kill of Worker 2 while holding an active task -> single-worker
   isolation + automatic `board release` back to `open` -> healthy peers finish `[INTEGRATION]`.
5. `GoUsageLimitError` triggering team-wide synchronous `HOLD`.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from pf_core.contracts import STORE_DB_FILENAME, Tier
from pf_core.store import Store
from pf_plugins.harbor.adapter import HarborAdapter
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    DOCKER_LABEL_RUN_ID,
    PF_STATE_DIRNAME,
    RUN_STATE_FILENAME,
    SESSION_DB_FILENAME,
    SUMMARY_FILENAME,
    VERIFIER_DIRNAME,
    WORKERS_DIRNAME,
    Arm,
    PauseReason,
    RunStatus,
    SummaryMetrics,
    WorkerStatus,
)
from pf_runner.host_provider import GoUsageLimitError, Provider
from pf_runner.orchestrator import RunConfig, run_multi_worker

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[2]
NATIVE_DIR = REPO_ROOT / "native"
TB4_TASKS_ROOT = Path.home() / "codes" / "terminal-bench" / "tasks"
BIPED_TASK_DIR = TB4_TASKS_ROOT / "biped-contact-dynamics"
WAL_TASK_DIR = TB4_TASKS_ROOT / "wal-recovery-ordering"


def _has_docker() -> bool:
    return bool(shutil.which("docker")) and subprocess.run(["docker", "info"], capture_output=True, check=False).returncode == 0


def _has_fuse3() -> bool:
    return bool(shutil.which("fusermount3")) and Path("/dev/fuse").exists()


def _is_btrfs(path: Path) -> bool:
    proc = subprocess.run(["stat", "-f", "-c", "%T", str(path)], capture_output=True, text=True, check=False)
    return proc.returncode == 0 and proc.stdout.strip().lower() == "btrfs"


def _active_fuse_mounts_under(root: Path) -> list[str]:
    prefix = str(root.resolve())
    found: list[str] = []
    with Path("/proc/self/mountinfo").open(encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 5 and parts[4].startswith(prefix):
                found.append(parts[4])
    return found


def _containers_for_run(run_id: str) -> list[str]:
    proc = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"label={DOCKER_LABEL_RUN_ID}={run_id}"],
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def _mock_provider() -> Provider:
    return Provider(
        provider="mock",
        endpoint="http://127.0.0.1:9/v1/chat/completions",
        model="deepseek-v4.1-flash",
        api_key_env="OPENCODE_API_KEY",
        reasoning_effort="high",
        context_window=200_000,
        protocol="chat_completions",
        allow_insecure_local=True,
    )


def _tool_msg(
    name: str,
    args: dict[str, Any],
    *,
    observed: dict[str, Any],
    prompt_tokens: int = 300,
    completion_tokens: int = 80,
) -> dict[str, Any]:
    observed["http_status"] = 200
    observed["done"] = True
    observed["finish"] = "tool_calls"
    observed["model"] = "deepseek-v4.1-flash"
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
                "id": f"call_{uuid.uuid4().hex[:10]}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        ],
    }


def _text_msg(text: str, *, observed: dict[str, Any]) -> dict[str, Any]:
    observed["http_status"] = 200
    observed["done"] = True
    observed["finish"] = "stop"
    observed["model"] = "deepseek-v4.1-flash"
    observed["usage"] = {"prompt_tokens": 200, "completion_tokens": 40, "total_tokens": 240}
    return {"role": "assistant", "content": text}


def _extract_last_tool_output(body_json: str) -> str:
    parsed = json.loads(body_json)
    for msg in reversed(parsed.get("messages") or []):
        if msg.get("role") == "tool":
            return str(msg.get("content") or "")
    return ""


def _board_snapshot_ro(board_db: Path) -> list[dict[str, Any]]:
    if not board_db.is_file():
        return []
    conn = sqlite3.connect(f"file:{board_db.resolve()}?mode=ro", uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute("SELECT id, title, status, claimed_by, is_integration FROM tasks ORDER BY seq ASC").fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


@pytest.fixture(scope="module")
def built_native_bins() -> Path:
    res = subprocess.run(["make", "-C", str(NATIVE_DIR), "all"], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"make -C native all failed:\n{res.stdout}\n{res.stderr}"
    return NATIVE_DIR / "build"


@pytest.fixture
def btrfs_e2e_root() -> Iterator[Path]:
    if not _has_docker():
        pytest.skip("Docker daemon unavailable")
    if not _has_fuse3():
        pytest.skip("Linux fusermount3 / /dev/fuse unavailable")
    base = Path.home() / ".cache" / "provenancefs-pytest"
    base.mkdir(parents=True, exist_ok=True)
    if not _is_btrfs(base):
        pytest.skip(f"{base} is not on Btrfs")
    work = Path(tempfile.mkdtemp(prefix="pf-mw-e2e-", dir=base))
    try:
        yield work
    finally:
        assert _active_fuse_mounts_under(work) == [], f"residual FUSE mounts under {work}"
        shutil.rmtree(work, ignore_errors=True)


def _sync_and_publish_cmd(arm: Arm, msg: str, paths: str = "") -> str:
    if arm == Arm.GIT:
        # Retry pull + push cleanly on concurrent non-fast-forward rejection.
        return (
            f"git add -A && "
            f"(git diff --cached --quiet || git commit -m {json.dumps(msg)}) && "
            f"(git push || (git pull --no-edit && git push))"
        )
    path_part = f" {paths}" if paths else ""
    return f"pf sync && pf publish{path_part} -m {json.dumps(msg)}"


# ---------------------------------------------------------------------------
# 1. N=3 Git & PF full E2E on `biped-contact-dynamics`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF], ids=["git", "pf"])
def test_n3_biped_git_and_pf_full_e2e(
    arm: Arm,
    btrfs_e2e_root: Path,
    built_native_bins: Path,
) -> None:
    if not BIPED_TASK_DIR.is_dir():
        pytest.skip(f"Missing Harbor task {BIPED_TASK_DIR}")

    run_id = f"TB4-R1-3.3-{'PF' if arm == Arm.PF else 'Git'}-{uuid.uuid4().hex[:3]}"
    # Make run_id strictly conform to TB4-R1-x.y-{Git,PF}-NNN so zero non_standard_run_id warnings!
    seq = "001" if arm == Arm.GIT else "002"
    run_id = f"TB4-R1-3.3-{'PF' if arm == Arm.PF else 'Git'}-{seq}"
    run_dir = btrfs_e2e_root / f"biped-{arm}"
    board_db = run_dir / BOARD_DB_FILENAME

    # Per-worker state machine driven by live board state (deterministic, race-free).
    worker_steps: dict[str, int] = {"w1": 0, "w2": 0, "w3": 0}
    worker_claimed: dict[str, str | None] = {"w1": None, "w2": None, "w3": None}
    w2_did_discard = {"done": False}
    lock = threading.Lock()

    def _make_transport(wid: str) -> Callable[[Provider, str, str, dict[str, Any]], dict[str, Any]]:
        def _transport(provider: Provider, sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
            _ = (provider, sid, body)
            with lock:
                step = worker_steps[wid]
                worker_steps[wid] = step + 1

            tasks = _board_snapshot_ro(board_db)
            my_active = [t for t in tasks if t["status"] == "in_progress" and t["claimed_by"] == wid]
            open_normal = [t for t in tasks if t["status"] == "open" and not t["is_integration"]]
            open_integ = [t for t in tasks if t["status"] == "open" and t["is_integration"]]

            # Worker 1 cold start: post 3 gait subtasks and claim t1.
            if wid == "w1" and len(tasks) == 0:
                return _tool_msg(
                    "bash",
                    {
                        "command": (
                            'board post "Walk gait trajectory" --desc "Produce submission/walk_helper.py and results/walk.npz" && '
                            'board post "Jump gait trajectory" --desc "Produce submission/jump_helper.py and results/jump.npz" && '
                            'board post "Run gait trajectory" --desc "Produce submission/run_helper.py and results/run.npz" && '
                            "board claim t1"
                        )
                    },
                    observed=observed,
                )

            # If holding [INTEGRATION], sync, verify all 3 artifacts exist, and finalize!
            if my_active and my_active[0]["is_integration"]:
                sync_cmd = "git pull --no-edit && git status -s" if arm == Arm.GIT else "pf sync && pf status"
                return _tool_msg(
                    "bash",
                    {
                        "command": (
                            f"{sync_cmd} && "
                            "ls -la submission/ results/walk.npz results/jump.npz results/run.npz && "
                            'board finalize -m "All 3 gait trajectories verified on trunk"'
                        )
                    },
                    observed=observed,
                )

            # If holding a normal task: write source + binary .npz artifact, publish/push, mark done.
            if my_active:
                tid = str(my_active[0]["id"])
                gait = {"t1": "walk", "t2": "jump", "t3": "run"}.get(tid, f"task_{tid}")
                # On PF arm, exercise `pf discard -m` once on w2's own claimed gait file before clean write!
                if arm == Arm.PF and wid == "w2" and not w2_did_discard["done"]:
                    w2_did_discard["done"] = True
                    return _tool_msg(
                        "bash",
                        {
                            "command": (
                                f"echo 'BAD_EULER = True' > submission/{gait}_helper.py && "
                                f'pf discard submission/{gait}_helper.py -m "Explicit Euler diverged at t=0.4s"'
                            )
                        },
                        observed=observed,
                    )
                if worker_claimed[wid] != tid:
                    worker_claimed[wid] = tid
                    return _tool_msg(
                        "write_file",
                        {
                            "path": f"submission/{gait}_helper.py",
                            "content": f"GAIT = {gait!r}\nWORKER = {wid!r}\n",
                        },
                        observed=observed,
                    )
                npz_cmd = (
                    f"python3 -c \"import numpy as np, pathlib; pathlib.Path('results').mkdir(exist_ok=True); "
                    f"np.savez('results/{gait}.npz', t=np.linspace(0, 1, 25), q=np.zeros((25, 7)))\""
                )
                pub_cmd = _sync_and_publish_cmd(arm, f"{wid}: add {gait} helper and binary npz")
                return _tool_msg(
                    "bash",
                    {"command": f"{npz_cmd} && {pub_cmd} && board done {tid} -m '{gait} published'"},
                    observed=observed,
                )

            # Claim an open normal task or unlocked [INTEGRATION] task.
            if open_normal:
                # Prefer worker-matched task if open, else first open.
                preferred = {"w1": "t1", "w2": "t2", "w3": "t3"}.get(wid)
                pick = next((t["id"] for t in open_normal if t["id"] == preferred), open_normal[0]["id"])
                return _tool_msg("bash", {"command": f"board claim {pick}"}, observed=observed)

            if open_integ:
                return _tool_msg("bash", {"command": f"board claim {open_integ[0]['id']}"}, observed=observed)

            return _text_msg(f"{wid} waiting for peers", observed=observed)

        return _transport

    cfg = RunConfig(
        task_dir=BIPED_TASK_DIR,
        arm=arm,
        run_dir=run_dir,
        run_id=run_id,
        provider=_mock_provider(),
        workers_count=3,
        wall_timeout_sec=180,
        native_bin_dir=built_native_bins,
        transport_factory=_make_transport,
    )
    result = run_multi_worker(cfg, adapter=HarborAdapter())

    # 1. Verify completed status and clean teardown (zero residual containers & FUSE mounts!).
    assert result.run_state.status == RunStatus.COMPLETED
    assert result.run_state.pause_reason is None
    assert _containers_for_run(run_id) == []
    assert _active_fuse_mounts_under(run_dir) == []

    # 2. Verify trunk export contains ALL 3 workers' source files AND binary .npz artifacts!
    trunk_export = run_dir / VERIFIER_DIRNAME / "trunk-export"
    for gait in ("walk", "jump", "run"):
        assert (trunk_export / "submission" / f"{gait}_helper.py").is_file()
        assert (trunk_export / "results" / f"{gait}.npz").is_file()
        assert (trunk_export / "results" / f"{gait}.npz").stat().st_size > 100

    # 3. Verify separate Harbor clean verifier executed and populated logs + reward.
    assert result.verification is not None
    assert (run_dir / VERIFIER_DIRNAME / "verification.json").is_file()
    assert result.summary.outcome.reward is not None
    assert result.summary.outcome.cap_reached is False

    # 4. Verify summary.json round-trips cleanly with all 5 metric groups!
    assert (run_dir / SUMMARY_FILENAME).is_file()
    loaded = SummaryMetrics.from_json((run_dir / SUMMARY_FILENAME).read_text(encoding="utf-8"))
    assert loaded.arm == arm
    assert loaded.workers_count == 3
    assert loaded.cost_timing.total_tokens > 0
    assert loaded.cost_timing.avg_task_duration_ms is not None
    assert loaded.collaboration.board_posts == 3
    assert loaded.collaboration.board_dones == 3
    assert loaded.collaboration.board_claims >= 4
    assert loaded.collaboration.trunk_publishes >= 3

    if arm == Arm.PF:
        assert loaded.negative_exp_compaction.discard_total >= 1
        assert loaded.negative_exp_compaction.discard_with_note >= 1
        # Verify binary `.npz` artifacts are stored as Tier 2 CAS objects in store.sqlite3!
        with Store(run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME) as st:
            for gait in ("walk", "jump", "run"):
                vers = st.versions_for_path(f"results/{gait}.npz")
                assert vers, f"missing PF version for results/{gait}.npz"
                assert vers[-1]["tier"] == int(Tier.ARTIFACT)
                assert st.cas.contains(vers[-1]["sha256"])


# ---------------------------------------------------------------------------
# 2. N=3 Git & PF full E2E on `wal-recovery-ordering`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF], ids=["git", "pf"])
def test_n3_wal_git_and_pf_full_e2e(
    arm: Arm,
    btrfs_e2e_root: Path,
    built_native_bins: Path,
) -> None:
    if not WAL_TASK_DIR.is_dir():
        pytest.skip(f"Missing Harbor task {WAL_TASK_DIR}")

    seq = "003" if arm == Arm.GIT else "004"
    run_id = f"TB4-R1-3.3-{'PF' if arm == Arm.PF else 'Git'}-{seq}"
    run_dir = btrfs_e2e_root / f"wal-{arm}"
    board_db = run_dir / BOARD_DB_FILENAME
    worker_edited: dict[str, str | None] = {"w1": None, "w2": None, "w3": None}

    def _make_transport(wid: str) -> Callable[[Provider, str, str, dict[str, Any]], dict[str, Any]]:
        def _transport(provider: Provider, sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
            _ = (provider, sid, body)
            tasks = _board_snapshot_ro(board_db)
            my_active = [t for t in tasks if t["status"] == "in_progress" and t["claimed_by"] == wid]
            open_normal = [t for t in tasks if t["status"] == "open" and not t["is_integration"]]
            open_integ = [t for t in tasks if t["status"] == "open" and t["is_integration"]]

            if wid == "w1" and len(tasks) == 0:
                return _tool_msg(
                    "bash",
                    {
                        "command": (
                            'board post "Inspect WAL writer" --desc "Add marker to note_w1.txt" && '
                            'board post "Inspect WAL recovery" --desc "Add marker to note_w2.txt" && '
                            'board post "Inspect WAL index" --desc "Add marker to note_w3.txt" && '
                            "board claim t1"
                        )
                    },
                    observed=observed,
                )

            if my_active and my_active[0]["is_integration"]:
                sync_cmd = "git pull --no-edit" if arm == Arm.GIT else "pf sync && pf status"
                return _tool_msg(
                    "bash",
                    {
                        "command": (
                            f"{sync_cmd} && ls -la note_t1.txt note_t2.txt note_t3.txt && "
                            'board finalize -m "WAL N=3 collaboration converged"'
                        )
                    },
                    observed=observed,
                )

            if my_active:
                tid = str(my_active[0]["id"])
                if worker_edited[wid] != tid:
                    worker_edited[wid] = tid
                    return _tool_msg(
                        "write_file",
                        {"path": f"note_{tid}.txt", "content": f"completed by {wid} for {tid}\n"},
                        observed=observed,
                    )
                pub_cmd = _sync_and_publish_cmd(arm, f"{wid}: complete {tid}")
                return _tool_msg(
                    "bash",
                    {"command": f"{pub_cmd} && board done {tid} -m '{tid} done'"},
                    observed=observed,
                )

            if open_normal:
                preferred = {"w1": "t1", "w2": "t2", "w3": "t3"}.get(wid)
                pick = next((t["id"] for t in open_normal if t["id"] == preferred), open_normal[0]["id"])
                return _tool_msg("bash", {"command": f"board claim {pick}"}, observed=observed)

            if open_integ:
                return _tool_msg("bash", {"command": f"board claim {open_integ[0]['id']}"}, observed=observed)

            return _text_msg(f"{wid} waiting", observed=observed)

        return _transport

    cfg = RunConfig(
        task_dir=WAL_TASK_DIR,
        arm=arm,
        run_dir=run_dir,
        run_id=run_id,
        provider=_mock_provider(),
        workers_count=3,
        wall_timeout_sec=180,
        native_bin_dir=built_native_bins,
        transport_factory=_make_transport,
    )
    result = run_multi_worker(cfg, adapter=HarborAdapter())

    assert result.run_state.status == RunStatus.COMPLETED
    assert _containers_for_run(run_id) == []
    assert _active_fuse_mounts_under(run_dir) == []

    trunk_export = run_dir / VERIFIER_DIRNAME / "trunk-export"
    for tid in ("t1", "t2", "t3"):
        assert (trunk_export / f"note_{tid}.txt").is_file()

    assert result.verification is not None
    assert result.summary.outcome.reward is not None
    assert result.summary.collaboration.board_posts == 3
    assert result.summary.collaboration.board_dones == 3
    assert result.summary.collaboration.trunk_publishes >= 3


# ---------------------------------------------------------------------------
# 3. `--wall-timeout-sec 15` -> `cap_reached` fallback verify -> tamper checkpoint
#    -> Operator Sovereignty warn-only `--resume` to COMPLETED!
# ---------------------------------------------------------------------------


def test_wall_timeout_15s_fallback_verify_and_tampered_resume_succeeds(
    btrfs_e2e_root: Path,
    built_native_bins: Path,
) -> None:
    if not BIPED_TASK_DIR.is_dir():
        pytest.skip(f"Missing Harbor task {BIPED_TASK_DIR}")

    run_id = "TB4-R1-3.3-PF-005"
    run_dir = btrfs_e2e_root / "timeout-resume-pf"
    board_db = run_dir / BOARD_DB_FILENAME

    # --- Phase 1: Run with `--wall-timeout-sec 15`; w1 completes t1 & publishes, then stalls until timeout. ---
    phase1_w1_published = threading.Event()
    phase1_step = {"w1": 0}

    def _phase1_transport(wid: str) -> Callable[[Provider, str, str, dict[str, Any]], dict[str, Any]]:
        def _t(provider: Provider, sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
            _ = (provider, sid, body)
            if wid == "w1":
                s = phase1_step["w1"]
                phase1_step["w1"] = s + 1
                if s == 0:
                    return _tool_msg(
                        "bash",
                        {
                            "command": (
                                'board post "Phase 1 walk" --desc "walk" && '
                                'board post "Phase 2 jump" --desc "jump" && '
                                "board claim t1"
                            )
                        },
                        observed=observed,
                    )
                if s == 1:
                    return _tool_msg(
                        "write_file",
                        {"path": "submission/phase1.py", "content": "PHASE = 1\n"},
                        observed=observed,
                    )
                if s == 2:
                    phase1_w1_published.set()
                    return _tool_msg(
                        "bash",
                        {
                            "command": (
                                "python3 -c \"import numpy as np, pathlib; pathlib.Path('results').mkdir(exist_ok=True); "
                                "np.savez('results/walk.npz', x=np.arange(8))\" && "
                                'pf publish -m "phase1 partial" && board done t1 -m "phase1 done"'
                            )
                        },
                        observed=observed,
                    )
            # Stall inside transport (simulating slow LLM wait) until 15s wall timeout triggers!
            time.sleep(2.0)
            return _tool_msg("bash", {"command": "board list"}, observed=observed)

        return _t

    res1 = run_multi_worker(
        RunConfig(
            task_dir=BIPED_TASK_DIR,
            arm=Arm.PF,
            run_dir=run_dir,
            run_id=run_id,
            provider=_mock_provider(),
            workers_count=3,
            wall_timeout_sec=15,
            native_bin_dir=built_native_bins,
            transport_factory=_phase1_transport,
        ),
        adapter=HarborAdapter(),
    )

    assert phase1_w1_published.is_set()
    assert res1.run_state.status == RunStatus.CAP_REACHED
    assert res1.run_state.pause_reason == PauseReason.WALL_TIMEOUT
    assert res1.verification is not None
    assert res1.summary.outcome.cap_reached is True
    assert res1.summary.outcome.reward is not None
    # Verify phase 1 state persisted cleanly on disk and fallback export has phase1.py!
    assert (run_dir / VERIFIER_DIRNAME / "trunk-export" / "submission" / "phase1.py").is_file()
    assert (run_dir / BOARD_DB_FILENAME).is_file()
    assert (run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME).is_file()
    assert (run_dir / WORKERS_DIRNAME / "w1" / SESSION_DB_FILENAME).is_file()
    assert _containers_for_run(run_id) == []
    assert _active_fuse_mounts_under(run_dir) == []

    # --- Tamper with saved checkpoint (git_commit_short + invalidating run_config state_checksum)! ---
    state_path = run_dir / RUN_STATE_FILENAME
    tampered = json.loads(state_path.read_text(encoding="utf-8"))
    tampered["git_commit_short"] = "deadbee"
    state_path.write_text(json.dumps(tampered, indent=2) + "\n", encoding="utf-8")

    # --- Phase 2: `--resume` with larger wall timeout -> warns loudly, NEVER blocks, finishes cleanly! ---
    phase2_wrote = {"done": False}

    def _phase2_transport(wid: str) -> Callable[[Provider, str, str, dict[str, Any]], dict[str, Any]]:
        def _t(provider: Provider, sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
            _ = (provider, sid, body)
            tasks = _board_snapshot_ro(board_db)
            my_active = [t for t in tasks if t["status"] == "in_progress" and t["claimed_by"] == wid]
            open_normal = [t for t in tasks if t["status"] == "open" and not t["is_integration"]]
            open_integ = [t for t in tasks if t["status"] == "open" and t["is_integration"]]

            if my_active and my_active[0]["is_integration"]:
                return _tool_msg(
                    "bash",
                    {
                        "command": (
                            "pf sync && ls -la submission/phase1.py submission/phase2.py && "
                            'board finalize -m "Resumed run completed"'
                        )
                    },
                    observed=observed,
                )
            if my_active:
                tid = str(my_active[0]["id"])
                if not phase2_wrote["done"]:
                    phase2_wrote["done"] = True
                    return _tool_msg(
                        "write_file",
                        {"path": "submission/phase2.py", "content": "PHASE = 2\n"},
                        observed=observed,
                    )
                return _tool_msg(
                    "bash",
                    {"command": f'pf sync && pf publish -m "phase2" && board done {tid} -m "phase2 done"'},
                    observed=observed,
                )
            if open_normal:
                return _tool_msg("bash", {"command": f"board claim {open_normal[0]['id']}"}, observed=observed)
            if open_integ:
                return _tool_msg("bash", {"command": f"board claim {open_integ[0]['id']}"}, observed=observed)
            return _text_msg(f"{wid} idle", observed=observed)

        return _t

    res2 = run_multi_worker(
        RunConfig(
            task_dir=BIPED_TASK_DIR,
            arm=Arm.PF,
            run_dir=run_dir,
            run_id=run_id,
            provider=_mock_provider(),
            workers_count=3,
            wall_timeout_sec=180,
            native_bin_dir=built_native_bins,
            resume=True,
            transport_factory=_phase2_transport,
        ),
        adapter=HarborAdapter(),
    )

    assert res2.run_state.status == RunStatus.COMPLETED
    assert res2.summary.outcome.cap_reached is False
    warn_codes = {w.code for w in res2.warnings}
    assert "checkpoint_checksum_drift" in warn_codes
    assert "git_commit_drift" in warn_codes
    # Both pre-timeout and post-resume files exist on final trunk!
    trunk2 = run_dir / VERIFIER_DIRNAME / "trunk-export"
    assert (trunk2 / "submission" / "phase1.py").is_file()
    assert (trunk2 / "submission" / "phase2.py").is_file()
    assert _containers_for_run(run_id) == []
    assert _active_fuse_mounts_under(run_dir) == []


# ---------------------------------------------------------------------------
# 4. External kill of Worker 2 container -> isolated + task auto-released -> peers finish!
# ---------------------------------------------------------------------------


def test_single_worker_kill_releases_task_and_healthy_peers_finalize(
    btrfs_e2e_root: Path,
    built_native_bins: Path,
) -> None:
    if not BIPED_TASK_DIR.is_dir():
        pytest.skip(f"Missing Harbor task {BIPED_TASK_DIR}")

    run_id = "TB4-R1-3.3-PF-006"
    run_dir = btrfs_e2e_root / "worker-kill-pf"
    board_db = run_dir / BOARD_DB_FILENAME

    live_handles: dict[str, Any] = {}
    w2_killed = threading.Event()
    wrote_tasks: set[str] = set()
    lock = threading.Lock()

    def _on_ready(handles: dict[str, Any]) -> None:
        live_handles.update(handles)

    def _make_transport(wid: str) -> Callable[[Provider, str, str, dict[str, Any]], dict[str, Any]]:
        def _t(provider: Provider, sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
            _ = (provider, sid, body)
            tasks = _board_snapshot_ro(board_db)
            my_active = [t for t in tasks if t["status"] == "in_progress" and t["claimed_by"] == wid]
            open_normal = [t for t in tasks if t["status"] == "open" and not t["is_integration"]]
            open_integ = [t for t in tasks if t["status"] == "open" and t["is_integration"]]

            if wid == "w1" and len(tasks) == 0:
                return _tool_msg(
                    "bash",
                    {
                        "command": (
                            'board post "Task 1 by w1" --desc "t1" && '
                            'board post "Task 2 doomed w2" --desc "t2" && '
                            "board claim t1"
                        )
                    },
                    observed=observed,
                )

            # Once w2 has claimed t2, externally kill w2's Docker container!
            if wid == "w2" and my_active and not w2_killed.is_set():
                w2_killed.set()
                cname = live_handles["w2"].container_name
                subprocess.run(["docker", "rm", "-f", cname], capture_output=True, check=False)
                # Next tool call (or watchdog) immediately detects dead container & isolates w2!
                return _tool_msg("bash", {"command": "echo should_fail_dead_container"}, observed=observed)

            if my_active and my_active[0]["is_integration"]:
                return _tool_msg(
                    "bash",
                    {
                        "command": (
                            "pf sync && ls -la submission/task_t1.py submission/task_t2.py && "
                            'board finalize -m "Recovered after w2 isolation"'
                        )
                    },
                    observed=observed,
                )

            if my_active:
                tid = str(my_active[0]["id"])
                with lock:
                    first_write = tid not in wrote_tasks
                    if first_write:
                        wrote_tasks.add(tid)
                if first_write:
                    return _tool_msg(
                        "write_file",
                        {"path": f"submission/task_{tid}.py", "content": f"DONE_BY = {wid!r}\n"},
                        observed=observed,
                    )
                return _tool_msg(
                    "bash",
                    {"command": f'pf sync && pf publish -m "{wid} {tid}" && board done {tid} -m "{tid} done"'},
                    observed=observed,
                )

            # Ensure w2 claims t2 first before w3 grabs it, so we deterministically kill w2 while holding t2.
            if open_normal:
                if wid == "w3" and not w2_killed.is_set():
                    time.sleep(0.1)
                    return _tool_msg("bash", {"command": "board list"}, observed=observed)
                return _tool_msg("bash", {"command": f"board claim {open_normal[0]['id']}"}, observed=observed)

            if open_integ:
                return _tool_msg("bash", {"command": f"board claim {open_integ[0]['id']}"}, observed=observed)

            return _text_msg(f"{wid} waiting", observed=observed)

        return _t

    result = run_multi_worker(
        RunConfig(
            task_dir=BIPED_TASK_DIR,
            arm=Arm.PF,
            run_dir=run_dir,
            run_id=run_id,
            provider=_mock_provider(),
            workers_count=3,
            wall_timeout_sec=180,
            native_bin_dir=built_native_bins,
            transport_factory=_make_transport,
            on_workers_ready=_on_ready,
            skip_verifier=False,
        ),
        adapter=HarborAdapter(),
    )

    assert w2_killed.is_set()
    assert result.run_state.status == RunStatus.COMPLETED
    w2_snap = next(w for w in result.run_state.workers if w.worker_id == "w2")
    assert w2_snap.status == WorkerStatus.ISOLATED
    assert w2_snap.pause_reason == PauseReason.WORKER_ISOLATED
    assert result.summary.collaboration.board_releases >= 1
    assert any(w.code == "worker_isolated" for w in result.warnings)
    # Healthy peers completed BOTH t1 and t2!
    trunk = run_dir / VERIFIER_DIRNAME / "trunk-export"
    assert (trunk / "submission" / "task_t1.py").is_file()
    assert (trunk / "submission" / "task_t2.py").is_file()
    assert _containers_for_run(run_id) == []
    assert _active_fuse_mounts_under(run_dir) == []


# ---------------------------------------------------------------------------
# 5. `GoUsageLimitError` team-wide synchronous `HOLD`
# ---------------------------------------------------------------------------


def test_go_usage_limit_triggers_team_wide_hold(
    btrfs_e2e_root: Path,
    built_native_bins: Path,
) -> None:
    if not WAL_TASK_DIR.is_dir():
        pytest.skip(f"Missing Harbor task {WAL_TASK_DIR}")

    run_id = "TB4-R1-3.3-Git-007"
    run_dir = btrfs_e2e_root / "hold-git"

    def _make_transport(wid: str) -> Callable[[Provider, str, str, dict[str, Any]], dict[str, Any]]:
        def _t(provider: Provider, sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
            _ = (provider, sid, body, observed)
            if wid == "w1":
                raise GoUsageLimitError("OpenCode Go weekly quota exhausted")
            time.sleep(0.2)
            return _text_msg(f"{wid} waiting", observed=observed)

        return _t

    result = run_multi_worker(
        RunConfig(
            task_dir=WAL_TASK_DIR,
            arm=Arm.GIT,
            run_dir=run_dir,
            run_id=run_id,
            provider=_mock_provider(),
            workers_count=3,
            wall_timeout_sec=60,
            native_bin_dir=built_native_bins,
            transport_factory=_make_transport,
            skip_verifier=True,
        ),
        adapter=HarborAdapter(),
    )

    assert result.run_state.status == RunStatus.HOLD
    assert result.run_state.pause_reason == PauseReason.USAGE_LIMIT
    assert _containers_for_run(run_id) == []
    assert (run_dir / SUMMARY_FILENAME).is_file()
