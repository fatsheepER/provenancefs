"""TB4-R3-4.5 comprehensive model-free test suite for same-team multi-step progression.

Covers all three verification layers with zero paid LLM calls:
1. Layer 1 (Unit / Host-Only Core & Board Primitives):
   - `Store.commit_trunk_overlay()` (Tier 1/2/3, symlinks, `.gitkeep`/`.git` skips,
     no-op/idempotency, `session=NULL`, and `metrics.py` non-inflation).
   - `GitRuntime.apply_step_workdir()` & `PFRuntime.apply_step_workdir()` symmetry
     (no-op, clean fast-forward, unrelated WIP preservation, colliding-draft rollback,
     plus N=1 MT-01 overwrite symmetry via `apply_single_{git,pf}_step_workdir()`).
   - `FreeCollabBoardService.open_next_step(..., advance_cursors=True)` step isolation,
     stale Step 1 epoch rejection, inherited Step 1 notes, and non-bouncing Step 2 waits.
   - Compaction continuity via `build_pinned_step_context()` + `compact_tier2()`.
2. Layer 2 (Model-Free 4-Arm Multi-Step Progression: `{N=1, N=3} × {Git, PF}`):
   - Synthetic 3-step Harbor 1.4 fixture with non-empty incremental `workdir/` on Steps 1–3.
   - Full 4-arm consecutive 3-step progression with MT-06 fail-continue (`[1.0, 0.0, 1.0]`),
     `min_reward` early-stop, zero future-step / solution / tests leakage across EVERY
     persisted model request in `session.sqlite3`, preserved sessions/Git commits/PF
     publications/board notes, immutable per-step snapshots without top-level `.git`,
     zero cross-arm contamination, and CLI `--max-steps` parsing & forwarding.
3. Layer 3 (Real Docker + Real `libfuse3` + Real `GitRpcServer` + Real `libstorage`):
   - Real 4-arm synthetic non-empty `workdir/` progression on cached
     `swe-milestone-preflight/busybox:1.37.0` with real C11 `pf`/`board`/`pf-fsop`/`pf-trace`.
   - Real `libstorage-gopath-to-go1.25` 2-step progression (`max_steps=2`) across all 4 arms
     on cached `pf-harbor-agent/libstorage-gopath-to-go1.25:84c4dd21527c`, proving real seed
     extraction, `workdir_dir=None` no-op transition, `su builder` (uid 1001) read/exec access
     in Steps 1 & 2, exact Step 1/2 instructions with zero Step 3–8 leakage, and zero residual
     containers or FUSE mounts.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import sqlite3
import stat
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import pf_runner.cli as cli_mod
import pf_runner.git_runtime as git_rt_mod
import pf_runner.orchestrator as orch_mod
import pf_runner.pf_runtime as pf_rt_mod
import pf_runner.single_agent as single_mod
from pf_core.contracts import STORE_DB_FILENAME
from pf_core.mount import MountedSession
from pf_core.publication import publish, sync, sync_session_overlay
from pf_core.store import Store
from pf_core.view import View
from pf_plugins.harbor.adapter import HarborAdapter
from pf_plugins.harbor.artifacts import compute_workspace_manifest_digest
from pf_plugins.harbor.docker import ImageRuntimeInfo
from pf_plugins.harbor.results import VerificationResult
from pf_plugins.harbor.spec import MultiStepSpec
from pf_runner.board import FreeCollabBoardService, dispatch_board_cli
from pf_runner.compaction import compact_tier2
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    DEFAULT_COMPACT_TAIL_TOKENS,
    PF_STATE_DIRNAME,
    RUN_STATE_FILENAME,
    SESSION_DB_FILENAME,
    SUMMARY_FILENAME,
    VERIFIER_DIRNAME,
    WORKERS_DIRNAME,
    Arm,
    MemberLogicalState,
    RunMode,
    RunState,
    RunStatus,
    SummaryMetrics,
    build_multi_step_summary,
)
from pf_runner.free_board import FreeBoardError
from pf_runner.git_runtime import (
    GIT_STATE_DIRNAME,
    GitRuntime,
    GitWorkerHandle,
    apply_single_git_step_workdir,
)
from pf_runner.host_provider import GoUsageLimitError, Provider
from pf_runner.ledger import resolve_attempt_model_inputs
from pf_runner.level1_prompts import (
    ORIGINAL_TASK_HEADER,
    build_free_collab_step_prompt,
    build_free_collab_task_prompt,
    build_pinned_step_context,
    build_single_step_prompt,
    build_single_task_prompt,
)
from pf_runner.metrics import collect_summary_metrics
from pf_runner.orchestrator import MultiWorkerOrchestrator, RunConfig, RunResult
from pf_runner.pf_runtime import (
    PFRuntime,
    apply_single_pf_step_workdir,
    materialize_pf_session,
)
from pf_runner.single_agent import (
    FINAL_WORKSPACE_DIRNAME,
    SingleAgentConfig,
    SingleAgentResult,
    _SingleAgentRunner,
)

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_BUILD_DIR = REPO_ROOT / "native" / "build"
MULTI_STEP_SWE_REPO = REPO_ROOT.parent / "Multi-step-SWE"
LIBSTORAGE_TASK_DIR = MULTI_STEP_SWE_REPO / "tasks" / "libstorage-gopath-to-go1.25"
PYTHONLESS_IMAGE = "swe-milestone-preflight/busybox:1.37.0"
LIBSTORAGE_IMAGE = "pf-harbor-agent/libstorage-gopath-to-go1.25:84c4dd21527c"

# Sentinel tokens for strict leakage assertions in synthetic 3-step Harbor 1.4 tests.
STEP1_INSTR_SENTINEL = "SENTINEL_STEP1_INSTR_ALPHA_901"
STEP2_INSTR_SENTINEL = "SENTINEL_STEP2_INSTR_BETA_902"
STEP3_INSTR_SENTINEL = "SENTINEL_STEP3_INSTR_GAMMA_903"
STEP2_WORKDIR_SENTINEL = "SENTINEL_WORKDIR_STEP2_DOC_702"
STEP3_WORKDIR_SENTINEL = "SENTINEL_WORKDIR_STEP3_DOC_703"
STEP1_SOL_SENTINEL = "SENTINEL_SOLUTION_STEP1_SECRET"
STEP2_SOL_SENTINEL = "SENTINEL_SOLUTION_STEP2_SECRET"
STEP3_SOL_SENTINEL = "SENTINEL_SOLUTION_STEP3_SECRET"
STEP1_TEST_SENTINEL = "SENTINEL_TESTS_STEP1_SECRET"
STEP2_TEST_SENTINEL = "SENTINEL_TESTS_STEP2_SECRET"
STEP3_TEST_SENTINEL = "SENTINEL_TESTS_STEP3_SECRET"

# Future-step sentinels for real libstorage-gopath-to-go1.25 (Steps 3..8 must never leak when max_steps=2).
LIBSTORAGE_FUTURE_STEP_SENTINELS = (
    "03-error-wrapping",
    "errors that can be asked what they are",
    "04-generics-and-stdlib",
    "one declaration where the tree keeps six",
    "05-go122-runtime-and-slog",
    "06-range-over-func-iterators",
    "07-rooted-fs-and-simulated-time",
    "08-leak-and-race-hardening",
)


# ---------------------------------------------------------------------------
# Host capability & cleanup helpers (mirroring Stage 2 acceptance suite)
# ---------------------------------------------------------------------------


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


def _dummy_provider(model: str = "mock-tb4-r3-45") -> Provider:
    return Provider(
        provider="mock",
        model=model,
        endpoint="http://127.0.0.1:9/v1/chat/completions",
        api_key_env="MOCK_KEY",
        protocol="chat_completions",
        token_fuse=50_000_000,
        allow_insecure_local=True,
    )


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
    return {"role": "assistant", "content": text, "tool_calls": []}


def _git_commit_count(repo_dir: Path, ref: str = "refs/heads/main") -> int:
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-list", "--count", ref],
        capture_output=True,
        text=True,
        check=True,
    )
    return int(proc.stdout.strip())


def _pf_publication_and_version_counts(store_db: Path) -> tuple[int, int]:
    with sqlite3.connect(f"file:{store_db}?mode=ro", uri=True) as con:
        pubs = int(con.execute("SELECT COUNT(*) FROM publications").fetchone()[0])
        vers = int(con.execute("SELECT COUNT(*) FROM versions").fetchone()[0])
    return pubs, vers


def _write_pf_draft(store: Store, session_id: str, relpath: str, data: str | bytes, *, mode: int = 0o644) -> None:
    """Write a private draft into a PF session via `View` (host-only, no FUSE mount needed)."""
    raw = data.encode("utf-8") if isinstance(data, str) else data
    view = View(store, session_id)
    pid = os.getpid()
    try:
        view.node(relpath)
        exists = True
    except OSError:
        exists = False
    if not exists:
        parts = relpath.split("/")[:-1]
        cur = ""
        for part in parts:
            cur = f"{cur}/{part}" if cur else part
            try:
                view.node(cur)
            except OSError:
                view.create(cur, stat.S_IFDIR | 0o755, pid)
        fh = view.create(relpath, stat.S_IFREG | mode, pid)
    else:
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, pid)
    view.write(fh, raw, 0, pid)
    view.release(fh, pid)
    if not view.in_command:
        view.freeze_all()


def _read_pf_session_text(store: Store, session_id: str, relpath: str) -> str:
    """Read a tracked file from a PF session's current snapshot."""
    rows = store.snapshot(session_id)
    by_path = {str(r["path"]): r for r in rows}
    assert relpath in by_path, f"Path {relpath!r} not in session {session_id!r} snapshot: {sorted(by_path)}"
    return store.read_version_bytes(int(by_path[relpath]["version_id"])).decode("utf-8")


def _extract_worker_attempt_records(run_dir: Path, worker_ids: Sequence[str]) -> dict[str, list[dict[str, Any]]]:
    """Read EVERY persisted model request in `session.sqlite3` via `resolve_attempt_model_inputs`."""
    out: dict[str, list[dict[str, Any]]] = {}
    for wid in worker_ids:
        sess_db = run_dir / WORKERS_DIRNAME / wid / SESSION_DB_FILENAME
        assert sess_db.is_file(), f"Missing session DB for {wid}: {sess_db}"
        with sqlite3.connect(f"file:{sess_db}?mode=ro", uri=True) as conn:
            conn.row_factory = sqlite3.Row
            cp_row = conn.execute("SELECT state FROM checkpoint WHERE id = 1").fetchone()
            assert cp_row is not None, f"Missing checkpoint row in {sess_db}"
            cp_state = json.loads(str(cp_row["state"]))
            session_id = str(cp_state.get("session_id") or wid)
            rows = conn.execute(
                "SELECT id, logical_id, status, purpose FROM attempts ORDER BY id ASC"
            ).fetchall()
        records: list[dict[str, Any]] = []
        for row in rows:
            resolved = resolve_attempt_model_inputs(sess_db, int(row["id"]))
            assert resolved is not None, f"Failed to resolve model inputs for {wid} attempt {row['id']}"
            messages = list(resolved.get("messages") or [])
            records.append(
                {
                    "attempt_id": int(row["id"]),
                    "logical_id": str(row["logical_id"]),
                    "status": str(row["status"]),
                    "purpose": str(row["purpose"]),
                    "session_id": session_id,
                    "messages_count": len(messages),
                    "messages": messages,
                    "blob": json.dumps(messages, ensure_ascii=False),
                }
            )
        out[wid] = records
    return out


def _assert_tree_contains_no_tokens(tree_dir: Path, forbidden: Sequence[str]) -> None:
    """Assert no regular file name or UTF-8 text content under `tree_dir` leaks `forbidden` tokens."""
    for p in sorted(tree_dir.rglob("*")):
        rel = p.relative_to(tree_dir).as_posix()
        for tok in forbidden:
            assert tok not in rel, f"Forbidden token {tok!r} leaked in path {rel!r} under {tree_dir}"
        if p.is_file() and not p.is_symlink():
            text = p.read_bytes().decode("utf-8", errors="ignore")
            for tok in forbidden:
                assert tok not in text, f"Forbidden token {tok!r} leaked in file {p}"


def _create_synthetic_3step_harbor_task(
    root: Path,
    *,
    slug: str = "synth-3step-workdir",
    step2_min_reward: float | None = None,
) -> Path:
    """Create a genuine Harbor `schema_version = "1.4"` 3-step task with non-empty `workdir/` on Steps 1–3."""
    task_dir = root / slug
    env_dir = task_dir / "environment"
    env_dir.mkdir(parents=True, exist_ok=True)
    (env_dir / "Dockerfile").write_text("FROM scratch\nWORKDIR /app\n", encoding="utf-8")

    step2_min_line = f"min_reward = {step2_min_reward}\n" if step2_min_reward is not None else ""
    (task_dir / "task.toml").write_text(
        'schema_version = "1.4"\n'
        'multi_step_reward_strategy = "mean"\n'
        "artifacts = []\n\n"
        "[task]\n"
        f'name = "{slug}"\n'
        'version = "1.0.0"\n\n'
        "[metadata]\n"
        'difficulty = "medium"\n\n'
        "[environment]\n"
        "build_timeout_sec = 60.0\n"
        "cpus = 1\n"
        "memory_mb = 512\n"
        "storage_mb = 1024\n"
        'workdir = "/app"\n\n'
        "[[steps]]\n"
        'name = "01-init"\n\n'
        "[[steps]]\n"
        'name = "02-feature"\n'
        f"{step2_min_line}\n"
        "[[steps]]\n"
        'name = "03-finalize"\n',
        encoding="utf-8",
    )

    # Step 1: non-empty workdir/ (new doc, colliding handoff, executable script, .gitkeep) + solution + tests
    s1 = task_dir / "steps" / "01-init"
    (s1 / "workdir" / "docs").mkdir(parents=True, exist_ok=True)
    (s1 / "workdir" / "scripts").mkdir(parents=True, exist_ok=True)
    (s1 / "workdir" / "keep_only").mkdir(parents=True, exist_ok=True)
    (s1 / "solution").mkdir(parents=True, exist_ok=True)
    (s1 / "tests").mkdir(parents=True, exist_ok=True)
    (s1 / "instruction.md").write_text(
        f"# Step 1 — Initialize\n{STEP1_INSTR_SENTINEL}\nProduce deliverable `out_step1.txt` with `S1_PASS`.\n",
        encoding="utf-8",
    )
    (s1 / "workdir" / "docs" / "step1.md").write_text("STEP1_DOC_V1\n", encoding="utf-8")
    (s1 / "workdir" / "handoff.txt").write_text("HANDOFF_STEP1\n", encoding="utf-8")
    s1_script = s1 / "workdir" / "scripts" / "check1.sh"
    s1_script.write_text("#!/bin/sh\necho STEP1_EXEC_OK\n", encoding="utf-8")
    os.chmod(s1_script, 0o755)
    (s1 / "workdir" / "keep_only" / ".gitkeep").write_text("", encoding="utf-8")
    (s1 / "solution" / "solve.sh").write_text(f"#!/bin/sh\n# {STEP1_SOL_SENTINEL}\n", encoding="utf-8")
    (s1 / "tests" / "test.sh").write_text(f"#!/bin/sh\n# {STEP1_TEST_SENTINEL}\n", encoding="utf-8")

    # Step 2: non-empty workdir/ (new doc, colliding handoff, executable script, .gitkeep, top-level .git)
    s2 = task_dir / "steps" / "02-feature"
    (s2 / "workdir" / "docs").mkdir(parents=True, exist_ok=True)
    (s2 / "workdir" / "scripts").mkdir(parents=True, exist_ok=True)
    (s2 / "workdir" / "placeholder").mkdir(parents=True, exist_ok=True)
    (s2 / "workdir" / ".git").mkdir(parents=True, exist_ok=True)
    (s2 / "solution").mkdir(parents=True, exist_ok=True)
    (s2 / "tests").mkdir(parents=True, exist_ok=True)
    (s2 / "instruction.md").write_text(
        f"# Step 2 — Feature\n{STEP2_INSTR_SENTINEL}\nProduce deliverable `out_step2.txt` with `S2_PASS`.\n",
        encoding="utf-8",
    )
    (s2 / "workdir" / "docs" / "step2.md").write_text(f"{STEP2_WORKDIR_SENTINEL}\n", encoding="utf-8")
    (s2 / "workdir" / "handoff.txt").write_text("HANDOFF_STEP2_OVERWRITE\n", encoding="utf-8")
    s2_script = s2 / "workdir" / "scripts" / "check2.sh"
    s2_script.write_text("#!/bin/sh\necho STEP2_EXEC_OK\n", encoding="utf-8")
    os.chmod(s2_script, 0o755)
    (s2 / "workdir" / "placeholder" / ".gitkeep").write_text("", encoding="utf-8")
    (s2 / "workdir" / ".git" / "HEAD").write_text("ref: refs/heads/bogus\n", encoding="utf-8")
    (s2 / "solution" / "solve.sh").write_text(f"#!/bin/sh\n# {STEP2_SOL_SENTINEL}\n", encoding="utf-8")
    (s2 / "tests" / "test.sh").write_text(f"#!/bin/sh\n# {STEP2_TEST_SENTINEL}\n", encoding="utf-8")

    # Step 3: non-empty workdir/ (new doc, colliding handoff)
    s3 = task_dir / "steps" / "03-finalize"
    (s3 / "workdir" / "docs").mkdir(parents=True, exist_ok=True)
    (s3 / "solution").mkdir(parents=True, exist_ok=True)
    (s3 / "tests").mkdir(parents=True, exist_ok=True)
    (s3 / "instruction.md").write_text(
        f"# Step 3 — Finalize\n{STEP3_INSTR_SENTINEL}\nProduce deliverable `out_step3.txt` with `S3_PASS`.\n",
        encoding="utf-8",
    )
    (s3 / "workdir" / "docs" / "step3.md").write_text(f"{STEP3_WORKDIR_SENTINEL}\n", encoding="utf-8")
    (s3 / "workdir" / "handoff.txt").write_text("HANDOFF_STEP3_FINAL\n", encoding="utf-8")
    (s3 / "solution" / "solve.sh").write_text(f"#!/bin/sh\n# {STEP3_SOL_SENTINEL}\n", encoding="utf-8")
    (s3 / "tests" / "test.sh").write_text(f"#!/bin/sh\n# {STEP3_TEST_SENTINEL}\n", encoding="utf-8")

    return task_dir


def _seed_tree(root: Path, files: dict[str, str | bytes]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            p.write_bytes(content)
        else:
            p.write_text(content, encoding="utf-8")
    return root


class _SyntheticMultiStepAdapter(HarborAdapter):
    """Harbor adapter using real `load_task()`, deterministic seed copy, and per-step verifier."""

    def __init__(
        self,
        seed_dir: Path,
        *,
        image: str = PYTHONLESS_IMAGE,
        step_verifier: Callable[[Path, str | None], VerificationResult] | None = None,
        real_docker_inspect: bool = False,
    ) -> None:
        super().__init__(docker_bin="docker")
        self.seed_dir = seed_dir
        self.image = image
        self.step_verifier = step_verifier
        self.real_docker_inspect = real_docker_inspect
        self.verify_calls: list[dict[str, Any]] = []

    def ensure_agent_image(self, _spec: Any, **_kwargs: Any) -> str:
        return self.image

    def build_agent_image(self, _spec: Any) -> str:
        return self.image

    def inspect_agent_runtime(self, image: str, workdir: str = "/app", *, refresh: bool = False) -> ImageRuntimeInfo:
        _ = refresh
        if self.real_docker_inspect:
            return super().inspect_agent_runtime(image, workdir=workdir)
        return ImageRuntimeInfo(
            image=image,
            workdir=workdir,
            user_spec="0:0",
            uid=0,
            gid=0,
            username="root",
            workdir_mode=0o755,
            workdir_uid=0,
            workdir_gid=0,
            protected_paths=(),
        )

    def prepare_anti_cheat_mounts(self, _runtime_info: ImageRuntimeInfo) -> tuple[Any, ...]:
        return ()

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
            runtime_info=self.inspect_agent_runtime(image or self.image, workdir=getattr(spec, "workdir", "/app")),
            extracted_entries=len(list(self.seed_dir.rglob("*"))),
            skipped_protected_relpaths=(),
            anti_cheat_mounts=(),
        )

    def verify_workspace(self, _spec: Any, workspace_dir: Path, **kwargs: Any) -> VerificationResult:
        step_name = kwargs.get("step_name")
        log_dir = kwargs.get("log_dir")
        if log_dir is not None:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
        snap = Path(workspace_dir)
        manifest_digest = compute_workspace_manifest_digest(snap)
        if self.step_verifier is not None:
            res = self.step_verifier(snap, step_name)
        else:
            res = VerificationResult(
                reward=1.0,
                verified=True,
                exit_code=0,
                ctrf_passed=1,
                ctrf_total=1,
                reward_source="synth-verifier",
                log_dir=Path(log_dir) if log_dir else None,
            )
        self.verify_calls.append(
            {
                "step_name": step_name,
                "workspace_dir": snap,
                "manifest_digest": manifest_digest,
                "reward": res.reward,
                "verified": res.verified,
            }
        )
        return res


def _install_fake_pf_mounted_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub `MountedSession` in `single_agent.py` so Layer 2 N=1 PF runs without a FUSE daemon."""

    class _FakeMountedSession(MountedSession):
        def __init__(
            self,
            store_db_path: Path,
            session_id: str,
            mountpoint: Path,
            **kwargs: Any,
        ) -> None:
            self.store_db_path = Path(store_db_path)
            self.session_id = session_id
            self.mountpoint = Path(mountpoint)
            self.kwargs = kwargs
            self.control_sock = None

        def start(self) -> None:
            self.mountpoint.mkdir(parents=True, exist_ok=True)
            if not any(self.mountpoint.iterdir()):
                materialize_pf_session(self.store_db_path, self.session_id, self.mountpoint)

        def freeze(self) -> None:
            pass

        def begin_command(self, command_id: str | None = None) -> str:
            return str(command_id) if command_id is not None else "a1"

        def end_command(self, _cmd_id: str | None = None) -> None:
            pass

        def stop(self) -> None:
            pass

    monkeypatch.setattr(single_mod, "MountedSession", _FakeMountedSession)


def _patch_host_only_image_inspect(monkeypatch: pytest.MonkeyPatch) -> None:
    """Avoid shelling out to `docker image inspect` in pure host-only Layer 1 & Layer 2 tests."""
    monkeypatch.setattr(git_rt_mod, "inspect_image_default_path", lambda _img, **_kw: "/usr/bin:/bin")
    monkeypatch.setattr(pf_rt_mod, "inspect_image_default_path", lambda _img, **_kw: "/usr/bin:/bin")


def _make_host_only_bin_dir(root: Path) -> Path:
    """Return `NATIVE_BUILD_DIR` if present, or synthesize dummy executable placeholders for host-only tests."""
    if _has_native_binaries():
        return NATIVE_BUILD_DIR
    d = root / "fake-native-bin"
    d.mkdir(parents=True, exist_ok=True)
    for name in ("pf", "board", "pf-fsop", "pf-trace"):
        p = d / name
        p.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        os.chmod(p, 0o755)
    return d


# ===========================================================================
# LAYER 1 — Unit / Host-Only Core & Board Primitives (Zero Docker)
# ===========================================================================


def test_layer1_store_commit_trunk_overlay_and_metrics_non_inflation(tmp_path: Path) -> None:
    """Verify `Store.commit_trunk_overlay()` across Tier 1/2/3, symlinks, skips, no-op, and metrics."""
    seed_dir = _seed_tree(
        tmp_path / "seed",
        {
            "pf.toml": (
                'tier2_include = ["assets/**"]\n'
                'tier3_ignore = ["build/**"]\n'
            ),
            "app.py": "APP = 1\n",
            "handoff.txt": "HANDOFF_V0\n",
        },
    )
    run_dir = tmp_path / "run-pf-metrics"
    pf_state_dir = run_dir / PF_STATE_DIRNAME
    pf_state_dir.mkdir(parents=True, exist_ok=True)
    store_db = pf_state_dir / STORE_DB_FILENAME

    store = Store.initialize(store_db, seed_dir, origin="layer1-test")
    try:
        store.dispatch("w1", worker_id="w1")
        initial_pub = int(store.db.execute("SELECT MAX(id) FROM publications").fetchone()[0])
        assert initial_pub == 1

        # Build rich overlay dir: Tier 1 new + overwrite, Tier 2 binary, relative symlink,
        # Tier 3 scratch, .gitkeep (skipped), top-level .git (skipped).
        ov_dir = tmp_path / "overlay-step2"
        (ov_dir / "docs").mkdir(parents=True, exist_ok=True)
        (ov_dir / "assets").mkdir(parents=True, exist_ok=True)
        (ov_dir / "build").mkdir(parents=True, exist_ok=True)
        (ov_dir / "empty").mkdir(parents=True, exist_ok=True)
        (ov_dir / ".git").mkdir(parents=True, exist_ok=True)

        (ov_dir / "docs" / "step2.md").write_text("STEP2_BODY\n", encoding="utf-8")
        (ov_dir / "handoff.txt").write_text("HANDOFF_V2\n", encoding="utf-8")
        (ov_dir / "assets" / "blob.bin").write_bytes(b"\x00\x01\x02BINARY_TIER2\xff")
        os.symlink("step2.md", ov_dir / "docs" / "latest.md")
        (ov_dir / "build" / "gen.tmp").write_text("SCRATCH_STEP2\n", encoding="utf-8")
        (ov_dir / "empty" / ".gitkeep").write_text("", encoding="utf-8")
        (ov_dir / ".git" / "config").write_text("[core]\n", encoding="utf-8")

        res = store.commit_trunk_overlay(ov_dir, reason="step 2 overlay", origin="step_workdir_overlay")
        assert res.applied is True
        assert res.trunk_advanced is True
        assert res.publication_before == 1
        assert res.publication_after == 2
        assert "handoff.txt" in res.overwritten_files
        assert "docs/step2.md" in res.applied_files
        assert "assets/blob.bin" in res.applied_files
        assert "docs/latest.md" in res.applied_files
        assert "build/gen.tmp" in res.applied_files
        assert "empty/.gitkeep" in res.skipped_files
        assert ".git" in res.skipped_files

        # Publication must be system-authored (`session IS NULL`) and tracked versions `author IS NULL, is_trunk = 1`.
        pub_row = store.db.execute(
            "SELECT id, session, origin, reason FROM publications WHERE id = 2"
        ).fetchone()
        assert pub_row is not None
        assert pub_row["session"] is None
        assert pub_row["origin"] == "step_workdir_overlay"

        for tracked in ("docs/step2.md", "handoff.txt", "assets/blob.bin", "docs/latest.md"):
            ver = store.db.execute(
                """
                SELECT v.id, v.author, v.trunk_version, v.previous, v.mode, v.sha256, v.tier
                FROM history h JOIN versions v ON v.id = h.version
                WHERE h.publication = 2 AND h.path = ?
                """,
                (tracked,),
            ).fetchone()
            assert ver is not None, f"Missing history version for {tracked}"
            assert ver["author"] is None
            assert ver["trunk_version"] is not None and int(ver["trunk_version"]) >= 1
            if tracked == "handoff.txt":
                assert ver["previous"] is not None
            if tracked == "assets/blob.bin":
                assert int(ver["tier"]) == 2
                assert ver["sha256"] is not None
                assert store.read_version_bytes(int(ver["id"])) == b"\x00\x01\x02BINARY_TIER2\xff"
            if tracked == "docs/latest.md":
                assert stat.S_ISLNK(int(ver["mode"]))
                assert store.read_version_bytes(int(ver["id"])).decode("utf-8") == "step2.md"

        # Tier 3 scratch propagated to seed_scratch_dir and active session w1 scratch dir.
        assert (store.seed_scratch_dir / "build" / "gen.tmp").read_text(encoding="utf-8") == "SCRATCH_STEP2\n"
        assert (store.session_scratch_dir("w1") / "build" / "gen.tmp").read_text(encoding="utf-8") == "SCRATCH_STEP2\n"

        # Identical re-overlay MUST be a no-op (zero extra publications).
        res_repeat = store.commit_trunk_overlay(ov_dir, reason="repeat overlay")
        assert res_repeat.trunk_advanced is False
        assert res_repeat.publication_after == 2
        assert int(store.db.execute("SELECT COUNT(*) FROM publications").fetchone()[0]) == 2

        # Overlay containing ONLY .gitkeep and .git MUST be a no-op.
        noop_dir = tmp_path / "overlay-noop"
        (noop_dir / ".git").mkdir(parents=True, exist_ok=True)
        (noop_dir / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
        (noop_dir / ".gitkeep").write_text("", encoding="utf-8")
        res_noop = store.commit_trunk_overlay(noop_dir, reason="noop overlay")
        assert res_noop.applied is False
        assert res_noop.trunk_advanced is False
        assert int(store.db.execute("SELECT COUNT(*) FROM publications").fetchone()[0]) == 2

        # Syncing session via `sync_session_overlay` must NOT insert `pf_sync_events`.
        sync_res = sync_session_overlay(store, "w1")
        assert sync_res.state == "synced"
        sync_ev_count = int(store.db.execute("SELECT COUNT(*) FROM pf_sync_events").fetchone()[0])
        assert sync_ev_count == 0
    finally:
        store.close()

    # Verify `collect_summary_metrics` does NOT inflate `trunk_publishes` or `trunk_syncs`.
    state = RunState(
        run_id="layer1-metrics-check",
        task_slug="layer1",
        arm=Arm.PF,
        mode=RunMode.FREE_COLLAB,
        status=RunStatus.COMPLETED,
        workers_count=1,
        model="mock-tb4-r3-45",
        provider="mock",
        git_commit_short="0000000",
    )
    (run_dir / RUN_STATE_FILENAME).write_text(json.dumps(state.to_dict(), indent=2), encoding="utf-8")
    summary = collect_summary_metrics(run_dir, run_state=state)
    assert summary.pf_evidence is not None
    assert summary.collaboration.trunk_publishes == 0
    assert summary.collaboration.trunk_syncs == 0


def test_layer1_git_and_pf_runtime_apply_step_workdir_symmetry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify GitRuntime & PFRuntime `apply_step_workdir()` and N=1 MT-01 overlay symmetry."""
    _patch_host_only_image_inspect(monkeypatch)
    native_bin_dir = _make_host_only_bin_dir(tmp_path)
    task_dir = _create_synthetic_3step_harbor_task(tmp_path, slug="layer1-symmetry")
    seed_dir = _seed_tree(
        tmp_path / "seed",
        {
            "app.py": "BASE = 0\n",
            "handoff.txt": "HANDOFF_SEED\n",
            "unrelated_wip.py": "WIP = 0\n",
        },
    )
    adapter = _SyntheticMultiStepAdapter(seed_dir)
    spec = adapter.load_task(task_dir)
    assert spec.multi_step is not None
    step2 = spec.multi_step.steps[1]
    empty_step = MultiStepSpec(index=99, name="99-empty", step_dir=task_dir / "steps" / "99-empty")

    # ------------------------------------------------------------------
    # Part A: N=3 GitRuntime.apply_step_workdir()
    # ------------------------------------------------------------------
    git_run_dir = tmp_path / "run-git-n3"
    git_board = FreeCollabBoardService(
        git_run_dir / BOARD_DB_FILENAME,
        worker_ids=("w1", "w2", "w3"),
        initial_trunk_version="",
    )
    git_rt = GitRuntime(
        run_dir=git_run_dir,
        run_id="layer1-git-n3",
        spec=spec,
        adapter=adapter,
        board=git_board,
        board_rpc_dir=git_run_dir / "runtime" / "board-rpc",
        native_bin_dir=native_bin_dir,
    )
    try:
        git_rt.prepare(("w1", "w2", "w3"))
        # 1) No-op on absent workdir_dir
        noop_git = git_rt.apply_step_workdir(empty_step)
        assert noop_git.applied is False
        assert noop_git.trunk_advanced is False
        assert noop_git.trunk_version_before == noop_git.trunk_version_after

        # Prepare per-worker states before Step 2 overlay:
        # w1: clean; w2: unrelated dirty WIP; w3: colliding dirty draft on handoff.txt
        w1_wt = git_rt.worktrees_root / "w1"
        w2_wt = git_rt.worktrees_root / "w2"
        w3_wt = git_rt.worktrees_root / "w3"
        (w2_wt / "unrelated_wip.py").write_text("W2_UNRELATED_WIP\n", encoding="utf-8")
        (w3_wt / "handoff.txt").write_text("W3_PRIVATE_COLLIDING_DRAFT\n", encoding="utf-8")

        ov_git = git_rt.apply_step_workdir(step2)
        assert ov_git.applied is True
        assert ov_git.trunk_advanced is True
        assert ov_git.trunk_version_before != ov_git.trunk_version_after
        assert "w1" in ov_git.synced_workers
        assert "w2" in ov_git.synced_workers
        assert "w3" in ov_git.unsynced_workers
        assert "placeholder/.gitkeep" in ov_git.skipped_files
        assert ".git" in ov_git.skipped_files

        # w1 clean fast-forward
        assert (w1_wt / "docs" / "step2.md").read_text(encoding="utf-8") == f"{STEP2_WORKDIR_SENTINEL}\n"
        assert (w1_wt / "handoff.txt").read_text(encoding="utf-8") == "HANDOFF_STEP2_OVERWRITE\n"
        assert os.access(w1_wt / "scripts" / "check2.sh", os.X_OK)
        assert not (w1_wt / "placeholder" / ".gitkeep").exists()

        # w2 unrelated WIP preserved alongside overlaid Step 2 files
        assert (w2_wt / "docs" / "step2.md").read_text(encoding="utf-8") == f"{STEP2_WORKDIR_SENTINEL}\n"
        assert (w2_wt / "handoff.txt").read_text(encoding="utf-8") == "HANDOFF_STEP2_OVERWRITE\n"
        assert (w2_wt / "unrelated_wip.py").read_text(encoding="utf-8") == "W2_UNRELATED_WIP\n"

        # w3 colliding private draft preserved untouched (clean rollback, no MERGE_HEAD)
        assert (w3_wt / "handoff.txt").read_text(encoding="utf-8") == "W3_PRIVATE_COLLIDING_DRAFT\n"
        assert not (w3_wt / "docs" / "step2.md").exists()

        # Host step overlay must NEVER pollute GitRpcServer events.jsonl
        if git_rt.events_log_path.is_file():
            assert git_rt.events_log_path.read_text(encoding="utf-8").strip() == ""
    finally:
        git_rt.close()

    # ------------------------------------------------------------------
    # Part B: N=3 PFRuntime.apply_step_workdir() (symmetric mirror)
    # ------------------------------------------------------------------
    pf_run_dir = tmp_path / "run-pf-n3"
    pf_board = FreeCollabBoardService(
        pf_run_dir / BOARD_DB_FILENAME,
        worker_ids=("w1", "w2", "w3"),
        initial_trunk_version="pub:1",
    )
    pf_rt = PFRuntime(
        run_dir=pf_run_dir,
        run_id="layer1-pf-n3",
        spec=spec,
        adapter=adapter,
        board=pf_board,
        board_rpc_dir=pf_run_dir / "runtime" / "board-rpc",
        native_bin_dir=native_bin_dir,
    )
    try:
        pf_rt.prepare(("w1", "w2", "w3"))
        # 1) No-op on absent workdir_dir
        noop_pf = pf_rt.apply_step_workdir(empty_step)
        assert noop_pf.applied is False
        assert noop_pf.trunk_advanced is False
        assert noop_pf.trunk_version_before == noop_pf.trunk_version_after

        # w1: clean; w2: unrelated unpublished draft; w3: colliding unpublished draft on handoff.txt
        with Store(pf_rt.store_db_path, host_task_policy=pf_rt._active_policy_path) as store:
            _write_pf_draft(store, "w2", "unrelated_wip.py", "W2_UNRELATED_WIP\n")
            _write_pf_draft(store, "w3", "handoff.txt", "W3_PRIVATE_COLLIDING_DRAFT\n")

        ov_pf = pf_rt.apply_step_workdir(step2)
        assert ov_pf.applied is True
        assert ov_pf.trunk_advanced is True
        assert ov_pf.trunk_version_before == "pub:1"
        assert ov_pf.trunk_version_after == "pub:2"
        assert "w1" in ov_pf.synced_workers
        assert "w2" in ov_pf.synced_workers
        assert "w3" in ov_pf.unsynced_workers
        assert "placeholder/.gitkeep" in ov_pf.skipped_files
        assert ".git" in ov_pf.skipped_files

        with Store(pf_rt.store_db_path, host_task_policy=pf_rt._active_policy_path) as store:
            # w1 sees Step 2 files
            assert _read_pf_session_text(store, "w1", "docs/step2.md") == f"{STEP2_WORKDIR_SENTINEL}\n"
            assert _read_pf_session_text(store, "w1", "handoff.txt") == "HANDOFF_STEP2_OVERWRITE\n"
            # w2 sees Step 2 files AND retains unrelated private draft
            assert _read_pf_session_text(store, "w2", "docs/step2.md") == f"{STEP2_WORKDIR_SENTINEL}\n"
            assert _read_pf_session_text(store, "w2", "handoff.txt") == "HANDOFF_STEP2_OVERWRITE\n"
            assert _read_pf_session_text(store, "w2", "unrelated_wip.py") == "W2_UNRELATED_WIP\n"
            # w3 colliding draft untouched (clean rollback)
            assert _read_pf_session_text(store, "w3", "handoff.txt") == "W3_PRIVATE_COLLIDING_DRAFT\n"
            # Zero pf_sync_events pollution
            assert int(store.db.execute("SELECT COUNT(*) FROM pf_sync_events").fetchone()[0]) == 0
    finally:
        pf_rt.close()

    # ------------------------------------------------------------------
    # Part C: N=1 MT-01 Overwrite Symmetry (`apply_single_{git,pf}_step_workdir`)
    # ------------------------------------------------------------------
    # N=1 Git: colliding draft overwritten, unrelated draft + commit history + .git preserved
    n1_git_bare = tmp_path / "n1-git-bare.git"
    n1_git_wt = tmp_path / "n1-git-wt"
    subprocess.run(["git", "init", "--quiet", "--bare", "--initial-branch=main", str(n1_git_bare)], check=True)
    subprocess.run(["git", "clone", "--quiet", str(n1_git_bare), str(n1_git_wt)], check=True)
    git_env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "w1",
        "GIT_AUTHOR_EMAIL": "w1@example.com",
        "GIT_COMMITTER_NAME": "w1",
        "GIT_COMMITTER_EMAIL": "w1@example.com",
    }
    (n1_git_wt / "handoff.txt").write_text("S1_COMMITTED\n", encoding="utf-8")
    (n1_git_wt / "unrelated_wip.py").write_text("BASE\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(n1_git_wt), "add", "-A"], check=True, env=git_env)
    subprocess.run(["git", "-C", str(n1_git_wt), "commit", "--quiet", "-m", "step1"], check=True, env=git_env)
    subprocess.run(["git", "-C", str(n1_git_wt), "push", "--quiet", "origin", "main"], check=True, env=git_env)
    # Create colliding + unrelated local drafts
    (n1_git_wt / "handoff.txt").write_text("LOCAL_COLLIDING_DRAFT\n", encoding="utf-8")
    (n1_git_wt / "unrelated_wip.py").write_text("LOCAL_UNRELATED_DRAFT\n", encoding="utf-8")
    reclaim_called: list[Any] = []
    grant_called: list[bool] = []
    n1_git_res = apply_single_git_step_workdir(
        step2,
        n1_git_wt,
        reclaim_cb=lambda paths: reclaim_called.append(paths),
        grant_cb=lambda: grant_called.append(True),
        container_workdir="/app",
        bare_repo_dir=n1_git_bare,
    )
    assert n1_git_res.applied is True
    assert reclaim_called == [("/app",)]
    assert grant_called == [True]
    assert (n1_git_wt / "handoff.txt").read_text(encoding="utf-8") == "HANDOFF_STEP2_OVERWRITE\n"
    assert (n1_git_wt / "unrelated_wip.py").read_text(encoding="utf-8") == "LOCAL_UNRELATED_DRAFT\n"
    assert (n1_git_wt / "docs" / "step2.md").read_text(encoding="utf-8") == f"{STEP2_WORKDIR_SENTINEL}\n"
    assert (n1_git_wt / ".git").exists()
    assert _git_commit_count(n1_git_wt, "HEAD") == 1

    # N=1 PF: colliding draft overwritten (MT-01), unrelated draft + pub history preserved, materialize_pf_session matches
    n1_pf_db = tmp_path / "n1-pf-store.sqlite3"
    n1_pf_store = Store.initialize(n1_pf_db, seed_dir, origin="n1-pf-mt01")
    try:
        n1_pf_store.dispatch("w1", worker_id="w1")
        _write_pf_draft(n1_pf_store, "w1", "step1_hist.txt", "S1_HIST\n")
        publish(n1_pf_store, "w1", reason="step1 pub")
        # Create colliding + unrelated unpublished drafts
        _write_pf_draft(n1_pf_store, "w1", "handoff.txt", "LOCAL_COLLIDING_DRAFT\n")
        _write_pf_draft(n1_pf_store, "w1", "unrelated_wip.py", "LOCAL_UNRELATED_DRAFT\n")
    finally:
        n1_pf_store.close()

    n1_pf_res = apply_single_pf_step_workdir(step2, store_db_path=n1_pf_db, session_id="w1")
    assert n1_pf_res.applied is True
    assert n1_pf_res.trunk_advanced is True
    assert n1_pf_res.synced_workers == ("w1",)
    assert n1_pf_res.unsynced_workers == ()
    snap_out = tmp_path / "n1-pf-materialized"
    snap_meta = materialize_pf_session(n1_pf_db, "w1", snap_out)
    assert snap_meta.manifest_digest == compute_workspace_manifest_digest(snap_out)
    assert (snap_out / "handoff.txt").read_text(encoding="utf-8") == "HANDOFF_STEP2_OVERWRITE\n"
    assert (snap_out / "unrelated_wip.py").read_text(encoding="utf-8") == "LOCAL_UNRELATED_DRAFT\n"
    assert (snap_out / "step1_hist.txt").read_text(encoding="utf-8") == "S1_HIST\n"
    assert (snap_out / "docs" / "step2.md").read_text(encoding="utf-8") == f"{STEP2_WORKDIR_SENTINEL}\n"
    assert not (snap_out / ".git").exists()
    pubs, _ = _pf_publication_and_version_counts(n1_pf_db)
    assert pubs == 3  # pub:1 seed, pub:2 step1 agent pub, pub:3 step2 system overlay


def test_layer1_free_board_open_next_step_isolation_and_stale_epoch_rejection(tmp_path: Path) -> None:
    """Verify `open_next_step(..., advance_cursors=True)` resets Step 2 cleanly without losing Step 1 notes."""
    board_db = tmp_path / BOARD_DB_FILENAME
    board = FreeCollabBoardService(
        board_db,
        worker_ids=("w1", "w2", "w3"),
        initial_trunk_version="v0",
    )
    # Step 1 activity: note, wake, all-waiting break, undelivered notice, and full finalization.
    board.post_note("STEP1_PERSISTENT_NOTE_ABC", worker_id="w1")
    board.wake_members("w2", "w1", reason="step1 wake ping")

    # Exercise all-waiting break on Step 1 before finalizing (ack existing events/notices so waits register cleanly)
    for wid in ("w1", "w2", "w3"):
        cur_head = int(board._conn.execute("SELECT COALESCE(MAX(id), 0) FROM events").fetchone()[0])
        if cur_head > 0:
            board.acknowledge_events(wid, list(range(1, cur_head + 1)))
        pending_notice_ids = [
            int(r[0])
            for r in board._conn.execute(
                "SELECT id FROM worker_notices WHERE worker_id = ? AND delivered_at IS NULL",
                (wid,),
            ).fetchall()
        ]
        if pending_notice_ids:
            board.acknowledge_notices(wid, pending_notice_ids)
        wait_res = board.register_wait(wid, reason=f"step1 wait {wid}")
        assert wait_res.get("state") == "waiting" and wait_res.get("parked") is True, (
            f"Expected {wid} waiting on step 1, got {wait_res}"
        )
    brk = board.check_and_break_all_waiting()
    assert brk.get("all_waiting") is True and brk.get("woken_worker") is not None

    # Leave an undelivered worker notice from Step 1
    with board._conn:
        board._conn.execute(
            """
            INSERT INTO worker_notices(worker_id, kind, event_seq, message, created_at, delivered_at)
            VALUES('w1', 'step1_stale_notice', 0, 'stale step 1 notice', '2026-01-01T00:00:00Z', NULL)
            """
        )

    # Mark all 3 ready and finalize Step 1
    board.declare_ready("w1", summary="w1 s1 ready")
    board.declare_ready("w2", summary="w2 s1 ready")
    r3 = board.declare_ready("w3", summary="w3 s1 ready")
    ep1 = int(r3["acceptance_epoch"])
    assert ep1 >= 1
    board.finalize("w3", expected_epoch=ep1, summary="step 1 done")
    assert board.summary().finalized is True
    assert board.summary().finalized_epoch == ep1

    open2 = board.open_next_step(2, step_name="02-feature", trunk_version="v2", advance_cursors=True)
    assert open2["step_index"] == 2
    assert open2["step_name"] == "02-feature"
    step2_seq = int(open2["step_start_seq"])
    assert step2_seq == board.get_step_start_seq()
    assert int(open2["acceptance_epoch_floor"]) > ep1

    summary2 = board.summary()
    assert summary2.step_index == 2
    assert summary2.step_name == "02-feature"
    assert summary2.finalized is False
    assert summary2.finalized_epoch == 0
    for wid in ("w1", "w2", "w3"):
        m = board.get_member(wid)
        assert m is not None
        assert m.state == MemberLogicalState.WORKING
        assert m.ready_seq == 0
        # Prior events (< step2_seq) are acked; STEP_OPENED (step2_seq) is NOT yet acked.
        assert board.has_acked_event(wid, step2_seq - 1) is True
        assert board.has_acked_event(wid, step2_seq) is False

    # Inherited Step 1 notes MUST stay readable in `board status`.
    status_res = dispatch_board_cli(board, ["status"], worker_id="w1")
    assert status_res.exit_code == 0
    assert "STEP1_PERSISTENT_NOTE_ABC" in status_res.stdout

    # Ack STEP_OPENED for w1 and verify Step 1 FINALIZED/NOTE/WAKE/ALL_WAITING_BREAK/notices
    # do NOT bounce Step 2 `board wait`!
    board.acknowledge_events("w1", [step2_seq])
    w_reg = board.register_wait("w1", reason="step2 waiting")
    assert w_reg.get("state") == "waiting" and w_reg.get("parked") is True, (
        f"Step 1 event bounced Step 2 register_wait: {w_reg}"
    )
    wake_res = board.wait_for_member_wakeup("w1", timeout=0.15)
    assert wake_res.woken is False and wake_res.reason == "timeout", (
        f"Step 2 wait should block cleanly, not wake on Step 1 events: {wake_res}"
    )

    # Stale Step 1 acceptance epoch MUST be rejected in Step 2.
    with pytest.raises(FreeBoardError):
        board.finalize("w3", expected_epoch=ep1, summary="stale epoch attack")

    # Complete Step 2 with new higher epoch, isolate w2, and open Step 3 -> w2 stays ISOLATED.
    board.declare_ready("w1", summary="w1 s2 ready")
    board.declare_ready("w2", summary="w2 s2 ready")
    r3_s2 = board.declare_ready("w3", summary="w3 s2 ready")
    ep2 = int(r3_s2["acceptance_epoch"])
    assert ep2 > ep1
    board.finalize("w3", expected_epoch=ep2, summary="step 2 done")

    board.isolate_member("w2", "injected_worker_fault")
    board.open_next_step(3, step_name="03-finalize", trunk_version="v3", advance_cursors=True)
    m_w2 = board.get_member("w2")
    m_w1 = board.get_member("w1")
    assert m_w2 is not None and m_w2.state == MemberLogicalState.ISOLATED
    assert m_w1 is not None and m_w1.state == MemberLogicalState.WORKING


def test_layer1_compaction_continuity_across_steps() -> None:
    """Verify `build_pinned_step_context()` + `compact_tier2()` preserves 16K tail and pins only active step + prior titles."""
    step1_prompt = build_single_task_prompt(
        SimpleNamespace(slug="comp-demo", workdir="/app", instruction_text=""),
        step_index=1,
        step_name="01-init",
        instruction_text=f"Full Step 1 prose: {STEP1_INSTR_SENTINEL}",
    )
    step2_prompt = build_single_step_prompt(
        slug="comp-demo",
        workdir="/app",
        deliverables_block="",
        step_index=2,
        step_name="02-feature",
        instruction_text=f"Full Step 2 prose: {STEP2_INSTR_SENTINEL}",
        workdir_updated=True,
    )
    pinned = build_pinned_step_context(step2_prompt, prior_steps=[(1, "01-init")])

    assert ORIGINAL_TASK_HEADER in pinned
    assert "Step 1: 01-init" in pinned
    assert STEP2_INSTR_SENTINEL in pinned
    # Must NOT pin full prior Step 1 text or any future Step 3 text
    assert STEP1_INSTR_SENTINEL not in pinned
    assert STEP3_INSTR_SENTINEL not in pinned

    # Also check N=3 free-collab step prompt builder symmetry
    team_s1 = build_free_collab_task_prompt(
        SimpleNamespace(slug="comp-demo", workdir="/app", instruction_text=""),
        workers_count=3,
        step_index=1,
        step_name="01-init",
        instruction_text=f"Team Step 1: {STEP1_INSTR_SENTINEL}",
    )
    team_s2 = build_free_collab_step_prompt(
        step_index=2,
        step_name="02-feature",
        instruction_text=f"Team Step 2: {STEP2_INSTR_SENTINEL}",
        board_snapshot="step=2",
        workdir_updated=True,
        unsynced_trunk_notice=True,
    )
    assert STEP1_INSTR_SENTINEL in team_s1
    assert STEP2_INSTR_SENTINEL in team_s2
    assert "not automatically merged" in team_s2.lower()

    # Build a long multi-step conversation (> 16K tokens total) and run Tier-2 compaction
    # with DEFAULT_COMPACT_TAIL_TOKENS (16_000).
    assert DEFAULT_COMPACT_TAIL_TOKENS == 16_000
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "You are an engineer."},
        {"role": "user", "content": step1_prompt},
    ]
    # Add substantial Step 1 history (~20K tokens) so older messages get compacted away
    for i in range(12):
        messages.append({"role": "assistant", "content": f"Step 1 reasoning turn {i}: " + ("A" * 2000)})
        messages.append({"role": "user", "content": f"Step 1 tool result {i}: " + ("B" * 4000)})
    # Add Step 2 turn and recent tail (~4K tokens, well within 16K raw tail)
    messages.append({"role": "user", "content": step2_prompt})
    recent_marker = "RECENT_STEP2_TAIL_MARKER_XYZ"
    messages.append({"role": "assistant", "content": f"Working on Step 2: {recent_marker}"})

    def _mock_compact_transport(_p: Provider, _s: str, _b: str, obs: dict[str, Any]) -> dict[str, Any]:
        obs.update(
            http_status=200,
            done=True,
            finish="stop",
            usage={"prompt_tokens": 500, "completion_tokens": 100, "total_tokens": 600},
        )
        return {
            "role": "assistant",
            "content": (
                "## 1. Completed Work\nStep 1 done.\n"
                "## 2. Current State\nWorking on Step 2.\n"
                "## 3. Key Decisions\nKeep clean layout.\n"
                "## 4. Open Issues\nNone.\n"
                "## 5. Next Actions\nFinish Step 2."
            ),
        }

    comp_res = compact_tier2(
        messages,
        _dummy_provider(),
        session_id="sess-comp-1",
        snapshot_callback=lambda: "workspace snapshot ok",
        tail_tokens=DEFAULT_COMPACT_TAIL_TOKENS,
        transport=_mock_compact_transport,
        wait=lambda _s: None,
        pinned_task_context=pinned,
    )
    rebuilt = comp_res.messages
    assert len(rebuilt) >= 3
    assert rebuilt[0]["role"] == "system"
    handoff_msg = str(rebuilt[1]["content"])
    assert ORIGINAL_TASK_HEADER in handoff_msg
    assert "Step 1: 01-init" in handoff_msg
    assert STEP2_INSTR_SENTINEL in handoff_msg
    assert STEP1_INSTR_SENTINEL not in handoff_msg
    assert STEP3_INSTR_SENTINEL not in handoff_msg
    # Recent Step 2 tail preserved verbatim inside raw tail
    tail_blob = json.dumps(rebuilt[2:], ensure_ascii=False)
    assert recent_marker in tail_blob
    # Early Step 1 filler compacted out (not kept verbatim in tail)
    assert "Step 1 reasoning turn 0:" not in tail_blob


# ===========================================================================
# LAYER 2 — Model-Free 4-Arm Multi-Step Progression (Zero Docker)
# ===========================================================================


class _HostOnlyN3GitWorkspace:
    """Host-only workspace backed by a REAL Git worktree + REAL FreeCollabBoardService."""

    def __init__(self, runtime: _HostOnlyGitRuntime, worker_id: str, wt_dir: Path) -> None:
        self._rt = runtime
        self._wid = worker_id
        self._wt_dir = wt_dir

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "bash":
            return self.bash(str(arguments.get("command") or ""))
        return {"exit_code": 0, "output": "", "bytes": 0, "truncated": False, "duration_ms": 1}

    def bash(self, command: str) -> dict[str, Any]:
        cmd = command.strip()
        if cmd.startswith("board "):
            argv = shlex.split(cmd)[1:]
            res = dispatch_board_cli(self._rt.board, argv, worker_id=self._wid)
            out = (res.stdout or "") + (res.stderr or "")
            return {
                "exit_code": res.exit_code,
                "output": out,
                "bytes": len(out.encode("utf-8")),
                "truncated": False,
                "duration_ms": 1,
            }
        # Execute real shell commands directly in the worker's real git worktree!
        env = {
            **os.environ,
            "GIT_AUTHOR_NAME": self._wid,
            "GIT_AUTHOR_EMAIL": f"{self._wid}@example.com",
            "GIT_COMMITTER_NAME": self._wid,
            "GIT_COMMITTER_EMAIL": f"{self._wid}@example.com",
        }
        proc = subprocess.run(
            ["/bin/sh", "-c", cmd],
            cwd=str(self._wt_dir),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and "git push" in cmd:
            ver = self._rt.current_trunk_version()
            if ver:
                self._rt._on_trunk_publish(self._wid, ver, f"{self._wid} push")
        out = (proc.stdout or "") + (proc.stderr or "")
        return {
            "exit_code": proc.returncode,
            "output": out,
            "bytes": len(out.encode("utf-8")),
            "truncated": False,
            "duration_ms": 1,
        }


class _HostOnlyGitWorkerHandle(GitWorkerHandle):
    """Host-only `GitWorkerHandle` without a Docker container."""

    def is_container_alive(self) -> bool:
        return True


class _HostOnlyGitRuntime(GitRuntime):
    """Real `GitRuntime` (real `bare.git`, `worktrees`, `apply_step_workdir`, `export_trunk`) without Docker."""

    def start_worker(self, worker_id: str) -> Any:
        with self._lock:
            if worker_id in self._workers:
                return self._workers[worker_id]
            wt_dir = self._ensure_worker_worktree(worker_id)
            ws = _HostOnlyN3GitWorkspace(self, worker_id, wt_dir)
            handle = _HostOnlyGitWorkerHandle(
                worker_id=worker_id,
                session_id=worker_id,
                worktree_dir=wt_dir,
                container=None,
                container_name=f"hostonly-git-{worker_id}",
                workspace=ws,
                compaction_snapshot=lambda wid=worker_id: self.compaction_snapshot(wid),
            )
            self._workers[worker_id] = handle
            return handle

    def stop_worker(self, worker_id: str) -> None:
        with self._lock:
            self._workers.pop(worker_id, None)

    def stop_all_workers(self) -> None:
        with self._lock:
            self._workers.clear()

    def is_worker_alive(self, _worker_id: str) -> bool:
        return True


class _HostOnlyN3PFWorkspace:
    """Host-only workspace backed by a REAL PF `Store` session + REAL FreeCollabBoardService."""

    def __init__(self, runtime: _HostOnlyPFRuntime, worker_id: str) -> None:
        self._rt = runtime
        self._wid = worker_id

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "bash":
            return self.bash(str(arguments.get("command") or ""))
        return {"exit_code": 0, "output": "", "bytes": 0, "truncated": False, "duration_ms": 1}

    def bash(self, command: str) -> dict[str, Any]:
        cmd = command.strip()
        if cmd.startswith("board "):
            argv = shlex.split(cmd)[1:]
            res = dispatch_board_cli(self._rt.board, argv, worker_id=self._wid)
            out = (res.stdout or "") + (res.stderr or "")
            return {
                "exit_code": res.exit_code,
                "output": out,
                "bytes": len(out.encode("utf-8")),
                "truncated": False,
                "duration_ms": 1,
            }
        # Support structured host-only PF actions (write/read/publish/sync) directly against real Store
        if cmd.startswith("pf_test_write "):
            _, rel, val = cmd.split(" ", 2)
            with Store(self._rt.store_db_path, host_task_policy=self._rt._active_policy_path) as store:
                _write_pf_draft(store, self._wid, rel, val + "\n")
            return {"exit_code": 0, "output": f"wrote {rel}\n", "bytes": 16, "truncated": False, "duration_ms": 1}
        if cmd.startswith("pf_test_publish "):
            reason = cmd[len("pf_test_publish ") :].strip()
            with self._rt._publish_order_lock:
                with Store(self._rt.store_db_path, host_task_policy=self._rt._active_policy_path) as store:
                    pub_res = publish(store, self._wid, reason=reason)
                assert pub_res.state == "published", f"PF publish failed: {pub_res}"
                ver = f"pub:{pub_res.publication}"
            self._rt._on_trunk_publish(self._wid, ver, reason)
            return {"exit_code": 0, "output": f"published {ver}\n", "bytes": 16, "truncated": False, "duration_ms": 1}
        if cmd == "pf_test_sync":
            with Store(self._rt.store_db_path, host_task_policy=self._rt._active_policy_path) as store:
                s_res = sync(store, self._wid)
            return {"exit_code": 0, "output": f"sync={s_res.state}\n", "bytes": 16, "truncated": False, "duration_ms": 1}
        if cmd.startswith("pf_test_assert "):
            _, rel, expected = cmd.split(" ", 2)
            with Store(self._rt.store_db_path, host_task_policy=self._rt._active_policy_path) as store:
                got = _read_pf_session_text(store, self._wid, rel).strip()
            if got != expected:
                return {
                    "exit_code": 1,
                    "output": f"expected {expected!r} in {rel}, got {got!r}\n",
                    "bytes": 64,
                    "truncated": False,
                    "duration_ms": 1,
                }
            return {"exit_code": 0, "output": "OK\n", "bytes": 3, "truncated": False, "duration_ms": 1}
        return {"exit_code": 0, "output": "ok\n", "bytes": 3, "truncated": False, "duration_ms": 1}


class _HostOnlyPFRuntime(PFRuntime):
    """Real `PFRuntime` (real `Store`, `publications`, `apply_step_workdir`, `export_trunk`) without FUSE/Docker."""

    def start_worker(self, worker_id: str) -> Any:
        with self._lock:
            if worker_id in self._workers:
                return self._workers[worker_id]
            ws = _HostOnlyN3PFWorkspace(self, worker_id)
            handle = SimpleNamespace(
                worker_id=worker_id,
                session_id=worker_id,
                container_name=f"hostonly-pf-{worker_id}",
                workspace=ws,
                mounted=None,
                rpc_lock=threading.RLock(),
                compaction_snapshot=lambda: "",
                extra_env={},
                is_container_alive=lambda: True,
            )
            self._workers[worker_id] = handle
            return handle

    def stop_worker(self, worker_id: str) -> None:
        with self._lock:
            self._workers.pop(worker_id, None)

    def stop_all_workers(self) -> None:
        with self._lock:
            self._workers.clear()

    def is_worker_alive(self, _worker_id: str) -> bool:
        return True


def _synthetic_3step_verifier(workspace_dir: Path, step_name: str | None) -> VerificationResult:
    """Deterministic per-step verifier for the 3-step synthetic fixture (checking workdir overlay + deliverables)."""
    assert not (workspace_dir / ".git").exists(), f"Top-level .git leaked into snapshot {workspace_dir}"
    if step_name == "01-init":
        ok = (
            (workspace_dir / "docs" / "step1.md").is_file()
            and (workspace_dir / "handoff.txt").read_text(encoding="utf-8").strip() == "HANDOFF_STEP1"
            and (workspace_dir / "out_step1.txt").is_file()
            and (workspace_dir / "out_step1.txt").read_text(encoding="utf-8").strip() == "S1_PASS"
            and not (workspace_dir / "keep_only" / ".gitkeep").exists()
        )
    elif step_name == "02-feature":
        ok = (
            (workspace_dir / "docs" / "step2.md").is_file()
            and (workspace_dir / "handoff.txt").read_text(encoding="utf-8").strip() == "HANDOFF_STEP2_OVERWRITE"
            and (workspace_dir / "out_step2.txt").is_file()
            and (workspace_dir / "out_step2.txt").read_text(encoding="utf-8").strip() == "S2_PASS"
            and not (workspace_dir / "placeholder" / ".gitkeep").exists()
        )
    elif step_name == "03-finalize":
        ok = (
            (workspace_dir / "docs" / "step3.md").is_file()
            and (workspace_dir / "handoff.txt").read_text(encoding="utf-8").strip() == "HANDOFF_STEP3_FINAL"
            and (workspace_dir / "out_step3.txt").is_file()
            and (workspace_dir / "out_step3.txt").read_text(encoding="utf-8").strip() == "S3_PASS"
        )
    else:
        raise AssertionError(f"Unexpected step_name={step_name!r}")
    return VerificationResult(
        reward=1.0 if ok else 0.0,
        verified=True,
        exit_code=0 if ok else 1,
        ctrf_passed=1 if ok else 0,
        ctrf_failed=0 if ok else 1,
        ctrf_total=1,
        reward_source="synth-3step-verifier",
    )


def _assert_zero_future_leakage_in_attempts(
    attempts: list[dict[str, Any]],
    *,
    worker_label: str,
) -> None:
    """Inspect EVERY persisted model request for Step 1 / Step 2 / Step 3 leakage boundaries."""
    assert attempts, f"No attempts recorded for {worker_label}"
    # Confirm no solution or tests secrets EVER appear in ANY attempt
    for rec in attempts:
        blob = rec["blob"]
        for secret in (
            STEP1_SOL_SENTINEL,
            STEP2_SOL_SENTINEL,
            STEP3_SOL_SENTINEL,
            STEP1_TEST_SENTINEL,
            STEP2_TEST_SENTINEL,
            STEP3_TEST_SENTINEL,
        ):
            assert secret not in blob, f"{worker_label} attempt {rec['attempt_id']} leaked {secret}"

    # Track monotonic message growth & same session.id across steps
    session_ids = {rec["session_id"] for rec in attempts}
    assert len(session_ids) == 1, f"{worker_label} reset session across steps: {session_ids}"
    msg_counts = [rec["messages_count"] for rec in attempts]
    assert msg_counts == sorted(msg_counts), f"{worker_label} messages_count did not grow monotonically: {msg_counts}"

    # Partition attempts by highest disclosed step seen in the request messages
    seen_s1 = False
    seen_s2 = False
    seen_s3 = False
    for rec in attempts:
        blob = rec["blob"]
        has_s1 = STEP1_INSTR_SENTINEL in blob
        has_s2 = STEP2_INSTR_SENTINEL in blob
        has_s3 = STEP3_INSTR_SENTINEL in blob
        if has_s1 and not has_s2 and not has_s3:
            seen_s1 = True
            assert STEP2_WORKDIR_SENTINEL not in blob
            assert STEP3_WORKDIR_SENTINEL not in blob
            assert "02-feature" not in blob
            assert "03-finalize" not in blob
        elif has_s2 and not has_s3:
            seen_s2 = True
            assert STEP3_WORKDIR_SENTINEL not in blob
            assert "03-finalize" not in blob
        elif has_s3:
            seen_s3 = True
    assert seen_s1 and seen_s2 and seen_s3, (
        f"{worker_label} did not observe all 3 sequential step phases: s1={seen_s1}, s2={seen_s2}, s3={seen_s3}"
    )


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_layer2_n1_multistep_progression_fail_continue_and_invariants(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arm: Arm,
) -> None:
    """Layer 2 N=1 ({Git, PF}): 3-step progression with MT-06 fail-continue ([1.0, 0.0, 1.0])."""
    _install_fake_pf_mounted_session(monkeypatch)
    native_bin_dir = _make_host_only_bin_dir(tmp_path)
    task_dir = _create_synthetic_3step_harbor_task(tmp_path, slug=f"l2-n1-{arm.value}")
    seed_dir = _seed_tree(tmp_path / f"seed-n1-{arm.value}", {"base.txt": "BASE_V0\n"})
    adapter = _SyntheticMultiStepAdapter(seed_dir, step_verifier=_synthetic_3step_verifier)
    run_dir = tmp_path / f"run-l2-n1-{arm.value}"

    # Track per-step turns by inspecting latest prompt content
    step_turn = {1: 0, 2: 0, 3: 0}

    def _transport(_p: Provider, _s: str, body: str, obs: dict[str, Any]) -> dict[str, Any]:
        req = json.loads(body)
        blob = json.dumps(req.get("messages") or [], ensure_ascii=False)
        if STEP3_INSTR_SENTINEL in blob:
            cur_step = 3
        elif STEP2_INSTR_SENTINEL in blob:
            cur_step = 2
        else:
            cur_step = 1
        step_turn[cur_step] += 1
        t = step_turn[cur_step]
        obs.update(
            http_status=200,
            done=True,
            finish="tool_calls" if t == 1 else "stop",
            usage={"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130},
        )
        if t == 1:
            if cur_step == 1:
                cmd = (
                    "set -eu; "
                    "test -f docs/step1.md; "
                    "test -x scripts/check1.sh; "
                    "test ! -e keep_only/.gitkeep; "
                    "printf 'S1_PASS\\n' > out_step1.txt"
                )
                if arm == Arm.GIT:
                    cmd += "; git add out_step1.txt && git commit -m 'n1 s1'"
            elif cur_step == 2:
                # Deliberately write FAILING deliverable `S2_FAIL` to exercise MT-06 fail-continue!
                cmd = (
                    "set -eu; "
                    "test -f docs/step2.md; "
                    "test -x scripts/check2.sh; "
                    "test \"$(cat handoff.txt)\" = 'HANDOFF_STEP2_OVERWRITE'; "
                    "test ! -e placeholder/.gitkeep; "
                    "printf 'S2_FAIL\\n' > out_step2.txt"
                )
                if arm == Arm.GIT:
                    cmd += "; git add out_step2.txt && git commit -m 'n1 s2'"
            else:
                cmd = (
                    "set -eu; "
                    "test -f docs/step3.md; "
                    "test \"$(cat handoff.txt)\" = 'HANDOFF_STEP3_FINAL'; "
                    "printf 'S3_PASS\\n' > out_step3.txt"
                )
                if arm == Arm.GIT:
                    cmd += "; git add out_step3.txt && git commit -m 'n1 s3'"
            return _tool_call_msg(f"n1-s{cur_step}-t1", cmd)
        return _final_text_msg(f"Completed step {cur_step}.")

    res = _SingleAgentRunner(
        SingleAgentConfig(
            task_dir=task_dir,
            arm=arm,
            run_dir=run_dir,
            run_id=f"TB4-R3-4.5-l2-n1-{arm.value}-001",
            provider=_dummy_provider(),
            wall_timeout_sec=90.0,
            native_bin_dir=native_bin_dir,
            skip_verifier=False,
            use_local_workspace=True,
            transport=_transport,
            wait=lambda _s: None,
        ),
        adapter=adapter,
    ).run()

    # Host-only retrieval is bound to the verified prior step, even after later overlays.
    from pf_runner.submission_audit import previous_submission

    history = dict(run_id=f"TB4-R3-4.5-l2-n1-{arm.value}-001", previous_name="01-init")
    assert previous_submission(run_dir, current_step=1, **history) is None
    prior = previous_submission(run_dir, current_step=2, **history)
    assert prior and prior.read("out_step1.txt") == (b"S1_PASS\n", 0o644)
    with pytest.raises(FileNotFoundError):
        prior.read("../02-feature/workspace/out_step2.txt")
    with pytest.raises(ValueError):
        previous_submission(run_dir, current_step=3, **history)

    # 1) MT-06 fail-continue & summary / chain_report.json accuracy
    assert res.run_state.status == RunStatus.COMPLETED
    assert res.run_state.total_steps == 3
    assert res.run_state.completed_steps == 3
    assert len(res.step_results) == 3
    assert [r["reward"] for r in res.step_results] == [1.0, 0.0, 1.0]
    assert res.multi_step_summary is not None
    assert res.multi_step_summary["full_chain_pass"] is False
    assert res.multi_step_summary["chain_mean_reward"] == pytest.approx(2.0 / 3.0)
    assert res.multi_step_summary["passed_steps"] == 2

    chain_report = json.loads((run_dir / "steps" / "chain_report.json").read_text(encoding="utf-8"))
    summary_raw = json.loads((run_dir / SUMMARY_FILENAME).read_text(encoding="utf-8"))
    assert chain_report["full_chain_pass"] is False
    assert chain_report["chain_mean_reward"] == pytest.approx(2.0 / 3.0)
    assert [s["reward"] for s in chain_report["steps"]] == [1.0, 0.0, 1.0]
    assert summary_raw["multi_step"]["full_chain_pass"] is False
    assert summary_raw["multi_step"]["chain_mean_reward"] == pytest.approx(2.0 / 3.0)
    assert [s["reward"] for s in summary_raw["multi_step"]["steps"]] == [1.0, 0.0, 1.0]

    # 2) Immutable per-step snapshots & zero top-level .git
    assert len(adapter.verify_calls) == 3
    s1_snap = run_dir / "steps" / "01-init" / "workspace"
    s2_snap = run_dir / "steps" / "02-feature" / "workspace"
    s3_snap = run_dir / "steps" / "03-finalize" / "workspace"
    assert compute_workspace_manifest_digest(s1_snap) == adapter.verify_calls[0]["manifest_digest"]
    assert compute_workspace_manifest_digest(s2_snap) == adapter.verify_calls[1]["manifest_digest"]
    assert compute_workspace_manifest_digest(s3_snap) == adapter.verify_calls[2]["manifest_digest"]
    for snap in (s1_snap, s2_snap, s3_snap):
        assert not (snap / ".git").exists()
    # Step 1 snapshot MUST have zero Step 2/3 files; Step 2 snapshot MUST have zero Step 3 files.
    _assert_tree_contains_no_tokens(
        s1_snap,
        (STEP2_WORKDIR_SENTINEL, STEP3_WORKDIR_SENTINEL, STEP2_INSTR_SENTINEL, STEP3_INSTR_SENTINEL),
    )
    _assert_tree_contains_no_tokens(s2_snap, (STEP3_WORKDIR_SENTINEL, STEP3_INSTR_SENTINEL))

    # 3) Zero future-step / solution / tests leakage across EVERY model attempt & preserved session
    attempts = _extract_worker_attempt_records(run_dir, ("w1",))["w1"]
    _assert_zero_future_leakage_in_attempts(attempts, worker_label=f"n1-{arm.value}")
    assert res.turns >= 6

    # 4) Preserved Git commit count / PF publication & version chain growth
    if arm == Arm.GIT:
        wt_dir = run_dir / GIT_STATE_DIRNAME / "worktrees" / "w1"
        assert _git_commit_count(wt_dir, "HEAD") >= 4  # seed + 3 step commits
        assert not (run_dir / PF_STATE_DIRNAME).exists()
        assert not (run_dir / "runtime" / "bin" / "pf").exists()
        assert not (run_dir / "runtime" / "bin" / "pf-trace").exists()
    else:
        pubs, vers = _pf_publication_and_version_counts(run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME)
        assert pubs >= 3  # seed + Step 2 overlay + Step 3 overlay
        assert vers >= 6
        assert not (run_dir / GIT_STATE_DIRNAME).exists()

    # 5) N=1 has zero board artifacts
    assert not (run_dir / BOARD_DB_FILENAME).exists()
    assert not (run_dir / "runtime" / "bin" / "board").exists()


@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_layer2_n3_multistep_progression_fail_continue_and_invariants(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arm: Arm,
) -> None:
    """Layer 2 N=3 ({Git, PF}): 3-step team progression with real Git/PF stores & FreeCollabBoardService."""
    _patch_host_only_image_inspect(monkeypatch)
    native_bin_dir = _make_host_only_bin_dir(tmp_path)
    task_dir = _create_synthetic_3step_harbor_task(tmp_path, slug=f"l2-n3-{arm.value}")
    seed_dir = _seed_tree(tmp_path / f"seed-n3-{arm.value}", {"base.txt": "BASE_V0\n"})
    adapter = _SyntheticMultiStepAdapter(seed_dir, step_verifier=_synthetic_3step_verifier)
    run_dir = tmp_path / f"run-l2-n3-{arm.value}"

    monkeypatch.setattr(
        orch_mod,
        "GitRuntime" if arm == Arm.GIT else "PFRuntime",
        _HostOnlyGitRuntime if arm == Arm.GIT else _HostOnlyPFRuntime,
    )

    orch_ref: list[MultiWorkerOrchestrator] = []
    step_epochs: dict[int, int] = {}
    turns: dict[tuple[str, int], int] = {}

    def _wait_ready_on_step(target_wid: str, want_step: int, timeout: float = 15.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and orch_ref:
            b = orch_ref[0]._board
            if isinstance(b, FreeCollabBoardService):
                s = b.summary()
                rec = b.get_member(target_wid)
                if s.step_index == want_step and rec is not None and rec.state == MemberLogicalState.READY:
                    return
            time.sleep(0.02)
        raise AssertionError(f"Timed out waiting for {target_wid} READY on step {want_step}")

    def _transport_factory(wid: str):
        def _send(_p: Provider, _s: str, _b: str, obs: dict[str, Any]) -> dict[str, Any]:
            assert orch_ref and isinstance(orch_ref[0]._board, FreeCollabBoardService)
            b = orch_ref[0]._board
            cur_step = b.summary().step_index
            key = (wid, cur_step)
            turns[key] = turns.get(key, 0) + 1
            n = turns[key]
            obs.update(
                http_status=200,
                done=True,
                finish="tool_calls",
                usage={"prompt_tokens": 120, "completion_tokens": 35, "total_tokens": 155},
            )

            # w1: writes & publishes deliverable for step `cur_step`, posts Step 1 note, readies
            if wid == "w1":
                if n == 1:
                    val = "S1_PASS" if cur_step == 1 else ("S2_FAIL" if cur_step == 2 else "S3_PASS")
                    out_file = f"out_step{cur_step}.txt"
                    if arm == Arm.GIT:
                        cmd = (
                            "set -eu; "
                            f"test -f docs/step{cur_step}.md; "
                            f"printf '{val}\\n' > {out_file}; "
                            f"git add {out_file} && git commit -m 'w1 s{cur_step}' && "
                            "git push origin HEAD:main"
                        )
                    else:
                        cmd = f"pf_test_write {out_file} {val}"
                    return _tool_call_msg(f"w1-s{cur_step}-1", cmd)
                if n == 2 and arm == Arm.PF:
                    return _tool_call_msg(f"w1-s{cur_step}-pub", f"pf_test_publish w1-s{cur_step}")
                if (arm == Arm.GIT and n == 2) or (arm == Arm.PF and n == 3):
                    if cur_step == 1:
                        return _tool_call_msg("w1-s1-note", 'board note "STEP1_TEAM_INHERITED_NOTE"')
                    return _tool_call_msg(f"w1-s{cur_step}-status", "board status")
                return _tool_call_msg(f"w1-s{cur_step}-rdy", f'board ready -m "w1 ready s{cur_step}"')

            # w2: waits for w1 READY, syncs, asserts overlaid doc + deliverable, readies
            if wid == "w2":
                if n == 1:
                    _wait_ready_on_step("w1", cur_step)
                    if arm == Arm.GIT:
                        cmd = f"set -eu; git pull --no-edit origin main; test -f docs/step{cur_step}.md"
                    else:
                        cmd = "pf_test_sync"
                    return _tool_call_msg(f"w2-s{cur_step}-sync", cmd)
                return _tool_call_msg(f"w2-s{cur_step}-rdy", f'board ready -m "w2 ready s{cur_step}"')

            # w3: waits for w1 & w2 READY, syncs, readies LAST -> verifier -> finalizes step
            if n == 1:
                _wait_ready_on_step("w1", cur_step)
                _wait_ready_on_step("w2", cur_step)
                cmd = "set -eu; git pull --no-edit origin main" if arm == Arm.GIT else "pf_test_sync"
                return _tool_call_msg(f"w3-s{cur_step}-sync", cmd)
            if n == 2:
                return _tool_call_msg(f"w3-s{cur_step}-rdy", f'board ready -m "w3 ready s{cur_step}"')
            ep = b.summary().acceptance_epoch
            step_epochs[cur_step] = ep
            return _tool_call_msg(
                f"w3-s{cur_step}-fin",
                f'board finalize --epoch {ep} -m "step {cur_step} finalized"',
            )

        return _send

    orch = MultiWorkerOrchestrator(
        RunConfig(
            run_id=f"TB4-R3-4.5-l2-n3-{arm.value}-001",
            task_dir=task_dir,
            run_dir=run_dir,
            arm=arm,
            provider=_dummy_provider(),
            mode=RunMode.FREE_COLLAB,
            workers_count=3,
            wall_timeout_sec=120.0,
            native_bin_dir=native_bin_dir,
            skip_verifier=False,
            watchdog_interval_sec=0.05,
            shutdown_grace_sec=10.0,
            transport_factory=_transport_factory,
            wait=lambda _s: None,
        ),
        adapter=adapter,
    )
    orch_ref.append(orch)
    res = orch.run()

    # 1) MT-06 fail-continue & summary / chain_report.json
    assert res.run_state.status == RunStatus.COMPLETED
    assert res.run_state.total_steps == 3
    assert res.run_state.completed_steps == 3
    assert len(res.step_results) == 3
    assert [r["reward"] for r in res.step_results] == [1.0, 0.0, 1.0]
    assert res.multi_step_summary is not None
    assert res.multi_step_summary["full_chain_pass"] is False
    assert res.multi_step_summary["chain_mean_reward"] == pytest.approx(2.0 / 3.0)

    chain_report = json.loads((run_dir / "steps" / "chain_report.json").read_text(encoding="utf-8"))
    summary_raw = json.loads((run_dir / SUMMARY_FILENAME).read_text(encoding="utf-8"))
    assert chain_report["full_chain_pass"] is False
    assert chain_report["chain_mean_reward"] == pytest.approx(2.0 / 3.0)
    assert [s["reward"] for s in summary_raw["multi_step"]["steps"]] == [1.0, 0.0, 1.0]

    # 2) Acceptance epochs strictly increased across steps & Step 1 note preserved in board.sqlite3
    assert step_epochs[1] < step_epochs[2] < step_epochs[3]
    with sqlite3.connect(f"file:{run_dir / BOARD_DB_FILENAME}?mode=ro", uri=True) as con:
        notes = [str(r[0]) for r in con.execute("SELECT body FROM notes").fetchall()]
        assert any("STEP1_TEAM_INHERITED_NOTE" in n for n in notes)

    # 3) Zero future-step leakage & preserved sessions across ALL 3 workers
    all_attempts = _extract_worker_attempt_records(run_dir, ("w1", "w2", "w3"))
    for wid, recs in all_attempts.items():
        _assert_zero_future_leakage_in_attempts(recs, worker_label=f"n3-{arm.value}-{wid}")

    # 4) Immutable per-step snapshots & zero top-level .git
    assert len(adapter.verify_calls) == 3
    for idx, name in enumerate(("01-init", "02-feature", "03-finalize")):
        snap = run_dir / "steps" / name / "workspace"
        assert compute_workspace_manifest_digest(snap) == adapter.verify_calls[idx]["manifest_digest"]
        assert not (snap / ".git").exists()
    _assert_tree_contains_no_tokens(
        run_dir / "steps" / "01-init" / "workspace",
        (STEP2_WORKDIR_SENTINEL, STEP3_WORKDIR_SENTINEL),
    )
    _assert_tree_contains_no_tokens(
        run_dir / "steps" / "02-feature" / "workspace",
        (STEP3_WORKDIR_SENTINEL,),
    )

    # 5) Preserved Git commits / PF publications & zero cross-arm contamination
    if arm == Arm.GIT:
        bare_commits = _git_commit_count(run_dir / GIT_STATE_DIRNAME / "bare.git")
        assert bare_commits >= 7  # seed + 3 overlays + 3 w1 pushes
        assert not (run_dir / PF_STATE_DIRNAME).exists()
        assert not (run_dir / "runtime" / "bin" / "pf").exists()
        assert not (run_dir / "runtime" / "bin" / "pf-trace").exists()
    else:
        pubs, vers = _pf_publication_and_version_counts(run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME)
        assert pubs >= 7  # seed + 3 overlays + 3 w1 publishes
        assert vers >= 9
        assert not (run_dir / GIT_STATE_DIRNAME).exists()


@pytest.mark.parametrize("workers_count", [1, 3])
@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_layer2_min_reward_early_stop_blocks_step3_disclosure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workers_count: int,
    arm: Arm,
) -> None:
    """When Step 2 has `min_reward = 0.5` and scores `0.0`, stop cleanly without revealing Step 3."""
    _install_fake_pf_mounted_session(monkeypatch)
    _patch_host_only_image_inspect(monkeypatch)
    native_bin_dir = _make_host_only_bin_dir(tmp_path)
    task_dir = _create_synthetic_3step_harbor_task(
        tmp_path,
        slug=f"l2-minrew-n{workers_count}-{arm.value}",
        step2_min_reward=0.5,
    )
    seed_dir = _seed_tree(tmp_path / f"seed-mr-n{workers_count}-{arm.value}", {"base.txt": "BASE\n"})
    adapter = _SyntheticMultiStepAdapter(seed_dir, step_verifier=_synthetic_3step_verifier)
    run_dir = tmp_path / f"run-mr-n{workers_count}-{arm.value}"

    if workers_count == 1:
        step_turn = {1: 0, 2: 0}

        def _n1_transport(_p: Provider, _s: str, body: str, obs: dict[str, Any]) -> dict[str, Any]:
            blob = json.dumps(json.loads(body).get("messages") or [], ensure_ascii=False)
            assert STEP3_INSTR_SENTINEL not in blob, "Step 3 leaked despite min_reward gate!"
            cur_step = 2 if STEP2_INSTR_SENTINEL in blob else 1
            step_turn[cur_step] += 1
            obs.update(
                http_status=200,
                done=True,
                finish="tool_calls" if step_turn[cur_step] == 1 else "stop",
                usage={"prompt_tokens": 90, "completion_tokens": 25, "total_tokens": 115},
            )
            if step_turn[cur_step] == 1:
                val = "S1_PASS" if cur_step == 1 else "S2_FAIL"
                return _tool_call_msg(f"mr-s{cur_step}", f"printf '{val}\\n' > out_step{cur_step}.txt")
            return _final_text_msg(f"Done step {cur_step}")

        res = _SingleAgentRunner(
            SingleAgentConfig(
                task_dir=task_dir,
                arm=arm,
                run_dir=run_dir,
                run_id=f"TB4-R3-4.5-mr-n1-{arm.value}-001",
                provider=_dummy_provider(),
                wall_timeout_sec=60.0,
                native_bin_dir=native_bin_dir,
                skip_verifier=False,
                use_local_workspace=True,
                transport=_n1_transport,
                wait=lambda _s: None,
            ),
            adapter=adapter,
        ).run()
        worker_ids = ("w1",)
        ms = res.multi_step_summary
    else:
        monkeypatch.setattr(
            orch_mod,
            "GitRuntime" if arm == Arm.GIT else "PFRuntime",
            _HostOnlyGitRuntime if arm == Arm.GIT else _HostOnlyPFRuntime,
        )
        orch_ref: list[MultiWorkerOrchestrator] = []
        turns: dict[tuple[str, int], int] = {}

        def _wait_rdy(target_wid: str, want_step: int) -> None:
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline and orch_ref:
                b = orch_ref[0]._board
                if isinstance(b, FreeCollabBoardService):
                    rec = b.get_member(target_wid)
                    if b.summary().step_index == want_step and rec is not None and rec.state == MemberLogicalState.READY:
                        return
                time.sleep(0.02)

        def _tf(wid: str):
            def _send(_p: Provider, _s: str, body: str, obs: dict[str, Any]) -> dict[str, Any]:
                blob = json.dumps(json.loads(body).get("messages") or [], ensure_ascii=False)
                assert STEP3_INSTR_SENTINEL not in blob, "Step 3 leaked despite min_reward gate!"
                b = orch_ref[0]._board
                assert isinstance(b, FreeCollabBoardService)
                cur_step = b.summary().step_index
                key = (wid, cur_step)
                turns[key] = turns.get(key, 0) + 1
                n = turns[key]
                obs.update(
                    http_status=200,
                    done=True,
                    finish="tool_calls",
                    usage={"prompt_tokens": 90, "completion_tokens": 25, "total_tokens": 115},
                )
                if wid == "w1":
                    if n == 1:
                        val = "S1_PASS" if cur_step == 1 else "S2_FAIL"
                        if arm == Arm.GIT:
                            cmd = (
                                f"set -eu; printf '{val}\\n' > out_step{cur_step}.txt; "
                                f"git add out_step{cur_step}.txt && git commit -m 's{cur_step}' && "
                                "git push origin HEAD:main"
                            )
                        else:
                            cmd = f"pf_test_write out_step{cur_step}.txt {val}"
                        return _tool_call_msg(f"mr-w1-s{cur_step}-1", cmd)
                    if n == 2 and arm == Arm.PF:
                        return _tool_call_msg(f"mr-w1-s{cur_step}-p", f"pf_test_publish s{cur_step}")
                    return _tool_call_msg(f"mr-w1-s{cur_step}-r", f'board ready -m "s{cur_step}"')
                if wid == "w2":
                    if n == 1:
                        _wait_rdy("w1", cur_step)
                        cmd = "git pull --no-edit origin main" if arm == Arm.GIT else "pf_test_sync"
                        return _tool_call_msg(f"mr-w2-s{cur_step}-s", cmd)
                    return _tool_call_msg(f"mr-w2-s{cur_step}-r", f'board ready -m "s{cur_step}"')
                if n == 1:
                    _wait_rdy("w1", cur_step)
                    _wait_rdy("w2", cur_step)
                    cmd = "git pull --no-edit origin main" if arm == Arm.GIT else "pf_test_sync"
                    return _tool_call_msg(f"mr-w3-s{cur_step}-s", cmd)
                if n == 2:
                    return _tool_call_msg(f"mr-w3-s{cur_step}-r", f'board ready -m "s{cur_step}"')
                ep = b.summary().acceptance_epoch
                return _tool_call_msg(f"mr-w3-s{cur_step}-f", f'board finalize --epoch {ep} -m "s{cur_step}"')

            return _send

        orch = MultiWorkerOrchestrator(
            RunConfig(
                run_id=f"TB4-R3-4.5-mr-n3-{arm.value}-001",
                task_dir=task_dir,
                run_dir=run_dir,
                arm=arm,
                provider=_dummy_provider(),
                mode=RunMode.FREE_COLLAB,
                workers_count=3,
                wall_timeout_sec=90.0,
                native_bin_dir=native_bin_dir,
                skip_verifier=False,
                watchdog_interval_sec=0.05,
                shutdown_grace_sec=10.0,
                transport_factory=_tf,
                wait=lambda _s: None,
            ),
            adapter=adapter,
        )
        orch_ref.append(orch)
        res = orch.run()
        worker_ids = ("w1", "w2", "w3")
        ms = res.multi_step_summary

    assert ms is not None
    assert ms["completed_steps"] == 2
    assert ms["stopped_by_min_reward"] is True
    assert ms["stopped_early"] is True
    assert ms["full_chain_pass"] is False
    assert [s["reward"] for s in ms["steps"]] == [1.0, 0.0]
    assert not (run_dir / "steps" / "03-finalize").exists()

    # Neither model inputs nor final workspace/snapshots may contain Step 3 instruction or workdir!
    for wid, recs in _extract_worker_attempt_records(run_dir, worker_ids).items():
        for rec in recs:
            assert STEP3_INSTR_SENTINEL not in rec["blob"], f"{wid} saw Step 3 instruction"
            assert STEP3_WORKDIR_SENTINEL not in rec["blob"], f"{wid} saw Step 3 workdir"
            assert "03-finalize" not in rec["blob"], f"{wid} saw Step 3 name"
    final_dir = (run_dir / FINAL_WORKSPACE_DIRNAME) if workers_count == 1 else (run_dir / VERIFIER_DIRNAME / "trunk-export")
    assert final_dir.is_dir()
    assert not (final_dir / "docs" / "step3.md").exists()
    assert (final_dir / "handoff.txt").read_text(encoding="utf-8").strip() == "HANDOFF_STEP2_OVERWRITE"


def test_layer2_cli_max_steps_parsing_and_forwarding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify CLI `--max-steps` validation, forwarding to single & team runners, and JSON summary fields."""
    task_dir = _create_synthetic_3step_harbor_task(tmp_path, slug="cli-max-steps-task")
    monkeypatch.setenv("MOCK_KEY", "test-key")
    monkeypatch.setattr(cli_mod, "resolve_provider", lambda **_kw: _dummy_provider())

    # 1) Invalid `--max-steps 0` must be rejected by argparse.
    with pytest.raises(SystemExit) as exc_info:
        cli_mod.main(
            [
                "--task",
                str(task_dir),
                "--arm",
                "git",
                "--mode",
                "single",
                "--run-dir",
                str(tmp_path / "cli-invalid"),
                "--max-steps",
                "0",
            ]
        )
    assert exc_info.value.code == 2

    # 2) Valid `--max-steps 2` forwarded to `run_single_agent` (Mode 3: single).
    captured_single: dict[str, Any] = {}

    def _fake_run_single(**kwargs: Any) -> SingleAgentResult:
        captured_single.update(kwargs)
        ms = build_multi_step_summary(
            [
                {"step_index": 1, "step_name": "01-init", "status": "completed", "verified": True, "reward": 1.0, "passed": True},
                {"step_index": 2, "step_name": "02-feature", "status": "completed", "verified": True, "reward": 0.0, "passed": False},
            ],
            total_steps=3,
            selected_steps=2,
            stopped_early=False,
        )
        run_dir = Path(kwargs["run_dir"])
        return SingleAgentResult(
            run_id=kwargs["run_id"],
            task_slug="cli-max-steps-task",
            arm=Arm.GIT,
            run_dir=run_dir,
            run_state=RunState(
                run_id=kwargs["run_id"],
                task_slug="cli-max-steps-task",
                arm=Arm.GIT,
                mode=RunMode.SINGLE,
                status=RunStatus.COMPLETED,
                workers_count=1,
                model="mock-tb4-r3-45",
                provider="mock",
                git_commit_short="0000000",
                total_steps=3,
                completed_steps=2,
            ),
            summary=SummaryMetrics(
                run_id=kwargs["run_id"],
                task_slug="cli-max-steps-task",
                arm=Arm.GIT,
                mode=RunMode.SINGLE,
                status=RunStatus.COMPLETED,
                workers_count=1,
                model="mock-tb4-r3-45",
                provider="mock",
                git_commit_short="0000000",
                started_at="2026-01-01T00:00:00Z",
                multi_step=ms,
            ),
            summary_path=run_dir / SUMMARY_FILENAME,
            final_workspace_dir=run_dir / FINAL_WORKSPACE_DIRNAME,
            verification=None,
            warnings=(),
            turns=4,
            total_tokens=400,
            wall_clock_ms=100,
            step_results=tuple(ms["steps"]),
            multi_step_summary=ms,
        )

    monkeypatch.setattr(cli_mod, "run_single_agent", _fake_run_single)
    rc = cli_mod.main(
        [
            "--task",
            str(task_dir),
            "--arm",
            "git",
            "--mode",
            "single",
            "--run-dir",
            str(tmp_path / "cli-single-ok"),
            "--max-steps",
            "2",
            "--json",
        ]
    )
    assert rc == 0
    assert captured_single["max_steps"] == 2
    out_single = json.loads(capsys.readouterr().out)
    assert out_single["total_steps"] == 3
    assert out_single["completed_steps"] == 2
    assert out_single["partial_mean_reward"] == pytest.approx(0.5)
    assert out_single["reward"] is out_single["chain_mean_reward"] is out_single["full_chain_pass"] is None
    assert out_single["verified_steps"] == 2 and out_single["billed_cost_usd"] is None

    # 3) Valid `--max-steps 2` forwarded to `run_multi_worker` (Mode 4: free-collab).
    captured_team: list[RunConfig] = []

    def _fake_run_team(cfg: RunConfig) -> RunResult:
        captured_team.append(cfg)
        ms = build_multi_step_summary(
            [
                {"step_index": 1, "step_name": "01-init", "status": "completed", "verified": True, "reward": 1.0, "passed": True},
                {"step_index": 2, "step_name": "02-feature", "status": "completed", "verified": True, "reward": 1.0, "passed": True},
            ],
            total_steps=2,
            selected_steps=2,
        )
        return RunResult(
            run_dir=cfg.run_dir,
            run_state=RunState(
                run_id=cfg.run_id,
                task_slug="cli-max-steps-task",
                arm=cfg.arm,
                mode=RunMode.FREE_COLLAB,
                status=RunStatus.COMPLETED,
                workers_count=3,
                model="mock-tb4-r3-45",
                provider="mock",
                git_commit_short="0000000",
                total_steps=2,
                completed_steps=2,
            ),
            summary=SummaryMetrics(
                run_id=cfg.run_id,
                task_slug="cli-max-steps-task",
                arm=cfg.arm,
                mode=RunMode.FREE_COLLAB,
                status=RunStatus.COMPLETED,
                workers_count=3,
                model="mock-tb4-r3-45",
                provider="mock",
                git_commit_short="0000000",
                started_at="2026-01-01T00:00:00Z",
                multi_step=ms,
            ),
            summary_path=cfg.run_dir / SUMMARY_FILENAME,
            verification=None,
            warnings=(),
            step_results=tuple(ms["steps"]),
            multi_step_summary=ms,
        )

    monkeypatch.setattr(cli_mod, "run_multi_worker", _fake_run_team)
    rc_team = cli_mod.main(
        [
            "--task",
            str(task_dir),
            "--arm",
            "pf",
            "--mode",
            "free-collab",
            "--workers",
            "3",
            "--run-dir",
            str(tmp_path / "cli-team-ok"),
            "--max-steps",
            "2",
            "--json",
        ]
    )
    assert rc_team == 0
    assert len(captured_team) == 1
    assert captured_team[0].max_steps == 2
    out_team = json.loads(capsys.readouterr().out)
    assert out_team["full_chain_pass"] is True
    assert out_team["chain_mean_reward"] == pytest.approx(1.0)
    assert out_team["reward"] == 1.0 and out_team["verified_steps"] == 2


@pytest.mark.parametrize("workers_count", [1, 3])
def test_layer2_mid_chain_resume_preserves_prior_steps_without_prompt_duplication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workers_count: int,
) -> None:
    """Mid-Step-2 HOLD + programmatic `resume=True, max_steps=None` preserves Step 1, restores `max_steps=2`,
    avoids duplicating Step 2 prompt, and never discloses Step 3."""
    _patch_host_only_image_inspect(monkeypatch)
    native_bin_dir = _make_host_only_bin_dir(tmp_path)
    task_dir = _create_synthetic_3step_harbor_task(tmp_path, slug=f"l2-resume-n{workers_count}")
    seed_dir = _seed_tree(tmp_path / f"seed-res-n{workers_count}", {"base.txt": "BASE\n"})
    adapter = _SyntheticMultiStepAdapter(seed_dir, step_verifier=_synthetic_3step_verifier)
    run_dir = tmp_path / f"run-res-n{workers_count}"
    run_id = f"TB4-R3-4.5-l2-resume-n{workers_count}-git-001"

    if workers_count == 1:
        s1_calls = {"n": 0}

        def _seg1_transport(_p: Provider, _s: str, body: str, obs: dict[str, Any]) -> dict[str, Any]:
            blob = json.dumps(json.loads(body).get("messages") or [], ensure_ascii=False)
            if STEP2_INSTR_SENTINEL in blob:
                raise GoUsageLimitError("mid-step2 hold")
            s1_calls["n"] += 1
            obs.update(
                http_status=200,
                done=True,
                finish="tool_calls" if s1_calls["n"] == 1 else "stop",
                usage={"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100},
            )
            if s1_calls["n"] == 1:
                return _tool_call_msg("res-n1-s1", "printf 'S1_PASS\\n' > out_step1.txt")
            return _final_text_msg("step 1 complete")

        seg1 = _SingleAgentRunner(
            SingleAgentConfig(
                task_dir=task_dir,
                arm=Arm.GIT,
                run_dir=run_dir,
                run_id=run_id,
                provider=_dummy_provider(),
                wall_timeout_sec=60.0,
                max_steps=2,
                native_bin_dir=native_bin_dir,
                skip_verifier=False,
                use_local_workspace=True,
                transport=_seg1_transport,
                wait=lambda _s: None,
            ),
            adapter=adapter,
        ).run()
        assert seg1.run_state.status == RunStatus.HOLD
        assert len(seg1.step_results) == 1

        s2_calls = {"n": 0}

        def _seg2_transport(_p: Provider, _s: str, body: str, obs: dict[str, Any]) -> dict[str, Any]:
            msgs = json.loads(body).get("messages") or []
            blob = json.dumps(msgs, ensure_ascii=False)
            assert STEP3_INSTR_SENTINEL not in blob
            assert STEP2_INSTR_SENTINEL in blob
            s2_calls["n"] += 1
            obs.update(
                http_status=200,
                done=True,
                finish="tool_calls" if s2_calls["n"] == 1 else "stop",
                usage={"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100},
            )
            if s2_calls["n"] == 1:
                return _tool_call_msg("res-n1-s2", "printf 'S2_PASS\\n' > out_step2.txt")
            return _final_text_msg("step 2 complete")

        seg2 = _SingleAgentRunner(
            SingleAgentConfig(
                task_dir=task_dir,
                arm=Arm.GIT,
                run_dir=run_dir,
                run_id=run_id,
                provider=_dummy_provider(),
                wall_timeout_sec=60.0,
                max_steps=None,
                resume=True,
                native_bin_dir=native_bin_dir,
                skip_verifier=False,
                use_local_workspace=True,
                transport=_seg2_transport,
                wait=lambda _s: None,
            ),
            adapter=adapter,
        ).run()
        final_res: Any = seg2
        worker_ids: tuple[str, ...] = ("w1",)
    else:
        monkeypatch.setattr(orch_mod, "GitRuntime", _HostOnlyGitRuntime)
        ready_saw_step1_overlay: list[bool] = []
        orch1_ref: list[MultiWorkerOrchestrator] = []
        t1: dict[tuple[str, int], int] = {}

        def _on_ready_check(handles: dict[str, Any]) -> None:
            wt = handles["w1"].worktree_dir
            ready_saw_step1_overlay.append((wt / "docs" / "step1.md").is_file())

        def _wait_rdy(ref: list[MultiWorkerOrchestrator], wid: str, step: int) -> None:
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline and ref:
                b = ref[0]._board
                if isinstance(b, FreeCollabBoardService):
                    rec = b.get_member(wid)
                    if b.summary().step_index == step and rec is not None and rec.state == MemberLogicalState.READY:
                        return
                time.sleep(0.02)

        def _tf1(wid: str):
            def _send(_p: Provider, _s: str, _b: str, obs: dict[str, Any]) -> dict[str, Any]:
                b = orch1_ref[0]._board
                assert isinstance(b, FreeCollabBoardService)
                cur_step = b.summary().step_index
                if cur_step == 2:
                    raise GoUsageLimitError("mid-step2 team hold")
                key = (wid, cur_step)
                t1[key] = t1.get(key, 0) + 1
                n = t1[key]
                obs.update(
                    http_status=200,
                    done=True,
                    finish="tool_calls",
                    usage={"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100},
                )
                if wid == "w1":
                    if n == 1:
                        return _tool_call_msg(
                            "r-w1-s1",
                            "set -eu; printf 'S1_PASS\\n' > out_step1.txt; "
                            "git add out_step1.txt && git commit -m 's1' && git push origin HEAD:main",
                        )
                    return _tool_call_msg("r-w1-s1-r", 'board ready -m "s1"')
                if wid == "w2":
                    if n == 1:
                        _wait_rdy(orch1_ref, "w1", 1)
                        return _tool_call_msg("r-w2-s1", "git pull --no-edit origin main")
                    return _tool_call_msg("r-w2-s1-r", 'board ready -m "s1"')
                if n == 1:
                    _wait_rdy(orch1_ref, "w1", 1)
                    _wait_rdy(orch1_ref, "w2", 1)
                    return _tool_call_msg("r-w3-s1", "git pull --no-edit origin main")
                if n == 2:
                    return _tool_call_msg("r-w3-s1-r", 'board ready -m "s1"')
                ep = b.summary().acceptance_epoch
                return _tool_call_msg("r-w3-s1-f", f'board finalize --epoch {ep} -m "s1"')

            return _send

        orch1 = MultiWorkerOrchestrator(
            RunConfig(
                run_id=run_id,
                task_dir=task_dir,
                run_dir=run_dir,
                arm=Arm.GIT,
                provider=_dummy_provider(),
                mode=RunMode.FREE_COLLAB,
                workers_count=3,
                wall_timeout_sec=90.0,
                max_steps=2,
                native_bin_dir=native_bin_dir,
                skip_verifier=False,
                watchdog_interval_sec=0.05,
                shutdown_grace_sec=10.0,
                transport_factory=_tf1,
                wait=lambda _s: None,
                on_workers_ready=_on_ready_check,
            ),
            adapter=adapter,
        )
        orch1_ref.append(orch1)
        seg1_team = orch1.run()
        assert ready_saw_step1_overlay == [True], "on_workers_ready must run AFTER Step 1 workdir overlay"
        assert seg1_team.run_state.status == RunStatus.HOLD
        assert len(seg1_team.step_results) == 1

        orch2_ref: list[MultiWorkerOrchestrator] = []
        t2: dict[str, int] = {}

        def _tf2(wid: str):
            def _send(_p: Provider, _s: str, body: str, obs: dict[str, Any]) -> dict[str, Any]:
                blob = json.dumps(json.loads(body).get("messages") or [], ensure_ascii=False)
                assert STEP3_INSTR_SENTINEL not in blob
                b = orch2_ref[0]._board
                assert isinstance(b, FreeCollabBoardService)
                assert b.summary().step_index == 2, f"Resume should stay on Step 2, got {b.summary().step_index}"
                t2[wid] = t2.get(wid, 0) + 1
                n = t2[wid]
                obs.update(
                    http_status=200,
                    done=True,
                    finish="tool_calls",
                    usage={"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100},
                )
                if wid == "w1":
                    if n == 1:
                        return _tool_call_msg(
                            "r-w1-s2",
                            "set -eu; printf 'S2_PASS\\n' > out_step2.txt; "
                            "git add out_step2.txt && git commit -m 's2' && git push origin HEAD:main",
                        )
                    return _tool_call_msg("r-w1-s2-r", 'board ready -m "s2"')
                if wid == "w2":
                    if n == 1:
                        _wait_rdy(orch2_ref, "w1", 2)
                        return _tool_call_msg("r-w2-s2", "git pull --no-edit origin main")
                    return _tool_call_msg("r-w2-s2-r", 'board ready -m "s2"')
                if n == 1:
                    _wait_rdy(orch2_ref, "w1", 2)
                    _wait_rdy(orch2_ref, "w2", 2)
                    return _tool_call_msg("r-w3-s2", "git pull --no-edit origin main")
                if n == 2:
                    return _tool_call_msg("r-w3-s2-r", 'board ready -m "s2"')
                ep = b.summary().acceptance_epoch
                return _tool_call_msg("r-w3-s2-f", f'board finalize --epoch {ep} -m "s2"')

            return _send

        orch2 = MultiWorkerOrchestrator(
            RunConfig(
                run_id=run_id,
                task_dir=task_dir,
                run_dir=run_dir,
                arm=Arm.GIT,
                provider=_dummy_provider(),
                mode=RunMode.FREE_COLLAB,
                workers_count=3,
                wall_timeout_sec=90.0,
                max_steps=None,
                resume=True,
                native_bin_dir=native_bin_dir,
                skip_verifier=False,
                watchdog_interval_sec=0.05,
                shutdown_grace_sec=10.0,
                transport_factory=_tf2,
                wait=lambda _s: None,
            ),
            adapter=adapter,
        )
        orch2_ref.append(orch2)
        final_res = orch2.run()
        worker_ids = ("w1", "w2", "w3")

    assert final_res.run_state.status == RunStatus.COMPLETED
    assert len(final_res.step_results) == 2
    assert [r["step_name"] for r in final_res.step_results] == ["01-init", "02-feature"]
    assert [r["reward"] for r in final_res.step_results] == [1.0, 1.0]
    assert not (run_dir / "steps" / "03-finalize").exists()

    # Step 2 prompt must appear EXACTLY ONCE (zero prompt duplication on resume) and Step 3 must never leak!
    for wid, recs in _extract_worker_attempt_records(run_dir, worker_ids).items():
        last_msgs = recs[-1]["messages"]
        s2_prompt_occurrences = sum(
            1 for m in last_msgs if m.get("role") == "user" and STEP2_INSTR_SENTINEL in str(m.get("content") or "")
        )
        assert s2_prompt_occurrences == 1, f"{wid} duplicated Step 2 prompt on resume: {s2_prompt_occurrences}"
        assert STEP3_INSTR_SENTINEL not in recs[-1]["blob"]


# ===========================================================================
# LAYER 3 — Real Docker + Real `libfuse3` + Real `GitRpcServer` + Real `libstorage`
# ===========================================================================


@pytest.mark.skipif(
    not (_has_docker_image(PYTHONLESS_IMAGE) and _has_fuse_support() and _has_native_binaries()),
    reason="Real Docker busybox image, FUSE user_allow_other, or C11 static binaries unavailable",
)
@pytest.mark.parametrize("workers_count", [1, 3])
@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_layer3_real_docker_fuse_four_arm_synthetic_workdir_progression(
    tmp_path: Path,
    workers_count: int,
    arm: Arm,
) -> None:
    """Real Docker + real libfuse3 + real GitRpcServer + real C11 binaries across 3-step workdir overlays."""
    task_dir = _create_synthetic_3step_harbor_task(
        tmp_path,
        slug=f"l3-real-n{workers_count}-{arm.value}",
    )
    seed_dir = _seed_tree(tmp_path / f"seed-l3-n{workers_count}-{arm.value}", {"base.txt": "REAL_BASE\n"})
    adapter = _SyntheticMultiStepAdapter(
        seed_dir,
        image=PYTHONLESS_IMAGE,
        step_verifier=_synthetic_3step_verifier,
        real_docker_inspect=True,
    )
    run_id = f"TB4-R3-4.5-l3-synth-n{workers_count}-{arm.value}-001"
    run_dir = tmp_path / f"run-l3-n{workers_count}-{arm.value}"

    if workers_count == 1:
        step_turn = {1: 0, 2: 0, 3: 0}

        def _n1_transport(_p: Provider, _s: str, body: str, obs: dict[str, Any]) -> dict[str, Any]:
            blob = json.dumps(json.loads(body).get("messages") or [], ensure_ascii=False)
            cur_step = 3 if STEP3_INSTR_SENTINEL in blob else (2 if STEP2_INSTR_SENTINEL in blob else 1)
            step_turn[cur_step] += 1
            t = step_turn[cur_step]
            obs.update(
                http_status=200,
                done=True,
                finish="tool_calls" if t == 1 else "stop",
                usage={"prompt_tokens": 130, "completion_tokens": 35, "total_tokens": 165},
            )
            if t == 1:
                if cur_step == 1:
                    cmd = (
                        "set -eu; "
                        "! command -v board >/dev/null 2>&1; "
                        "test \"$(cat docs/step1.md)\" = 'STEP1_DOC_V1'; "
                        "test \"$(./scripts/check1.sh)\" = 'STEP1_EXEC_OK'; "
                        "test ! -e keep_only/.gitkeep; "
                        "printf 'S1_PASS\\n' > out_step1.txt"
                    )
                    if arm == Arm.GIT:
                        cmd += "; ! command -v pf >/dev/null 2>&1; git add out_step1.txt && git commit -m 'l3 n1 s1'"
                    else:
                        cmd += "; command -v pf >/dev/null 2>&1; pf status"
                elif cur_step == 2:
                    # Step 2 overlaid files MUST be immediately visible inside the SAME live container (zero remount!)
                    cmd = (
                        "set -eu; "
                        f"test \"$(cat docs/step2.md)\" = '{STEP2_WORKDIR_SENTINEL}'; "
                        "test \"$(cat handoff.txt)\" = 'HANDOFF_STEP2_OVERWRITE'; "
                        "test \"$(./scripts/check2.sh)\" = 'STEP2_EXEC_OK'; "
                        "test ! -e placeholder/.gitkeep; "
                        "printf 'S2_FAIL\\n' > out_step2.txt"
                    )
                    if arm == Arm.GIT:
                        cmd += "; git add out_step2.txt && git commit -m 'l3 n1 s2'"
                else:
                    cmd = (
                        "set -eu; "
                        f"test \"$(cat docs/step3.md)\" = '{STEP3_WORKDIR_SENTINEL}'; "
                        "test \"$(cat handoff.txt)\" = 'HANDOFF_STEP3_FINAL'; "
                        "printf 'S3_PASS\\n' > out_step3.txt"
                    )
                    if arm == Arm.GIT:
                        cmd += "; git add out_step3.txt && git commit -m 'l3 n1 s3'"
                return _tool_call_msg(f"l3-n1-s{cur_step}", cmd)
            return _final_text_msg(f"Real N=1 step {cur_step} done.")

        res = _SingleAgentRunner(
            SingleAgentConfig(
                task_dir=task_dir,
                arm=arm,
                run_dir=run_dir,
                run_id=run_id,
                provider=_dummy_provider(),
                wall_timeout_sec=120.0,
                skip_verifier=False,
                use_local_workspace=False,
                transport=_n1_transport,
                wait=lambda _s: None,
            ),
            adapter=adapter,
        ).run()
        worker_ids: tuple[str, ...] = ("w1",)
    else:
        orch_ref: list[MultiWorkerOrchestrator] = []
        turns: dict[tuple[str, int], int] = {}
        seen_containers_by_step: dict[int, dict[str, str]] = {}

        def _wait_rdy(target_wid: str, want_step: int) -> None:
            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline and orch_ref:
                b = orch_ref[0]._board
                if isinstance(b, FreeCollabBoardService):
                    rec = b.get_member(target_wid)
                    if b.summary().step_index == want_step and rec is not None and rec.state == MemberLogicalState.READY:
                        return
                time.sleep(0.05)
            raise AssertionError(f"Timed out waiting for {target_wid} READY on step {want_step}")

        def _tf(wid: str):
            def _send(_p: Provider, _s: str, _b: str, obs: dict[str, Any]) -> dict[str, Any]:
                b = orch_ref[0]._board
                assert isinstance(b, FreeCollabBoardService)
                cur_step = b.summary().step_index
                rt = orch_ref[0]._runtime
                if rt is not None and hasattr(rt, "_workers") and wid in rt._workers:
                    seen_containers_by_step.setdefault(cur_step, {})[wid] = rt._workers[wid].container_name
                key = (wid, cur_step)
                turns[key] = turns.get(key, 0) + 1
                n = turns[key]
                obs.update(
                    http_status=200,
                    done=True,
                    finish="tool_calls",
                    usage={"prompt_tokens": 140, "completion_tokens": 40, "total_tokens": 180},
                )
                if wid == "w1":
                    if n == 1:
                        val = "S1_PASS" if cur_step == 1 else ("S2_FAIL" if cur_step == 2 else "S3_PASS")
                        doc_want = (
                            "STEP1_DOC_V1"
                            if cur_step == 1
                            else (STEP2_WORKDIR_SENTINEL if cur_step == 2 else STEP3_WORKDIR_SENTINEL)
                        )
                        handoff_want = (
                            "HANDOFF_STEP1"
                            if cur_step == 1
                            else ("HANDOFF_STEP2_OVERWRITE" if cur_step == 2 else "HANDOFF_STEP3_FINAL")
                        )
                        exec_check = (
                            "test \"$(./scripts/check1.sh)\" = 'STEP1_EXEC_OK'; "
                            if cur_step == 1
                            else ("test \"$(./scripts/check2.sh)\" = 'STEP2_EXEC_OK'; " if cur_step == 2 else "")
                        )
                        if arm == Arm.GIT:
                            cmd = (
                                "set -eu; "
                                f"test \"$(cat docs/step{cur_step}.md)\" = '{doc_want}'; "
                                f"test \"$(cat handoff.txt)\" = '{handoff_want}'; "
                                f"{exec_check}"
                                f"printf '{val}\\n' > out_step{cur_step}.txt; "
                                f"git add out_step{cur_step}.txt && git commit -m 'real w1 s{cur_step}' && "
                                "git push origin HEAD:main"
                            )
                        else:
                            cmd = (
                                "set -eu; "
                                f"test \"$(cat docs/step{cur_step}.md)\" = '{doc_want}'; "
                                f"test \"$(cat handoff.txt)\" = '{handoff_want}'; "
                                f"{exec_check}"
                                f"printf '{val}\\n' > out_step{cur_step}.txt; "
                                f"pf publish out_step{cur_step}.txt -m 'real w1 s{cur_step}'"
                            )
                        if cur_step == 1:
                            cmd += '; board note "REAL_STEP1_NOTE_PERSISTS"'
                        return _tool_call_msg(f"l3-w1-s{cur_step}-1", cmd)
                    return _tool_call_msg(f"l3-w1-s{cur_step}-r", f'board ready -m "w1 ready s{cur_step}"')
                if wid == "w2":
                    if n == 1:
                        _wait_rdy("w1", cur_step)
                        sync_cmd = "git pull --no-edit origin main" if arm == Arm.GIT else "pf sync"
                        cmd = (
                            f"set -eu; {sync_cmd}; "
                            f"test -f docs/step{cur_step}.md; "
                            f"test -f out_step{cur_step}.txt"
                        )
                        return _tool_call_msg(f"l3-w2-s{cur_step}-1", cmd)
                    return _tool_call_msg(f"l3-w2-s{cur_step}-r", f'board ready -m "w2 ready s{cur_step}"')
                if n == 1:
                    _wait_rdy("w1", cur_step)
                    _wait_rdy("w2", cur_step)
                    sync_cmd = "git pull --no-edit origin main" if arm == Arm.GIT else "pf sync"
                    return _tool_call_msg(f"l3-w3-s{cur_step}-1", f"set -eu; {sync_cmd}")
                if n == 2:
                    return _tool_call_msg(f"l3-w3-s{cur_step}-r", f'board ready -m "w3 ready s{cur_step}"')
                ep = b.summary().acceptance_epoch
                return _tool_call_msg(
                    f"l3-w3-s{cur_step}-f",
                    f'board finalize --epoch {ep} -m "real s{cur_step}"',
                )

            return _send

        orch = MultiWorkerOrchestrator(
            RunConfig(
                run_id=run_id,
                task_dir=task_dir,
                run_dir=run_dir,
                arm=arm,
                provider=_dummy_provider(),
                mode=RunMode.FREE_COLLAB,
                workers_count=3,
                wall_timeout_sec=180.0,
                skip_verifier=False,
                watchdog_interval_sec=0.05,
                shutdown_grace_sec=15.0,
                transport_factory=_tf,
                wait=lambda _s: None,
            ),
            adapter=adapter,
        )
        orch_ref.append(orch)
        res = orch.run()
        worker_ids = ("w1", "w2", "w3")
        # Same live Docker containers MUST be reused across Steps 1, 2, 3 (zero container recreation!)
        assert seen_containers_by_step[1] == seen_containers_by_step[2] == seen_containers_by_step[3]

    assert res.run_state.status == RunStatus.COMPLETED
    assert res.multi_step_summary is not None
    assert res.multi_step_summary["full_chain_pass"] is False
    assert res.multi_step_summary["chain_mean_reward"] == pytest.approx(2.0 / 3.0)
    assert [r["reward"] for r in res.step_results] == [1.0, 0.0, 1.0]

    # Zero residual containers or FUSE mounts + clean SQLite WAL
    _assert_zero_orphan_containers_and_mounts(run_id, run_dir)
    if arm == Arm.PF:
        _assert_wal_truncated(run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME)
        pubs, vers = _pf_publication_and_version_counts(run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME)
        assert pubs >= (3 if workers_count == 1 else 7)
        assert vers >= 6
    else:
        assert _git_commit_count(run_dir / GIT_STATE_DIRNAME / "bare.git") >= (1 if workers_count == 1 else 7)

    # Zero future-step leakage & preserved sessions across all workers
    for wid, recs in _extract_worker_attempt_records(run_dir, worker_ids).items():
        _assert_zero_future_leakage_in_attempts(recs, worker_label=f"l3-n{workers_count}-{arm.value}-{wid}")


class _FastLibstorageHarborAdapter(HarborAdapter):
    """Real HarborAdapter for `libstorage-gopath-to-go1.25`: real load_task, real cached image,
    real seed extraction, real runtime inspection — with fast deterministic per-step verification."""

    def __init__(self) -> None:
        super().__init__(docker_bin="docker")
        self.verify_calls: list[dict[str, Any]] = []

    def verify_workspace(self, _spec: Any, workspace_dir: Path, **kwargs: Any) -> VerificationResult:
        step_name = kwargs.get("step_name")
        log_dir = kwargs.get("log_dir")
        if log_dir is not None:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
        snap = Path(workspace_dir)
        assert not (snap / ".git").exists(), f"Top-level .git leaked into libstorage snapshot {snap}"
        if step_name == "01-modules-and-toolchain":
            ok = (
                (snap / ".gitignore").is_file()
                and (snap / "tb4_step1_marker.txt").is_file()
                and (snap / "tb4_step1_marker.txt").read_text(encoding="utf-8").strip() == "LIBSTORAGE_S1_OK"
            )
        elif step_name == "02-context-propagation":
            ok = (
                (snap / ".gitignore").is_file()
                and (snap / "tb4_step1_marker.txt").is_file()
                and (snap / "tb4_step2_marker.txt").is_file()
                and (snap / "tb4_step2_marker.txt").read_text(encoding="utf-8").strip() == "LIBSTORAGE_S2_OK"
            )
        else:
            raise AssertionError(f"Unexpected libstorage step_name={step_name!r}")
        self.verify_calls.append(
            {
                "step_name": step_name,
                "workspace_dir": snap,
                "manifest_digest": compute_workspace_manifest_digest(snap),
                "ok": ok,
            }
        )
        return VerificationResult(
            reward=1.0 if ok else 0.0,
            verified=True,
            exit_code=0 if ok else 1,
            ctrf_passed=1 if ok else 0,
            ctrf_failed=0 if ok else 1,
            ctrf_total=1,
            reward_source="fast-libstorage-verifier",
            log_dir=Path(log_dir) if log_dir else None,
        )


@pytest.mark.skipif(
    not (
        LIBSTORAGE_TASK_DIR.is_dir()
        and _has_docker_image(LIBSTORAGE_IMAGE)
        and _has_fuse_support()
        and _has_native_binaries()
    ),
    reason="Read-only Multi-step-SWE libstorage task, cached agent image, FUSE, or C11 binaries unavailable",
)
@pytest.mark.parametrize("workers_count", [1, 3])
@pytest.mark.parametrize("arm", [Arm.GIT, Arm.PF])
def test_layer3_real_libstorage_2step_progression_with_builder_uid(
    tmp_path: Path,
    workers_count: int,
    arm: Arm,
) -> None:
    """Real `libstorage-gopath-to-go1.25` 2-step (`max_steps=2`) progression across `{N=1, N=3} × {Git, PF}`.

    Verifies:
    - Real read-only `Multi-step-SWE` task loading & real seed extraction from cached Go 1.25 image.
    - Clean `workdir_dir=None` no-op transition between Step 1 (`01-modules-and-toolchain`)
      and Step 2 (`02-context-propagation`).
    - Non-root `builder` (uid 1001) read/exec access inside live containers on BOTH Git and PF arms
      in Steps 1 and 2 via `su builder -c ...`.
    - Exact Step 1 & Step 2 instruction delivery with ZERO Step 3–8 leakage in every model request.
    - Preserved Git/PF history & member sessions and zero orphan containers or FUSE mounts.
    """
    adapter = _FastLibstorageHarborAdapter()
    run_id = f"TB4-R3-4.5-libstorage-n{workers_count}-{arm.value}-001"
    run_dir = tmp_path / f"run-libstorage-n{workers_count}-{arm.value}"

    if workers_count == 1:
        step_turn = {1: 0, 2: 0}

        def _n1_transport(_p: Provider, _s: str, body: str, obs: dict[str, Any]) -> dict[str, Any]:
            blob = json.dumps(json.loads(body).get("messages") or [], ensure_ascii=False)
            cur_step = 2 if "02-context-propagation" in blob else 1
            step_turn[cur_step] += 1
            t = step_turn[cur_step]
            obs.update(
                http_status=200,
                done=True,
                finish="tool_calls" if t == 1 else "stop",
                usage={"prompt_tokens": 200, "completion_tokens": 50, "total_tokens": 250},
            )
            if t == 1:
                if cur_step == 1:
                    cmd = (
                        "set -eu; "
                        "printf 'LIBSTORAGE_S1_OK\\n' > tb4_step1_marker.txt; "
                        "printf '#!/bin/sh\\necho BUILDER_EXEC_S1\\n' > tb4_builder_check.sh; "
                        "chmod 0755 tb4_builder_check.sh; "
                        "chmod 0644 tb4_step1_marker.txt; "
                        "su builder -c 'test \"$(id -u)\" = \"1001\" && test -r /app/.gitignore && "
                        "test \"$(cat /app/tb4_step1_marker.txt)\" = \"LIBSTORAGE_S1_OK\" && "
                        "test \"$(/app/tb4_builder_check.sh)\" = \"BUILDER_EXEC_S1\"'"
                    )
                    if arm == Arm.GIT:
                        cmd += "; git add tb4_step1_marker.txt tb4_builder_check.sh && git commit -m 'libstorage s1'"
                else:
                    cmd = (
                        "set -eu; "
                        "test \"$(cat tb4_step1_marker.txt)\" = 'LIBSTORAGE_S1_OK'; "
                        "printf 'LIBSTORAGE_S2_OK\\n' > tb4_step2_marker.txt; "
                        "chmod 0644 tb4_step2_marker.txt; "
                        "su builder -c 'test \"$(id -u)\" = \"1001\" && "
                        "test \"$(cat /app/tb4_step1_marker.txt)\" = \"LIBSTORAGE_S1_OK\" && "
                        "test \"$(cat /app/tb4_step2_marker.txt)\" = \"LIBSTORAGE_S2_OK\" && "
                        "test \"$(/app/tb4_builder_check.sh)\" = \"BUILDER_EXEC_S1\"'"
                    )
                    if arm == Arm.GIT:
                        cmd += "; git add tb4_step2_marker.txt && git commit -m 'libstorage s2'"
                return _tool_call_msg(f"lib-n1-s{cur_step}", cmd)
            return _final_text_msg(f"libstorage N=1 step {cur_step} complete.")

        res = _SingleAgentRunner(
            SingleAgentConfig(
                task_dir=LIBSTORAGE_TASK_DIR,
                arm=arm,
                run_dir=run_dir,
                run_id=run_id,
                provider=_dummy_provider(),
                wall_timeout_sec=180.0,
                max_steps=2,
                skip_verifier=False,
                use_local_workspace=False,
                transport=_n1_transport,
                wait=lambda _s: None,
            ),
            adapter=adapter,
        ).run()
        worker_ids: tuple[str, ...] = ("w1",)
    else:
        orch_ref: list[MultiWorkerOrchestrator] = []
        turns: dict[tuple[str, int], int] = {}

        def _wait_rdy(target_wid: str, want_step: int) -> None:
            deadline = time.monotonic() + 25.0
            while time.monotonic() < deadline and orch_ref:
                b = orch_ref[0]._board
                if isinstance(b, FreeCollabBoardService):
                    rec = b.get_member(target_wid)
                    if b.summary().step_index == want_step and rec is not None and rec.state == MemberLogicalState.READY:
                        return
                time.sleep(0.05)
            raise AssertionError(f"Timed out waiting for {target_wid} READY on step {want_step}")

        def _tf(wid: str):
            def _send(_p: Provider, _s: str, _b: str, obs: dict[str, Any]) -> dict[str, Any]:
                b = orch_ref[0]._board
                assert isinstance(b, FreeCollabBoardService)
                cur_step = b.summary().step_index
                key = (wid, cur_step)
                turns[key] = turns.get(key, 0) + 1
                n = turns[key]
                obs.update(
                    http_status=200,
                    done=True,
                    finish="tool_calls",
                    usage={"prompt_tokens": 200, "completion_tokens": 50, "total_tokens": 250},
                )
                if wid == "w1":
                    if n == 1:
                        if cur_step == 1:
                            base_cmd = (
                                "set -eu; "
                                "printf 'LIBSTORAGE_S1_OK\\n' > tb4_step1_marker.txt; "
                                "printf '#!/bin/sh\\necho BUILDER_EXEC_S1\\n' > tb4_builder_check.sh; "
                                "chmod 0755 tb4_builder_check.sh; chmod 0644 tb4_step1_marker.txt; "
                                "su builder -c 'test \"$(id -u)\" = \"1001\" && test -r /app/.gitignore && "
                                "test \"$(/app/tb4_builder_check.sh)\" = \"BUILDER_EXEC_S1\"'"
                            )
                            if arm == Arm.GIT:
                                cmd = (
                                    f"{base_cmd}; "
                                    "git add tb4_step1_marker.txt tb4_builder_check.sh && "
                                    "git commit -m 'libstorage w1 s1' && git push origin HEAD:main"
                                )
                            else:
                                cmd = (
                                    f"{base_cmd}; "
                                    "pf publish tb4_step1_marker.txt tb4_builder_check.sh -m 'libstorage w1 s1'"
                                )
                        else:
                            base_cmd = (
                                "set -eu; "
                                "test \"$(cat tb4_step1_marker.txt)\" = 'LIBSTORAGE_S1_OK'; "
                                "printf 'LIBSTORAGE_S2_OK\\n' > tb4_step2_marker.txt; "
                                "chmod 0644 tb4_step2_marker.txt; "
                                "su builder -c 'test \"$(id -u)\" = \"1001\" && "
                                "test \"$(cat /app/tb4_step2_marker.txt)\" = \"LIBSTORAGE_S2_OK\"'"
                            )
                            if arm == Arm.GIT:
                                cmd = (
                                    f"{base_cmd}; "
                                    "git add tb4_step2_marker.txt && "
                                    "git commit -m 'libstorage w1 s2' && git push origin HEAD:main"
                                )
                            else:
                                cmd = f"{base_cmd}; pf publish tb4_step2_marker.txt -m 'libstorage w1 s2'"
                        return _tool_call_msg(f"lib-w1-s{cur_step}", cmd)
                    return _tool_call_msg(f"lib-w1-s{cur_step}-r", f'board ready -m "w1 s{cur_step}"')
                if wid == "w2":
                    if n == 1:
                        _wait_rdy("w1", cur_step)
                        sync_cmd = "git pull --no-edit origin main" if arm == Arm.GIT else "pf sync"
                        cmd = (
                            f"set -eu; {sync_cmd}; "
                            "su builder -c 'test \"$(id -u)\" = \"1001\" && "
                            "test \"$(cat /app/tb4_step1_marker.txt)\" = \"LIBSTORAGE_S1_OK\" && "
                            "test \"$(/app/tb4_builder_check.sh)\" = \"BUILDER_EXEC_S1\"'"
                        )
                        return _tool_call_msg(f"lib-w2-s{cur_step}", cmd)
                    return _tool_call_msg(f"lib-w2-s{cur_step}-r", f'board ready -m "w2 s{cur_step}"')
                if n == 1:
                    _wait_rdy("w1", cur_step)
                    _wait_rdy("w2", cur_step)
                    sync_cmd = "git pull --no-edit origin main" if arm == Arm.GIT else "pf sync"
                    return _tool_call_msg(f"lib-w3-s{cur_step}-s", f"set -eu; {sync_cmd}")
                if n == 2:
                    return _tool_call_msg(f"lib-w3-s{cur_step}-r", f'board ready -m "w3 s{cur_step}"')
                ep = b.summary().acceptance_epoch
                return _tool_call_msg(
                    f"lib-w3-s{cur_step}-f",
                    f'board finalize --epoch {ep} -m "libstorage s{cur_step}"',
                )

            return _send

        orch = MultiWorkerOrchestrator(
            RunConfig(
                run_id=run_id,
                task_dir=LIBSTORAGE_TASK_DIR,
                run_dir=run_dir,
                arm=arm,
                provider=_dummy_provider(),
                mode=RunMode.FREE_COLLAB,
                workers_count=3,
                wall_timeout_sec=240.0,
                max_steps=2,
                skip_verifier=False,
                watchdog_interval_sec=0.05,
                shutdown_grace_sec=15.0,
                transport_factory=_tf,
                wait=lambda _s: None,
            ),
            adapter=adapter,
        )
        orch_ref.append(orch)
        res = orch.run()
        worker_ids = ("w1", "w2", "w3")

    assert res.run_state.status == RunStatus.COMPLETED
    assert res.run_state.total_steps == 8
    assert res.run_state.completed_steps == 2
    assert len(res.step_results) == 2
    assert [r["step_name"] for r in res.step_results] == [
        "01-modules-and-toolchain",
        "02-context-propagation",
    ]
    assert [r["reward"] for r in res.step_results] == [1.0, 1.0]
    assert res.multi_step_summary is not None
    assert res.multi_step_summary["selected_steps"] == 2
    assert res.multi_step_summary["total_steps"] == 8
    assert res.multi_step_summary["partial_mean_reward"] == pytest.approx(1.0)

    # Step 2 had `workdir_dir=None` -> clean no-op overlay (no noise system overlay commit/publication)
    step2_overlay = res.step_results[1].get("workdir_overlay")
    if isinstance(step2_overlay, dict):
        assert step2_overlay.get("applied") is False
        assert step2_overlay.get("trunk_advanced") is False

    # Verify exact Step 1/2 instruction delivery and ZERO Step 3–8 leakage across EVERY model input!
    for wid, recs in _extract_worker_attempt_records(run_dir, worker_ids).items():
        session_ids = {r["session_id"] for r in recs}
        assert len(session_ids) == 1, f"{wid} reset session across libstorage steps"
        saw_s1 = False
        saw_s2 = False
        for r in recs:
            blob = r["blob"]
            for future_tok in LIBSTORAGE_FUTURE_STEP_SENTINELS:
                assert future_tok not in blob, f"libstorage {wid} attempt {r['attempt_id']} leaked {future_tok!r}"
            if "from a GOPATH project to a Go module" in blob and "context that is actually honored" not in blob:
                saw_s1 = True
                assert "02-context-propagation" not in blob
            if "context that is actually honored" in blob:
                saw_s2 = True
        assert saw_s1 and saw_s2, f"libstorage {wid} missing step instructions: s1={saw_s1}, s2={saw_s2}"

    # Verify preserved Git/PF history & zero orphan containers/mounts
    _assert_zero_orphan_containers_and_mounts(run_id, run_dir)
    if arm == Arm.PF:
        _assert_wal_truncated(run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME)
        pubs, vers = _pf_publication_and_version_counts(run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME)
        if workers_count == 3:
            assert pubs == 3  # pub:1 seed + w1 s1 + w1 s2 (ZERO no-op overlay pub!)
            assert vers >= 3
    else:
        if workers_count == 3:
            assert _git_commit_count(run_dir / GIT_STATE_DIRNAME / "bare.git") == 3  # seed + w1 s1 + w1 s2
        else:
            assert _git_commit_count(run_dir / GIT_STATE_DIRNAME / "worktrees" / "w1", "HEAD") == 3
