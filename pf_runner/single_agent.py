"""Symmetric pure single-agent runner (`--mode single --arm {git,pf}`).

Implements a single-worker (`w1`, `workers_count = 1`) execution harness with 100%
arm symmetry between Git and ProvenanceFS v2:
- ZERO coordination board (`board.sqlite3`, `board` binary, `[INTEGRATION]`,
  `board finalize`, or `[shared]` mounts/prompts).
- Byte-for-byte identical initial baseline extracted from the same Harbor task
  agent image `WORKDIR`:
  * PF arm: `Store.initialize()` seeds `publication #1` (preserving Tier 3 Seed
    reflink and frozen `effective_policy.toml`), dispatches session `w1`, mounts
    real `libfuse3` `MountedSession`, starts `PFRpcServer`, wires `pf-trace` +
    `pf-fsop` + `pf` CLI + `PFAnnotatedToolWorkspace`, wires WP-3
    `make_container_at_base_runner(...)` into both `rpc_runner` and `tool_runner`,
    and wires WP-4 `select_passthrough_dep_entries(...)` +
    `build_trace_skip_prefixes(...)` (with root-owned passthrough cleanup on teardown).
  * Git arm: initializes `git-state/bare.git` (`main` initial commit from the
    exact same seed workspace) and checks out `git-state/worktrees/w1`, starts
    `GitRpcServer` + `pf-fsop` + `.git-rpc` shim with NO `pf-trace` and NO `pf` CLI.
- Strictly symmetric prompts from `pf_runner.single_prompts` (`build_single_agent_system_prompt`,
  `build_single_agent_task_prompt`) with `pinned_task_context` anchored across
  repeated Tier-2 compactions (`[Original Task Requirements]`).
- Direct live-workspace final export (`<run_dir>/final-workspace/`) for Harbor
  verification without requiring `git commit` or `pf publish`.
- Full WP-6 observability (`run_config.json`, real-time `run_state.json`,
  `summary.json`, SIGINT/SIGTERM / `wall_timeout_sec` / `max_total_tokens` / `HOLD`
  clean flush) and non-blocking Operator Sovereignty `--resume`.
"""

from __future__ import annotations

import contextlib
import inspect
import json
import logging
import math
import os
import posixpath
import shutil
import signal
import sqlite3
import stat
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any

from pf_core.cas import try_ficlone
from pf_core.checkpoints import Features as CheckpointFeatures
from pf_core.cli import PFCliDispatcher
from pf_core.cli_format import format_status_text
from pf_core.contracts import (
    CONTAINER_BIN_DIR,
    CONTAINER_FSOP_BIN,
    CONTAINER_TRACE_BIN,
    PF_RPC_DIR,
    PF_RPC_SOCK,
    PF_RPC_SOCK_ENV,
    PF_SESSION_ENV,
    PF_TRACE_DIR,
    PF_WORKSPACE_ROOT_ENV,
    STORE_DB_FILENAME,
    STORE_REQUIRED_TABLES,
)
from pf_core.mount import (
    MountedSession,
    ensure_private_mount_parent,
    is_user_allow_other_enabled,
    send_control_request,
)
from pf_core.rpc import PFRpcServer
from pf_core.store import Store
from pf_core.trace_stream import new_trace_channel
from pf_core.validation import ValidationRunner
from pf_core.view import SCRATCH_INODE_BASE, SHARED_INODE_BASE
from pf_plugins.harbor.adapter import HarborAdapter, SeedWorkspaceInfo
from pf_plugins.harbor.artifacts import (
    WorkspaceSnapshotResult,
    snapshot_workspace_clean,
)
from pf_plugins.harbor.docker import AgentContainer, MountSpec, is_dir_writable_by
from pf_plugins.harbor.results import VerificationResult
from pf_plugins.harbor.spec import HarborTaskSpec, MultiStepSpec
from pf_runner.compaction import (
    build_git_workspace_snapshot,
    build_pf_workspace_snapshot,
    truncate_head_tail,
)
from pf_runner.contracts import (
    CLI_MEASUREMENT_SCHEMA_VERSION,
    CLI_MEASUREMENT_SOURCE_HOST_RPC,
    DEFAULT_COMPACT_TAIL_TOKENS,
    DEFAULT_MAX_TOTAL_TOKENS,
    DEFAULT_RUNNER_NETWORK_POLICY,
    DEFAULT_WALL_TIMEOUT_SEC,
    PF_STATE_DIRNAME,
    RUN_CONFIG_FILENAME,
    RUN_CONFIG_SCHEMA_VERSION,
    RUN_STATE_FILENAME,
    RUNNER_REQUIRED_TABLES,
    SESSION_DB_FILENAME,
    VERIFIER_DIRNAME,
    WORKERS_DIRNAME,
    Arm,
    IntegrityWarning,
    PauseReason,
    ResolvedNetworkConfig,
    RunMode,
    RunState,
    RunStatus,
    StepPhase,
    SummaryMetrics,
    WorkerStateSnapshot,
    WorkerStatus,
    build_multi_step_summary,
    chain_cost,
    chain_outcome,
    chain_progress,
    check_network_resume_drift,
    container_prefix_for_run_id,
    is_standard_run_id,
    load_run_config,
    normalize_step_result,
    resolve_runner_network,
    utc_now_iso,
    write_run_config,
)
from pf_runner.delivery_checkpoints import DeliveryCheckpoints, resolve_checkpoint_features
from pf_runner.git_runtime import (
    GIT_EVENTS_FILENAME,
    GIT_RPC_DIR,
    GIT_RPC_SOCK,
    GIT_SHIM_MARKER,
    GIT_STATE_DIRNAME,
    GitContextToolWorkspace,
    GitRpcServer,
    _chown_container_paths_best_effort,
    _chown_worktree_owner_best_effort,
    _configure_relative_worktrees,
    _copy_seed_without_git,
    _run_host_git,
    _worker_git_env,
    apply_single_git_step_workdir,
    inspect_image_default_path,
)
from pf_runner.host_archive import CliExecRecorderHub, summarize_session_usage
from pf_runner.host_loop import (
    DEFAULT_BASH_TIMEOUT_SEC,
    DEFAULT_FSOP_TIMEOUT_SEC,
    DEFAULT_HOST_NATIVE_BIN_DIR,
    ContainerToolWorkspace,
    LocalToolWorkspace,
    close_pending_step_tools,
    run_session,
)
from pf_runner.host_provider import Provider, send
from pf_runner.ledger import (
    collect_container_cpu_ms,
    collect_host_load_snapshot,
    host_process_cpu_ms,
    init_segment_tracking,
    normalize_run_kind,
)
from pf_runner.metrics import collect_step_accounting, write_summary_metrics
from pf_runner.orchestrator import (
    DEFAULT_TASKS_ROOT,
    _atomic_write_text,
    _bind_cancellable_transport,
    _check_sqlite_required_tables,
    _checkpoint_sqlite_wal,
    _emit_warnings,
    _load_saved_verification,
    _sha256_bytes,
    collect_repo_metadata,
    default_run_id,
    resolve_task_dir,
)
from pf_runner.pf_runtime import (
    PFAnnotatedToolWorkspace,
    _CallContextActivityRecorder,
    _chown_root_owned_best_effort,
    _LockedDispatcher,
    _query_pf_trunk_version,
    _short_control_sock_path,
    apply_single_pf_step_workdir,
    build_trace_skip_prefixes,
    copy_regular_file_reflink,
    make_container_at_base_runner,
    materialize_pf_session,
    materialize_pf_trunk,
    parse_pf_trunk_version,
    select_passthrough_dep_entries,
)
from pf_runner.policy_gen import EFFECTIVE_POLICY_FILENAME, write_effective_policy
from pf_runner.run_lock import (
    ChainStateStore,
    RunDirLock,
    cleanup_stale_export_staging,
    upsert_step_result,
)
from pf_runner.single_prompts import (
    build_single_agent_persistent_context,
    build_single_agent_step_prompt,
    build_single_agent_system_prompt,
    build_single_agent_task_prompt,
)
from pf_runner.step_budget import (
    BudgetExpiryKind,
    StepBudgetTracker,
    resolve_step_agent_timeout,
)
from pf_runner.step_lifecycle import (
    CLOSED_AGENT_STEP_STATUSES,
    StepClosureArbiter,
    StepClosureKind,
    closure_kind_for_pause_reason,
    evaluate_harbor_step_progression,
)
from pf_runner.step_verification import (
    VERIFICATION_PENDING_STATUS,
    audited_step_result,
    compute_verifier_identity,
    load_saved_chain_step_results,
    publish_submission_generation,
    resolve_or_verify_step_submission,
    resolve_submission_type,
    rmtree_force,
)
from pf_runner.step_workspace import (
    collect_prior_committed_manifest_entries,
    has_worker_received_step_reveal,
    is_step_workspace_ready,
    prepare_step_workspace,
    record_step_reveal,
)

logger = logging.getLogger(__name__)

SINGLE_AGENT_WORKER_ID = "w1"
FINAL_WORKSPACE_DIRNAME = "final-workspace"
PF_SINGLE_ALLOWED_BINS: tuple[str, ...] = ("pf", "pf-fsop", "pf-trace")
_COMPACTION_SNAPSHOT_SECTION_MAX_CHARS = 8_000


def _normalize_step_name(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned if cleaned else None


def _callable_accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _resolve_step_name_from_spec(spec: Any, step_index: int | None) -> str | None:
    if step_index is None:
        return None
    multi_step = getattr(spec, "multi_step", None)
    if multi_step is None:
        return None
    for step in getattr(multi_step, "steps", ()):
        if getattr(step, "index", None) == int(step_index):
            resolved = _normalize_step_name(getattr(step, "name", None))
            if resolved is not None:
                return resolved
    return None


def _resolve_pinned_step_spec(
    spec: Any,
    *,
    step_index: int | None,
    step_name: str | None,
) -> MultiStepSpec | None:
    multi_step = getattr(spec, "multi_step", None)
    steps: tuple[MultiStepSpec, ...] = tuple(getattr(multi_step, "steps", ()) or ())
    if not steps:
        return None
    clean_name = _normalize_step_name(step_name)
    if clean_name is not None:
        for st in steps:
            if st.name == clean_name:
                return st
    if step_index is not None:
        for st in steps:
            if st.index == int(step_index):
                return st
    return None


def _spec_deliverables_block(spec: Any) -> str:
    workdir = str(getattr(spec, "workdir", "") or "/app").strip() or "/app"
    raw_artifacts = getattr(spec, "artifacts", None) or ()
    artifact_sources: list[str] = []
    for item in raw_artifacts:
        src = getattr(item, "source", None)
        if isinstance(src, str) and src.strip():
            artifact_sources.append(src.strip())
        elif isinstance(item, str) and item.strip():
            artifact_sources.append(item.strip())
    return ", ".join(artifact_sources) if artifact_sources else workdir


def _read_saved_session_task_id(session_db: Path) -> str | None:
    if not session_db.is_file() or session_db.stat().st_size == 0:
        return None
    try:
        conn = sqlite3.connect(f"file:{session_db.resolve()}?mode=ro", uri=True, timeout=2.0)
    except sqlite3.Error:
        return None
    try:
        row = conn.execute("SELECT state FROM checkpoint WHERE id = 1").fetchone()
        if row and row[0]:
            st = json.loads(str(row[0]))
            if isinstance(st, dict):
                raw = st.get("task_id")
                if isinstance(raw, str) and raw.strip():
                    return raw.strip()
        return None
    except (sqlite3.Error, ValueError, TypeError):
        return None
    finally:
        conn.close()


def _coerce_arm(arm: Arm | str) -> Arm:
    if isinstance(arm, Arm):
        return arm
    if isinstance(arm, str):
        cleaned = arm.strip().lower()
        try:
            return Arm(cleaned)
        except ValueError as exc:
            raise ValueError(f"Unsupported arm {arm!r}; expected 'git' or 'pf'") from exc
    raise ValueError(f"Unsupported arm type {type(arm).__name__}: {arm!r}")


def _infer_preset_protocol(model: str | None) -> str:
    raw = (model or "deepseek-v4.1-flash").strip().lower()
    if "gpt-6.2-sol" in raw or "gpt" in raw or "codex" in raw:
        return "responses"
    return "chat_completions"


def _resolve_single_provider(
    *,
    provider: Provider | None = None,
    model: str | None = None,
    provider_name: str | None = None,
    config_path: Path | str | None = None,
    reasoning_effort: str | None = None,
    reasoning_summary: str | None = None,
    compact_threshold_tokens: int | None = None,
    compact_tail_tokens: int | None = None,
    max_request_seconds: float | None = None,
) -> Provider:
    """Resolve `Provider` from an explicit instance, YAML config, or built-in preset."""
    if provider is not None:
        prov = provider
    elif config_path is not None:
        prov = Provider.load(config_path)
    elif _infer_preset_protocol(model) == "responses":
        prov = Provider.openai_gpt_62_sol()
    else:
        prov = Provider.opencode_deepseek_v41_flash()

    updates: dict[str, Any] = {}
    if model is not None and str(model).strip():
        updates["model"] = str(model).strip()
    if provider_name is not None and str(provider_name).strip():
        updates["provider"] = str(provider_name).strip()
    if reasoning_effort is not None:
        updates["reasoning_effort"] = reasoning_effort
    if reasoning_summary is not None:
        cleaned_summary = str(reasoning_summary).strip()
        updates["reasoning_summary"] = None if cleaned_summary.lower() == "none" else cleaned_summary
    if compact_threshold_tokens is not None:
        updates["compact_threshold_tokens"] = int(compact_threshold_tokens)
    if compact_tail_tokens is not None:
        updates["compact_tail_tokens"] = int(compact_tail_tokens)
    if max_request_seconds is not None:
        updates["max_request_seconds"] = float(max_request_seconds)
    if updates:
        prov = replace(prov, **updates)
    return prov


def _build_single_container_name(
    arm: Arm,
    run_id: str,
    worker_id: str = SINGLE_AGENT_WORKER_ID,
) -> str:
    prefix = container_prefix_for_run_id(run_id)
    raw = f"{prefix}{arm.value}-{run_id.lower()}-{worker_id}-{os.getpid()}"
    return "".join(ch if (ch.isalnum() or ch in "._-") else "-" for ch in raw)[:63].strip("-")


def _prepare_pf_single_bin_dir(target_dir: Path, native_bin_dir: Path) -> None:
    """Populate PF single-agent container bin dir (`pf`, `pf-fsop`, `pf-trace`; strictly NO `board`)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    for name in PF_SINGLE_ALLOWED_BINS:
        src = native_bin_dir / name
        if not src.is_file():
            raise FileNotFoundError(
                f"Required C11 static binary missing: {src}. Run `make -C native all` first."
            )
        dst = target_dir / name
        shutil.copy2(src, dst)
        os.chmod(dst, 0o755)
    # Strictly ensure `board` is NOT exposed in single-agent mode.
    board_dst = target_dir / "board"
    if board_dst.exists() or board_dst.is_symlink():
        board_dst.unlink()


def _prepare_git_single_bin_dir(
    target_dir: Path,
    native_bin_dir: Path,
    *,
    install_git_shim: bool = True,
) -> None:
    """Populate Git single-agent container bin dir (`pf-fsop`, `.git-rpc`, `git` shim; NO `board`/`pf`/`pf-trace`)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    fsop_src = native_bin_dir / "pf-fsop"
    if not fsop_src.is_file():
        raise FileNotFoundError(
            f"Required C11 static binary missing: {fsop_src}. Run `make -C native all` first."
        )
    fsop_dst = target_dir / "pf-fsop"
    shutil.copy2(fsop_src, fsop_dst)
    os.chmod(fsop_dst, 0o755)

    for forbidden in ("board", "pf", "pf-trace"):
        bad = target_dir / forbidden
        if bad.exists() or bad.is_symlink():
            bad.unlink()

    if install_git_shim:
        pf_src = native_bin_dir / "pf"
        if not pf_src.is_file():
            raise FileNotFoundError(
                f"Required C11 static RPC binary missing: {pf_src}. Run `make -C native all` first."
            )
        git_rpc_dst = target_dir / ".git-rpc"
        shutil.copy2(pf_src, git_rpc_dst)
        os.chmod(git_rpc_dst, 0o755)
        git_shim = target_dir / "git"
        git_shim.write_text(
            "#!/bin/sh\n"
            f'exec env PF_RPC_SOCK="{GIT_RPC_SOCK}" "{CONTAINER_BIN_DIR}/.git-rpc" "{GIT_SHIM_MARKER}" "$@"\n',
            encoding="utf-8",
        )
        os.chmod(git_shim, 0o755)
    else:
        for shim_name in (".git-rpc", "git"):
            old = target_dir / shim_name
            if old.exists() or old.is_symlink():
                old.unlink()


def _try_verified_fuse_scratch_ficlone(
    host_file: Path,
    visible_st: os.stat_result,
    dst: Path,
    scratch_root_real: Path,
) -> bool:
    """Attempt Btrfs `FICLONE` from a verified host scratch file matching the visible FUSE object.

    Verifies:
    1. Visible FUSE inode lies in PF's Tier 3 scratch range (`[SCRATCH_INODE_BASE, SHARED_INODE_BASE)`).
    2. `host_file` is a non-symlink regular file contained strictly inside `scratch_root_real`.
    3. Host `(S_IMODE(st_mode), st_size, st_mtime_ns)` matches `visible_st` identically.
    4. Kernel `ioctl(FICLONE)` succeeds.
    Returns `False` (never raises) on any mismatch or reflink failure so callers copy from the
    visible FUSE object instead.
    """
    ino = int(visible_st.st_ino)
    if not (SCRATCH_INODE_BASE <= ino < SHARED_INODE_BASE):
        return False
    try:
        host_st = os.lstat(host_file)
    except OSError:
        return False
    if not stat.S_ISREG(host_st.st_mode):
        return False
    if (
        stat.S_IMODE(host_st.st_mode) != stat.S_IMODE(visible_st.st_mode)
        or int(host_st.st_size) != int(visible_st.st_size)
        or int(host_st.st_mtime_ns) != int(visible_st.st_mtime_ns)
    ):
        return False
    try:
        resolved = host_file.resolve(strict=True)
        if not resolved.is_relative_to(scratch_root_real):
            return False
        with host_file.open("rb") as f_src, dst.open("wb") as f_dst:
            if not try_ficlone(f_src.fileno(), f_dst.fileno()):
                return False
    except OSError:
        with contextlib.suppress(OSError):
            dst.unlink(missing_ok=True)
        return False
    with contextlib.suppress(OSError):
        os.chmod(dst, stat.S_IMODE(visible_st.st_mode))
    return True


def _copy_workspace_tree(
    src: Path,
    dst: Path,
    *,
    exclude_top_level_git: bool = False,
    pf_scratch_root: Path | None = None,
    prefer_reflink: bool = True,
) -> Path:
    """Losslessly export a live workspace tree preserving files, symlinks, and permissions.

    Uses Btrfs `FICLONE` for provably same-origin regular files with lossless copy fallback
    (never hardlinks mutable files). When `src` is a mounted PF FUSE view, verifies zero
    intermediate symlinks and exact `(mode, size, mtime_ns)` parity against host scratch
    before reflinking, otherwise copies directly from the visible workspace.
    """
    src_root = Path(src).resolve()
    dst_root = Path(dst).resolve()
    if dst_root.exists() or dst_root.is_symlink():
        rmtree_force(dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)

    src_is_mount = os.path.ismount(src_root)
    scratch_root_real: Path | None = None
    if prefer_reflink and src_is_mount:
        candidate = pf_scratch_root
        if candidate is None and src_root.parent.name == "mounts":
            sibling = src_root.parent.parent / "sessions" / src_root.name / "scratch"
            if (
                sibling.is_dir()
                and not sibling.is_symlink()
                and (src_root.parent.parent / STORE_DB_FILENAME).is_file()
            ):
                candidate = sibling
        if candidate is not None and candidate.is_dir() and not candidate.is_symlink():
            scratch_root_real = candidate.resolve()

    verified_scratch_dirs: dict[Path, Path | None] = {}

    def _resolve_safe_scratch_dir(rel_dir: Path) -> Path | None:
        if scratch_root_real is None:
            return None
        if rel_dir in verified_scratch_dirs:
            return verified_scratch_dirs[rel_dir]
        cur_p = scratch_root_real
        if rel_dir != Path("."):
            for part in rel_dir.parts:
                cur_p = cur_p / part
                try:
                    pst = os.lstat(cur_p)
                except OSError:
                    verified_scratch_dirs[rel_dir] = None
                    return None
                if not stat.S_ISDIR(pst.st_mode):
                    # Reject symlinks or non-dirs along any intermediate component.
                    verified_scratch_dirs[rel_dir] = None
                    return None
        verified_scratch_dirs[rel_dir] = cur_p
        return cur_p

    dir_modes: list[tuple[Path, int]] = []
    for dirpath, dirnames, filenames in os.walk(src_root, followlinks=False):
        dirnames.sort()
        filenames.sort()
        cur = Path(dirpath)
        rel_dir = cur.relative_to(src_root)
        if exclude_top_level_git and rel_dir == Path("."):
            dirnames[:] = [d for d in dirnames if d != ".git"]
            filenames[:] = [f for f in filenames if f != ".git"]
        target_dir = dst_root if rel_dir == Path(".") else (dst_root / rel_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        kept_dirs: list[str] = []
        for dname in dirnames:
            sp = cur / dname
            dp = target_dir / dname
            if sp.is_symlink():
                if dp.exists() or dp.is_symlink():
                    dp.unlink()
                os.symlink(os.readlink(sp), dp)
            else:
                dp.mkdir(parents=True, exist_ok=True)
                st = os.lstat(sp)
                dir_modes.append((dp, stat.S_IMODE(st.st_mode)))
                kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        safe_scratch_dir = _resolve_safe_scratch_dir(rel_dir) if (src_is_mount and scratch_root_real is not None) else None
        for fname in filenames:
            sp = cur / fname
            dp = target_dir / fname
            st = os.lstat(sp)
            if stat.S_ISLNK(st.st_mode):
                if dp.exists() or dp.is_symlink():
                    dp.unlink()
                os.symlink(os.readlink(sp), dp)
            elif stat.S_ISREG(st.st_mode):
                if src_is_mount:
                    cloned = False
                    if safe_scratch_dir is not None and scratch_root_real is not None:
                        cloned = _try_verified_fuse_scratch_ficlone(
                            safe_scratch_dir / fname,
                            st,
                            dp,
                            scratch_root_real,
                        )
                    if not cloned:
                        shutil.copyfile(sp, dp)
                        with contextlib.suppress(OSError):
                            os.chmod(dp, stat.S_IMODE(st.st_mode))
                else:
                    copy_regular_file_reflink(
                        sp,
                        dp,
                        mode=stat.S_IMODE(st.st_mode),
                        size_bytes=st.st_size,
                        prefer_reflink=prefer_reflink,
                    )

    # Apply directory permissions deepest-first so read-only directories do not block child writes.
    for dpath, dmode in sorted(dir_modes, key=lambda item: len(item[0].parts), reverse=True):
        with contextlib.suppress(OSError):
            os.chmod(dpath, dmode)
    return dst_root


def _init_git_single_workspace(
    git_state_dir: Path,
    seed_dir: Path,
    *,
    slug: str,
    worker_id: str = SINGLE_AGENT_WORKER_ID,
) -> tuple[Path, Path, Path]:
    """Idempotently initialize `git-state/bare.git`, `worktrees.git`, and `worktrees/w1`.

    On `--resume`, if `bare.git` and `worktrees/w1/.git` already exist, preserves them
    in place without clobbering uncommitted or committed edits.
    """
    git_state_dir.mkdir(parents=True, exist_ok=True)
    bare_repo_dir = git_state_dir / "bare.git"
    worktrees_repo_dir = git_state_dir / "worktrees.git"
    worktrees_root = git_state_dir / "worktrees"
    worktrees_root.mkdir(parents=True, exist_ok=True)

    if not bare_repo_dir.exists():
        _run_host_git(
            ["init", "--quiet", "--bare", "--initial-branch=main", str(bare_repo_dir)],
            cwd=git_state_dir,
        )
        tmp_seed = git_state_dir / f".seed-init-{os.getpid()}"
        if tmp_seed.exists():
            shutil.rmtree(tmp_seed)
        tmp_seed.mkdir(parents=True, exist_ok=True)
        try:
            _run_host_git(["init", "--quiet", "--initial-branch=main"], cwd=tmp_seed)
            _copy_seed_without_git(seed_dir, tmp_seed)
            _run_host_git(["add", "-A"], cwd=tmp_seed, env=_worker_git_env("seed"))
            _run_host_git(
                ["commit", "--quiet", "--allow-empty", "-m", f"seed: initialize {slug}"],
                cwd=tmp_seed,
                env=_worker_git_env("seed"),
            )
            _run_host_git(["remote", "add", "origin", str(bare_repo_dir)], cwd=tmp_seed)
            _run_host_git(
                ["push", "--quiet", "-u", "origin", "main"],
                cwd=tmp_seed,
                env=_worker_git_env("seed"),
            )
        finally:
            shutil.rmtree(tmp_seed, ignore_errors=True)

    if not worktrees_repo_dir.exists():
        _run_host_git(
            ["clone", "--quiet", "--bare", str(bare_repo_dir), str(worktrees_repo_dir)],
            cwd=git_state_dir,
        )
        _run_host_git(
            ["config", "remote.origin.fetch", "+refs/heads/*:refs/remotes/origin/*"],
            cwd=worktrees_repo_dir,
        )
        _run_host_git(["fetch", "--quiet", "origin"], cwd=worktrees_repo_dir)
        _run_host_git(["branch", "-f", "_worktree_base", "origin/main"], cwd=worktrees_repo_dir)
        _run_host_git(
            ["symbolic-ref", "HEAD", "refs/heads/_worktree_base"],
            cwd=worktrees_repo_dir,
        )
        _run_host_git(["branch", "-D", "main"], cwd=worktrees_repo_dir, check=False)
        _run_host_git(["config", "pull.rebase", "false"], cwd=worktrees_repo_dir)
        _run_host_git(["config", "push.default", "upstream"], cwd=worktrees_repo_dir)
        _configure_relative_worktrees(worktrees_repo_dir)

    wt_dir = worktrees_root / worker_id
    branch_name = f"worker/{worker_id}"
    if not (wt_dir.is_dir() and (wt_dir / ".git").exists()):
        _run_host_git(["worktree", "prune"], cwd=worktrees_repo_dir, check=False)
        _run_host_git(["fetch", "--quiet", "origin"], cwd=worktrees_repo_dir)
        branch_exists = (
            _run_host_git(
                ["show-ref", "--verify", "--quiet", f"refs/heads/{branch_name}"],
                cwd=worktrees_repo_dir,
                check=False,
            ).returncode
            == 0
        )
        if branch_exists:
            _run_host_git(
                ["worktree", "add", "--quiet", str(wt_dir), branch_name],
                cwd=worktrees_repo_dir,
            )
        else:
            _run_host_git(
                ["worktree", "add", "--quiet", "-b", branch_name, str(wt_dir), "origin/main"],
                cwd=worktrees_repo_dir,
            )
        _run_host_git(["config", f"branch.{branch_name}.remote", "origin"], cwd=wt_dir)
        _run_host_git(["config", f"branch.{branch_name}.merge", "refs/heads/main"], cwd=wt_dir)
        _run_host_git(["config", "pull.rebase", "false"], cwd=wt_dir)
        _run_host_git(["config", "push.default", "upstream"], cwd=wt_dir)

    return bare_repo_dir, worktrees_repo_dir, wt_dir


def _init_pf_single_store(
    pf_state_dir: Path,
    effective_policy_path: Path,
    *,
    spec: HarborTaskSpec,
    seed_dir: Path,
    host_task_policy_path: Path | None,
    session_id: str = SINGLE_AGENT_WORKER_ID,
    worker_id: str = SINGLE_AGENT_WORKER_ID,
) -> tuple[Path, Path | None]:
    """Idempotently initialize or reattach `pf-state/store.sqlite3` and frozen policy.

    Fresh run: initializes `publication #1` from `seed_dir` (preserving Seed Tier 3
    reflink and `effective_policy.toml`) and dispatches `session_id`.
    Resume: reuses `pf-state/` in place without clobbering prior edits or history.
    """
    pf_state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(pf_state_dir, 0o700)
    store_db_path = pf_state_dir / STORE_DB_FILENAME

    if not store_db_path.is_file():
        active_policy_path: Path | None = write_effective_policy(
            effective_policy_path,
            spec=spec,
            seed_dir=seed_dir,
            user_policy_path=host_task_policy_path,
        )
        store = Store.initialize(
            store_db_path,
            seed_dir,
            origin=f"tb4:{spec.slug}",
            host_task_policy=active_policy_path,
        )
        try:
            store.dispatch(session_id, worker_id=worker_id)
        finally:
            store.close()
        return store_db_path, active_policy_path

    if effective_policy_path.is_file():
        active_policy_path = effective_policy_path
    elif seed_dir.is_dir():
        active_policy_path = write_effective_policy(
            effective_policy_path,
            spec=spec,
            seed_dir=seed_dir,
            user_policy_path=host_task_policy_path,
        )
    else:
        active_policy_path = host_task_policy_path

    with Store(store_db_path, host_task_policy=active_policy_path) as store:
        exists = store.db.execute("SELECT 1 FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if exists is None:
            store.dispatch(session_id, worker_id=worker_id)
    return store_db_path, active_policy_path


def _read_saved_session_checkpoint_meta(session_db: Path) -> dict[str, Any]:
    """Read-only lookup of `task_id`, `phase`, `pause`, `turns`, `total_tokens` from `session.sqlite3`."""
    if not session_db.is_file() or session_db.stat().st_size == 0:
        return {}
    try:
        conn = sqlite3.connect(f"file:{session_db.resolve()}?mode=ro", uri=True, timeout=2.0)
    except sqlite3.Error:
        return {}
    try:
        row = conn.execute("SELECT state FROM checkpoint WHERE id = 1").fetchone()
        if not row or not row[0]:
            return {}
        st = json.loads(str(row[0]))
        if not isinstance(st, dict):
            return {}
        return {
            "task_id": st.get("task_id") if isinstance(st.get("task_id"), str) else None,
            "phase": st.get("phase") if isinstance(st.get("phase"), str) else None,
            "pause": st.get("pause") if isinstance(st.get("pause"), str) else None,
            "turns": int(st.get("turns") or 0),
            "total_tokens": int(st.get("total_tokens") or 0),
        }
    except (sqlite3.Error, ValueError, TypeError):
        return {}
    finally:
        conn.close()


def _has_saved_session_checkpoint(session_db: Path) -> bool:
    if not session_db.is_file() or session_db.stat().st_size == 0:
        return False
    try:
        conn = sqlite3.connect(f"file:{session_db.resolve()}?mode=ro", uri=True, timeout=2.0)
    except sqlite3.Error:
        return False
    try:
        row = conn.execute("SELECT 1 FROM checkpoint WHERE id = 1").fetchone()
        return row is not None
    except sqlite3.Error:
        return False
    finally:
        conn.close()


def _read_saved_session_counters(session_db: Path) -> tuple[int, int]:
    if not session_db.is_file() or session_db.stat().st_size == 0:
        return 0, 0
    try:
        conn = sqlite3.connect(f"file:{session_db.resolve()}?mode=ro", uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
    except sqlite3.Error:
        return 0, 0
    try:
        usage = summarize_session_usage(conn)
        turns = 0
        row = conn.execute("SELECT state FROM checkpoint WHERE id = 1").fetchone()
        if row and row[0]:
            st = json.loads(str(row[0]))
            if isinstance(st, dict):
                turns = int(st.get("turns") or 0)
        return turns, int(usage.total_tokens)
    except (sqlite3.Error, ValueError, TypeError):
        return 0, 0
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Public configuration and result dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SingleAgentConfig:
    """Configuration for a symmetric single-agent (`--mode single`) run."""

    task_dir: Path
    arm: Arm
    run_dir: Path
    run_id: str
    provider: Provider
    wall_timeout_sec: float = float(DEFAULT_WALL_TIMEOUT_SEC)
    max_total_tokens: int = DEFAULT_MAX_TOTAL_TOKENS
    network_policy: str = DEFAULT_RUNNER_NETWORK_POLICY
    allow_internet: bool | None = None
    verifier_allow_internet: bool | None = None
    host_user_fallback: bool | None = None
    host_task_policy_path: Path | None = None
    compact_threshold_tokens: int | None = None
    compact_tail_tokens: int = DEFAULT_COMPACT_TAIL_TOKENS
    native_bin_dir: Path = DEFAULT_HOST_NATIVE_BIN_DIR
    bash_timeout_sec: float = DEFAULT_BASH_TIMEOUT_SEC
    fsop_timeout_sec: float = DEFAULT_FSOP_TIMEOUT_SEC
    skip_verifier: bool = False
    resume: bool = False
    acknowledge_uncertain: bool = False
    repo_root: str | None = None
    git_commit_short: str | None = None
    git_dirty: bool | None = None
    comparison_unit_id: str | None = None
    model_batch_id: str | None = None
    order_seed: str | None = None
    order_slot: int | None = None
    run_kind: str = "primary"
    repeat_idx: int = 1
    parent_unit_id: str | None = None
    step_index: int | None = None
    step_name: str | None = None
    max_steps: int | None = None
    pass_threshold: float = 1.0
    use_local_workspace: bool = False
    seed_dir_override: Path | None = None
    transport: Callable[..., dict[str, Any]] = send
    wait: Callable[[float], None] = time.sleep
    verifier_fn: Callable[..., VerificationResult | float | None] | None = None
    on_workspace_ready: Callable[[Any], None] | None = None
    clock: Callable[[], float] = time.monotonic
    utc_now_fn: Callable[[], str] = utc_now_iso

    def __post_init__(self) -> None:
        if self.wall_timeout_sec <= 0:
            raise ValueError(f"wall_timeout_sec must be > 0: {self.wall_timeout_sec}")
        if self.max_total_tokens < 0:
            raise ValueError(f"max_total_tokens must be >= 0: {self.max_total_tokens}")
        if self.max_steps is not None and (isinstance(self.max_steps, bool) or int(self.max_steps) < 1):
            raise ValueError(f"max_steps must be >= 1: {self.max_steps}")


@dataclass(frozen=True, slots=True)
class SingleAgentResult:
    """Terminal or paused outcome of a single-agent run."""

    run_id: str
    task_slug: str
    arm: Arm
    run_dir: Path
    run_state: RunState
    summary: SummaryMetrics
    summary_path: Path
    final_workspace_dir: Path | None
    verification: VerificationResult | None
    warnings: tuple[IntegrityWarning, ...]
    turns: int
    total_tokens: int
    wall_clock_ms: int
    step_results: tuple[dict[str, Any], ...] = ()
    multi_step_summary: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Internal runner implementation
# ---------------------------------------------------------------------------


class _SingleAgentRunner:
    """Stateful executor implementing symmetric Git vs PF single-agent runs."""

    def __init__(
        self,
        config: SingleAgentConfig,
        *,
        adapter: HarborAdapter | None = None,
        spec: HarborTaskSpec | None = None,
        workspace_override: Any = None,
    ) -> None:
        self.config = config
        self.run_dir = Path(config.run_dir).expanduser().resolve()
        self.adapter = adapter or HarborAdapter()
        self.spec = spec if spec is not None else self.adapter.load_task(config.task_dir)
        self._network: ResolvedNetworkConfig = resolve_runner_network(
            self.spec,
            network_policy=config.network_policy,
            allow_internet=config.allow_internet,
            verifier_allow_internet=config.verifier_allow_internet,
            include_verifier=True,
        )
        self._workspace_override = workspace_override

        repo_meta = collect_repo_metadata()
        self.repo_root = (
            str(Path(config.repo_root).expanduser().resolve())
            if config.repo_root is not None
            else repo_meta.repo_root
        )
        self.git_commit_short = (
            config.git_commit_short if config.git_commit_short is not None else repo_meta.git_commit_short
        )
        self.git_dirty = bool(config.git_dirty) if config.git_dirty is not None else repo_meta.git_dirty

        allow_other_avail = is_user_allow_other_enabled()
        self.host_user_fallback = (
            (not allow_other_avail)
            if config.host_user_fallback is None
            else bool(config.host_user_fallback)
        )
        self.effective_allow_other = allow_other_avail and (not self.host_user_fallback)

        self.worker_id = SINGLE_AGENT_WORKER_ID
        self.session_id = SINGLE_AGENT_WORKER_ID
        self.session_dir = self.run_dir / WORKERS_DIRNAME / self.worker_id
        self.session_db = self.session_dir / SESSION_DB_FILENAME

        self._lock = threading.RLock()
        self._warnings: list[IntegrityWarning] = []
        self._clock: Callable[[], float] = config.clock
        self._utc_now_fn: Callable[[], str] = config.utc_now_fn
        self._started_at: str = self._utc_now_fn()
        self._segment_start_mono: float = float(self._clock())
        self._wall_clock_paused: bool = False
        self._accumulated_wall_ms: int = 0
        self._active_budget: StepBudgetTracker | None = None
        self._active_arbiter: StepClosureArbiter | None = None
        self._original_wall_timeout_sec: int | None = None
        self._last_resume_wall_timeout_sec: int | None = None
        self._segment_commits: list[str] = [self.git_commit_short] if self.git_commit_short else []
        self._resume_count: int = 0
        self._hold_count: int = 0
        self._version_drift: bool = bool(self.git_dirty)
        self._host_load_start: dict[str, Any] | None = None
        self._host_load_end: dict[str, Any] | None = None
        self._container_cpu_ms_by_worker: dict[str, int] = {}
        self._prev_host_runner_cpu_ms: int = 0
        self._segment_host_cpu_baseline_ms: int = host_process_cpu_ms()
        self._resume_segments: list[dict[str, Any]] = []
        self._checkpoint_features = CheckpointFeatures()
        self._hold_counted_this_segment: bool = False
        self._resumed_step_index: int | None = None
        self._resumed_step_name: str | None = None
        self._active_step_index: int | None = None
        self._active_step_name: str | None = None
        self._is_multi_step_chain: bool = False
        self._total_steps: int | None = None
        self._selected_steps_count: int | None = None
        self._completed_steps: int | None = None
        self._chain_progress: dict[str, Any] | None = None
        self._step_phase: str | None = None
        self._step_phase_started_at: str | None = None
        self._chain_state: ChainStateStore | None = None
        self._resumed_multi_step_chain: bool = False
        self._resumed_max_steps: int | None = None
        self._applied_workdir_steps: set[int] = set()

        self._stop_event = threading.Event()
        self._cancel_event = threading.Event()
        self._stop_reason: PauseReason | None = None
        self._signal_stop_requested = False
        self._cli_recorder: CliExecRecorderHub | None = None

        self._worker_snapshot = WorkerStateSnapshot(
            worker_id=self.worker_id,
            session_id=self.session_id,
            status=WorkerStatus.WAITING,
        )

    # ------------------------------------------------------------------
    # Warnings & state persistence
    # ------------------------------------------------------------------

    def _merge_warnings(self, items: Sequence[IntegrityWarning | dict[str, Any]]) -> None:
        with self._lock:
            seen = {(w.code, w.message, w.expected, w.actual) for w in self._warnings}
            for item in items:
                w = item if isinstance(item, IntegrityWarning) else IntegrityWarning.from_dict(item)
                key = (w.code, w.message, w.expected, w.actual)
                if key not in seen:
                    self._warnings.append(w)
                    seen.add(key)

    def _current_wall_ms(self) -> int:
        if self._wall_clock_paused:
            return self._accumulated_wall_ms
        return self._accumulated_wall_ms + max(
            0, round((float(self._clock()) - self._segment_start_mono) * 1000.0)
        )

    def _persisted_wall_timeout_sec(self) -> int:
        if self.config.resume and self._original_wall_timeout_sec is not None:
            return self._original_wall_timeout_sec
        return max(1, int(math.ceil(float(self.config.wall_timeout_sec))))

    def _resolve_active_step_index(self) -> int | None:
        if self._active_step_index is not None:
            return int(self._active_step_index)
        if self.config.step_index is not None:
            return int(self.config.step_index)
        return self._resumed_step_index

    def _resolve_active_step_name(self) -> str | None:
        if self._active_step_name is not None:
            return self._active_step_name
        direct = _normalize_step_name(self.config.step_name)
        if direct is not None:
            return direct
        if self._resumed_step_name is not None:
            return self._resumed_step_name
        return _resolve_step_name_from_spec(self.spec, self._resolve_active_step_index())

    def _resolve_multi_step_plan(self) -> tuple[tuple[MultiStepSpec, ...], tuple[MultiStepSpec, ...], str]:
        """Resolve `(all_steps, selected_steps, reward_strategy)` and multi-step activation."""
        multi_step = getattr(self.spec, "multi_step", None)
        all_steps: tuple[MultiStepSpec, ...] = tuple(getattr(multi_step, "steps", ()) or ())
        reward_strategy = str(getattr(multi_step, "reward_strategy", "mean") or "mean")

        explicit_pin = (
            self.config.step_index is not None
            or _normalize_step_name(self.config.step_name) is not None
        )
        resumed_pin = (
            self.config.resume
            and (not self._resumed_multi_step_chain)
            and (self._resumed_step_index is not None or self._resumed_step_name is not None)
        )

        if not all_steps or explicit_pin or resumed_pin:
            self._is_multi_step_chain = False
            self._total_steps = None
            self._completed_steps = None
            return all_steps, (), reward_strategy

        self._is_multi_step_chain = True
        self._total_steps = len(all_steps)
        effective_max = self.config.max_steps
        if effective_max is None and self.config.resume:
            effective_max = self._resumed_max_steps
        selected = all_steps[: int(effective_max)] if effective_max is not None else all_steps
        self._completed_steps = 0
        return all_steps, selected, reward_strategy

    def _update_worker_snapshot(
        self,
        *,
        status: WorkerStatus | None = None,
        container_name: str | None = None,
        pause_reason: PauseReason | None = None,
        clear_pause: bool = False,
        turns: int | None = None,
        total_tokens: int | None = None,
    ) -> WorkerStateSnapshot:
        with self._lock:
            cur = self._worker_snapshot
            new_pause = None if clear_pause else (pause_reason if pause_reason is not None else cur.pause_reason)
            updated = replace(
                cur,
                status=status if status is not None else cur.status,
                container_name=container_name if container_name is not None else cur.container_name,
                pause_reason=new_pause,
                turns=int(turns) if turns is not None else cur.turns,
                total_tokens=int(total_tokens) if total_tokens is not None else cur.total_tokens,
                updated_at=utc_now_iso(),
            )
            self._worker_snapshot = updated
            return updated

    def _snapshot_run_state(
        self,
        *,
        status: RunStatus,
        pause_reason: PauseReason | None = None,
        ended_at: str | None = None,
    ) -> RunState:
        cli_archive_integrity = (
            self._cli_recorder.integrity_summary() if self._cli_recorder is not None else None
        )
        if self._cli_recorder is not None:
            rec_warns = self._cli_recorder.integrity_warnings()
            if rec_warns:
                self._merge_warnings(rec_warns)
        with self._lock:
            worker_snap = self._worker_snapshot
            warnings = tuple(self._warnings)
        return RunState(
            run_id=self.config.run_id,
            task_slug=self.spec.slug,
            arm=self.config.arm,
            mode=RunMode.SINGLE,
            status=status,
            workers_count=1,
            model=self.config.provider.model,
            provider=self.config.provider.provider,
            git_commit_short=self.git_commit_short,
            wall_timeout_sec=self._persisted_wall_timeout_sec(),
            max_total_tokens=int(self.config.max_total_tokens),
            pause_reason=pause_reason,
            started_at=self._started_at,
            updated_at=utc_now_iso(),
            ended_at=ended_at,
            workers=(worker_snap,),
            warnings=warnings,
            step_index=self._resolve_active_step_index(),
            step_name=self._resolve_active_step_name(),
            total_steps=self._total_steps,
            selected_steps=self._selected_steps_count if self._is_multi_step_chain else None,
            completed_steps=self._completed_steps,
            chain_progress=self._chain_progress,
            step_phase=self._step_phase if self._is_multi_step_chain else None,
            step_phase_started_at=self._step_phase_started_at if self._is_multi_step_chain else None,
            comparison_unit_id=self.config.comparison_unit_id,
            model_batch_id=self.config.model_batch_id,
            order_seed=self.config.order_seed,
            order_slot=self.config.order_slot,
            run_kind=normalize_run_kind(self.config.run_kind),
            repeat_idx=self.config.repeat_idx,
            parent_unit_id=self.config.parent_unit_id,
            git_dirty=self.git_dirty,
            segment_commits=tuple(self._segment_commits),
            version_drift=self._version_drift,
            resumed=self._resume_count > 0,
            resume_count=self._resume_count,
            hold_count=self._hold_count,
            cli_archive_integrity=cli_archive_integrity,
        )

    def _current_host_runner_cpu_ms(self) -> int:
        return self._prev_host_runner_cpu_ms + max(0, host_process_cpu_ms() - self._segment_host_cpu_baseline_ms)

    def _persist_run_config(
        self,
        *,
        state_checksum: str | None = None,
        accumulated_wall_ms: int | None = None,
    ) -> None:
        if state_checksum is None:
            state_path = self.run_dir / RUN_STATE_FILENAME
            if state_path.is_file():
                state_checksum = _sha256_bytes(state_path.read_bytes())
        persisted_wall_timeout = self._persisted_wall_timeout_sec()
        eff_wall_ms = accumulated_wall_ms if accumulated_wall_ms is not None else self._current_wall_ms()
        cfg_payload: dict[str, Any] = {
            "schema_version": RUN_CONFIG_SCHEMA_VERSION,
            "mode": RunMode.SINGLE.value,
            "run_id": self.config.run_id,
            "task_slug": self.spec.slug,
            "task_dir": str(self.config.task_dir.resolve()),
            "arm": str(self.config.arm),
            "workers_count": 1,
            "comparison_unit_id": self.config.comparison_unit_id,
            "model_batch_id": self.config.model_batch_id,
            "order_seed": self.config.order_seed,
            "order_slot": self.config.order_slot,
            "run_kind": normalize_run_kind(self.config.run_kind),
            "repeat_idx": self.config.repeat_idx,
            "parent_unit_id": self.config.parent_unit_id,
            "step_index": self._resolve_active_step_index(),
            "step_name": self._resolve_active_step_name(),
            **(
                {
                    "multi_step_chain": True,
                    "max_steps": self.config.max_steps
                    if self.config.max_steps is not None
                    else self._resumed_max_steps,
                    "total_steps": self._total_steps,
                    "selected_steps": self._selected_steps_count,
                    "completed_steps": self._completed_steps,
                    **(
                        {
                            "step_phase": self._step_phase,
                            "step_phase_started_at": self._step_phase_started_at,
                        }
                        if self._step_phase is not None
                        else {}
                    ),
                    "applied_workdir_steps": sorted(self._applied_workdir_steps),
                }
                if self._is_multi_step_chain
                else (
                    {"max_steps": self.config.max_steps}
                    if self.config.max_steps is not None
                    else {}
                )
            ),
            "model": self.config.provider.model,
            "provider": self.config.provider.provider,
            "endpoint": self.config.provider.endpoint,
            "protocol": self.config.provider.protocol,
            "reasoning_effort": self.config.provider.reasoning_effort,
            "reasoning_summary": self.config.provider.reasoning_summary,
            "api_key_env": self.config.provider.api_key_env,
            "max_request_seconds": self.config.provider.max_request_seconds,
            "compact_threshold_tokens": self.config.compact_threshold_tokens,
            "compact_tail_tokens": self.config.compact_tail_tokens,
            "wall_timeout_sec": persisted_wall_timeout,
            "max_total_tokens": int(self.config.max_total_tokens),
            **self._network.to_run_config_fields(),
            "host_user_fallback": self.config.host_user_fallback,
            "policy_path": str(self.config.host_task_policy_path.resolve())
            if self.config.host_task_policy_path
            else None,
            "checkpoint_dir": None,
            "fork_at_turns": None,
            "fork_at_tokens": None,
            "repo_root": self.repo_root,
            "git_commit_short": self.git_commit_short,
            "git_dirty": self.git_dirty,
            "segment_commits": list(self._segment_commits),
            "version_drift": self._version_drift,
            "resumed": self._resume_count > 0,
            "resume_count": self._resume_count,
            "hold_count": self._hold_count,
            "resume_segments": list(self._resume_segments),
            "host_load_start": self._host_load_start,
            "host_load_end": self._host_load_end,
            "container_cpu_ms_by_worker": dict(self._container_cpu_ms_by_worker),
            "container_cpu_ms_total": (
                sum(self._container_cpu_ms_by_worker.values()) if self._container_cpu_ms_by_worker else None
            ),
            "host_runner_cpu_ms": self._current_host_runner_cpu_ms(),
            "accumulated_wall_ms": eff_wall_ms,
            "state_checksum": state_checksum,
            "updated_at": utc_now_iso(),
        }
        if self.config.resume:
            cfg_payload["last_resume_wall_timeout_sec"] = (
                self._last_resume_wall_timeout_sec
                if self._last_resume_wall_timeout_sec is not None
                else max(1, int(math.ceil(float(self.config.wall_timeout_sec))))
            )
        if self._cli_recorder is not None:
            cfg_payload["cli_measurement_source"] = CLI_MEASUREMENT_SOURCE_HOST_RPC
            cfg_payload["cli_measurement_version"] = CLI_MEASUREMENT_SCHEMA_VERSION
            cfg_payload["cli_exec_coverage"] = self._cli_recorder.coverage_snapshot()
        if self.config.arm == Arm.PF:
            cfg_payload["workspace_checkpoints"] = asdict(self._checkpoint_features)
        write_run_config(self.run_dir, cfg_payload)

    def _persist_run_state_snapshot(
        self,
        state: RunState,
        *,
        accumulated_wall_ms: int | None = None,
    ) -> RunState:
        raw_state = state.to_json()
        _atomic_write_text(self.run_dir / RUN_STATE_FILENAME, raw_state)
        self._persist_run_config(
            state_checksum=_sha256_bytes(raw_state.encode("utf-8")),
            accumulated_wall_ms=accumulated_wall_ms,
        )
        return state

    def _persist_state(
        self,
        *,
        status: RunStatus,
        pause_reason: PauseReason | None = None,
        ended_at: str | None = None,
    ) -> RunState:
        state = self._snapshot_run_state(
            status=status,
            pause_reason=pause_reason,
            ended_at=ended_at,
        )
        return self._persist_run_state_snapshot(state)

    # ------------------------------------------------------------------
    # Warn-only Operator Sovereignty audit (NEVER hard-blocks!)
    # ------------------------------------------------------------------

    def _audit_launch_and_resume(self) -> None:
        warnings: list[IntegrityWarning] = []
        if not is_standard_run_id(self.config.run_id):
            warnings.append(
                IntegrityWarning(
                    code="non_standard_run_id",
                    message=(
                        f"run_id {self.config.run_id!r} does not match TB4 standard naming; "
                        "continuing under operator sovereignty."
                    ),
                    expected="TB4-R<N>-<card>-[<task>-]{Git|PF|Prefix}-<NNN>",
                    actual=self.config.run_id,
                )
            )
        if self.git_dirty:
            warnings.append(
                IntegrityWarning(
                    code="git_dirty",
                    message=(
                        f"Repository at {self.repo_root} has uncommitted changes; "
                        "continuing under operator sovereignty."
                    ),
                    expected="clean",
                    actual="dirty",
                )
            )

        saved_state: RunState | None = None
        saved_cfg: dict[str, Any] | None = None
        if self.config.resume:
            state_path = self.run_dir / RUN_STATE_FILENAME
            cfg_path = self.run_dir / RUN_CONFIG_FILENAME
            saved_state_raw: bytes | None = None

            if not state_path.is_file():
                warnings.append(
                    IntegrityWarning(
                        code="run_state_missing",
                        message=(
                            f"{RUN_STATE_FILENAME} missing during --resume; "
                            "continuing under operator sovereignty."
                        ),
                        expected=str(state_path),
                        actual="missing",
                    )
                )
            else:
                try:
                    saved_state_raw = state_path.read_bytes()
                    saved_state = RunState.from_json(saved_state_raw.decode("utf-8"))
                except Exception as exc:
                    warnings.append(
                        IntegrityWarning(
                            code="run_state_corrupted",
                            message=(
                                f"Saved {RUN_STATE_FILENAME} could not be parsed ({exc}); "
                                "continuing under operator sovereignty."
                            ),
                            expected="valid_run_state_json",
                            actual=str(exc),
                        )
                    )

            if cfg_path.is_file():
                parsed_cfg = load_run_config(self.run_dir)
                if parsed_cfg is None:
                    warnings.append(
                        IntegrityWarning(
                            code="run_config_corrupted",
                            message=(
                                f"Saved {RUN_CONFIG_FILENAME} could not be parsed; "
                                "continuing under operator sovereignty."
                            ),
                            expected="valid_run_config_json",
                            actual="unreadable",
                        )
                    )
                else:
                    saved_cfg = parsed_cfg

            self._last_resume_wall_timeout_sec = max(1, int(math.ceil(float(self.config.wall_timeout_sec))))
            if saved_cfg is not None:
                raw_orig_wall = saved_cfg.get("wall_timeout_sec")
                if isinstance(raw_orig_wall, int) and not isinstance(raw_orig_wall, bool) and raw_orig_wall > 0:
                    self._original_wall_timeout_sec = raw_orig_wall
                raw_saved_step_name = _normalize_step_name(saved_cfg.get("step_name"))
                if raw_saved_step_name is not None:
                    self._resumed_step_name = raw_saved_step_name
                raw_saved_step_index = saved_cfg.get("step_index")
                if (
                    isinstance(raw_saved_step_index, int)
                    and not isinstance(raw_saved_step_index, bool)
                    and raw_saved_step_index > 0
                ):
                    self._resumed_step_index = raw_saved_step_index
                if saved_cfg.get("multi_step_chain") is True:
                    self._resumed_multi_step_chain = True
                raw_saved_total_steps = saved_cfg.get("total_steps")
                if (
                    isinstance(raw_saved_total_steps, int)
                    and not isinstance(raw_saved_total_steps, bool)
                    and raw_saved_total_steps > 0
                ):
                    self._resumed_multi_step_chain = True
                raw_saved_max_steps = saved_cfg.get("max_steps")
                if (
                    isinstance(raw_saved_max_steps, int)
                    and not isinstance(raw_saved_max_steps, bool)
                    and raw_saved_max_steps > 0
                ):
                    self._resumed_max_steps = raw_saved_max_steps
                raw_applied_steps = saved_cfg.get("applied_workdir_steps")
                if isinstance(raw_applied_steps, list):
                    for item in raw_applied_steps:
                        if isinstance(item, int) and not isinstance(item, bool) and item > 0:
                            self._applied_workdir_steps.add(int(item))
                if isinstance(saved_cfg.get("accumulated_wall_ms"), (int, float)):
                    self._accumulated_wall_ms = max(0, int(saved_cfg["accumulated_wall_ms"]))
                saved_repo_root = saved_cfg.get("repo_root")
                if isinstance(saved_repo_root, str) and saved_repo_root and saved_repo_root != self.repo_root:
                    warnings.append(
                        IntegrityWarning(
                            code="repo_root_drift",
                            message=(
                                "Repository root changed since saved run_config.json; "
                                "allowing --resume under operator sovereignty."
                            ),
                            expected=saved_repo_root,
                            actual=self.repo_root,
                        )
                    )
                warnings.extend(check_network_resume_drift(saved_cfg, self._network))
                saved_mode = saved_cfg.get("mode")
                if isinstance(saved_mode, str) and saved_mode and saved_mode != RunMode.SINGLE.value:
                    warnings.append(
                        IntegrityWarning(
                            code="mode_drift",
                            message=(
                                "Execution mode differs from saved run_config.json; "
                                "allowing --resume under operator sovereignty."
                            ),
                            expected=saved_mode,
                            actual=RunMode.SINGLE.value,
                        )
                    )
                if saved_state is None:
                    saved_cfg_commit = saved_cfg.get("git_commit_short")
                    if (
                        isinstance(saved_cfg_commit, str)
                        and saved_cfg_commit
                        and saved_cfg_commit != self.git_commit_short
                    ):
                        warnings.append(
                            IntegrityWarning(
                                code="git_commit_drift",
                                message=(
                                    "Repository git commit changed since saved run_config.json; "
                                    "allowing --resume under operator sovereignty."
                                ),
                                expected=saved_cfg_commit,
                                actual=self.git_commit_short,
                            )
                        )
                    saved_cfg_model = saved_cfg.get("model")
                    if (
                        isinstance(saved_cfg_model, str)
                        and saved_cfg_model
                        and saved_cfg_model != self.config.provider.model
                    ):
                        warnings.append(
                            IntegrityWarning(
                                code="model_config_drift",
                                message=(
                                    "Model differs from saved run_config.json; "
                                    "allowing --resume under operator sovereignty."
                                ),
                                expected=saved_cfg_model,
                                actual=self.config.provider.model,
                            )
                        )
                    saved_cfg_arm = saved_cfg.get("arm")
                    if isinstance(saved_cfg_arm, str) and saved_cfg_arm and saved_cfg_arm != str(self.config.arm):
                        warnings.append(
                            IntegrityWarning(
                                code="arm_drift",
                                message=(
                                    "Arm differs from saved run_config.json; "
                                    "allowing --resume under operator sovereignty."
                                ),
                                expected=saved_cfg_arm,
                                actual=str(self.config.arm),
                            )
                        )

            if saved_cfg is not None and saved_state_raw is not None:
                expected_cs = saved_cfg.get("state_checksum")
                actual_cs = _sha256_bytes(saved_state_raw)
                if isinstance(expected_cs, str) and expected_cs and expected_cs != actual_cs:
                    warnings.append(
                        IntegrityWarning(
                            code="checkpoint_checksum_drift",
                            message=(
                                "run_state.json checksum differs from recorded run_config.json; "
                                "allowing --resume under operator sovereignty."
                            ),
                            expected=expected_cs[:12],
                            actual=actual_cs[:12],
                        )
                    )

            if saved_state is not None:
                self._started_at = saved_state.started_at
                if self._original_wall_timeout_sec is None and saved_state.wall_timeout_sec > 0:
                    self._original_wall_timeout_sec = int(saved_state.wall_timeout_sec)
                if self._resumed_step_name is None:
                    self._resumed_step_name = _normalize_step_name(saved_state.step_name)
                if (
                    self._resumed_step_index is None
                    and saved_state.step_index is not None
                    and int(saved_state.step_index) > 0
                ):
                    self._resumed_step_index = int(saved_state.step_index)
                if saved_state.total_steps is not None and int(saved_state.total_steps) > 0:
                    self._resumed_multi_step_chain = True
                self._merge_warnings(saved_state.warnings)
                if saved_state.git_commit_short and saved_state.git_commit_short != self.git_commit_short:
                    warnings.append(
                        IntegrityWarning(
                            code="git_commit_drift",
                            message=(
                                "Repository git commit changed since saved run_state.json; "
                                "allowing --resume under operator sovereignty."
                            ),
                            expected=saved_state.git_commit_short,
                            actual=self.git_commit_short,
                        )
                    )
                if saved_state.model != self.config.provider.model:
                    warnings.append(
                        IntegrityWarning(
                            code="model_config_drift",
                            message=(
                                "Model differs from saved run_state.json; "
                                "allowing --resume under operator sovereignty."
                            ),
                            expected=saved_state.model,
                            actual=self.config.provider.model,
                        )
                    )
                if saved_state.provider != self.config.provider.provider:
                    warnings.append(
                        IntegrityWarning(
                            code="provider_config_drift",
                            message=(
                                "Provider differs from saved run_state.json; "
                                "allowing --resume under operator sovereignty."
                            ),
                            expected=saved_state.provider,
                            actual=self.config.provider.provider,
                        )
                    )
                if saved_state.workers_count != 1:
                    warnings.append(
                        IntegrityWarning(
                            code="workers_count_drift",
                            message=(
                                "Worker count differs from saved run_state.json; "
                                "allowing --resume under operator sovereignty."
                            ),
                            expected=str(saved_state.workers_count),
                            actual="1",
                        )
                    )
                if saved_state.arm != self.config.arm:
                    warnings.append(
                        IntegrityWarning(
                            code="arm_drift",
                            message=(
                                "Arm differs from saved run_state.json; "
                                "allowing --resume under operator sovereignty."
                            ),
                            expected=str(saved_state.arm),
                            actual=str(self.config.arm),
                        )
                    )
                if saved_state.mode != RunMode.SINGLE:
                    warnings.append(
                        IntegrityWarning(
                            code="mode_drift",
                            message=(
                                "Execution mode differs from saved run_state.json; "
                                "allowing --resume under operator sovereignty."
                            ),
                            expected=str(saved_state.mode),
                            actual=str(RunMode.SINGLE),
                        )
                    )

            # Audit SQLite schemas (warn-only; zero board.sqlite3 in single-agent mode!).
            if self.config.arm == Arm.PF:
                warnings.extend(
                    _check_sqlite_required_tables(
                        self.run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME,
                        STORE_REQUIRED_TABLES,
                        label="store.sqlite3",
                    )
                )
            warnings.extend(
                _check_sqlite_required_tables(
                    self.session_db,
                    RUNNER_REQUIRED_TABLES["session"],
                    label=f"workers/{self.worker_id}/session.sqlite3",
                )
            )

        if self.config.arm == Arm.PF:
            self._checkpoint_features = resolve_checkpoint_features(
                (saved_cfg or {}) if self.config.resume else None, warnings
            )

        seg_info = init_segment_tracking(
            resume=self.config.resume,
            saved_cfg=saved_cfg,
            saved_state=saved_state,
            git_commit_short=self.git_commit_short,
            git_dirty=self.git_dirty,
        )
        self._segment_commits = list(seg_info["segment_commits"])
        self._resume_count = int(seg_info["resume_count"])
        self._hold_count = int(seg_info["hold_count"])
        self._version_drift = bool(seg_info["version_drift"])
        self._host_load_start = seg_info["host_load_start"]
        self._container_cpu_ms_by_worker = dict(seg_info["prev_container_cpu_ms_by_worker"])
        self._prev_host_runner_cpu_ms = int(seg_info["prev_host_runner_cpu_ms"])
        self._segment_host_cpu_baseline_ms = int(seg_info["segment_host_cpu_baseline_ms"])
        self._resume_segments = list(seg_info["resume_segments"])

        if warnings:
            _emit_warnings(warnings)
            self._merge_warnings(warnings)

    # ------------------------------------------------------------------
    # Seed workspace extraction (symmetric across Git and PF)
    # ------------------------------------------------------------------

    def _prepare_seed_workspace(
        self,
        seed_dir: Path,
        *,
        existing_state: bool,
    ) -> tuple[str | None, str, SeedWorkspaceInfo | None]:
        """Prepare seed directory & Harbor image metadata symmetrically for Git and PF."""
        if self.config.use_local_workspace:
            if not existing_state and not seed_dir.exists():
                if self.config.seed_dir_override is not None:
                    _copy_workspace_tree(self.config.seed_dir_override, seed_dir)
                else:
                    seed_dir.mkdir(parents=True, exist_ok=True)
            return None, os.environ.get("PATH", "/usr/bin:/bin"), None

        agent_image = self.adapter.ensure_agent_image(self.spec)
        image_path = inspect_image_default_path(agent_image, docker_bin=self.adapter.docker_bin)

        if (not existing_state) and (not seed_dir.exists()):
            if self.config.seed_dir_override is not None:
                _copy_workspace_tree(self.config.seed_dir_override, seed_dir)
                runtime_info = self.adapter.inspect_agent_runtime(agent_image, workdir=self.spec.workdir)
                ac_mounts = self.adapter.prepare_anti_cheat_mounts(runtime_info)
                seed_info = SeedWorkspaceInfo(
                    dest_dir=seed_dir,
                    image=agent_image,
                    workdir=self.spec.workdir,
                    runtime_info=runtime_info,
                    extracted_entries=0,
                    skipped_protected_relpaths=(),
                    anti_cheat_mounts=ac_mounts,
                )
            else:
                seed_info = self.adapter.extract_seed_workspace(
                    self.spec,
                    seed_dir,
                    image=agent_image,
                )
        else:
            runtime_info = self.adapter.inspect_agent_runtime(agent_image, workdir=self.spec.workdir)
            ac_mounts = self.adapter.prepare_anti_cheat_mounts(runtime_info)
            seed_info = SeedWorkspaceInfo(
                dest_dir=seed_dir,
                image=agent_image,
                workdir=self.spec.workdir,
                runtime_info=runtime_info,
                extracted_entries=0,
                skipped_protected_relpaths=(),
                anti_cheat_mounts=ac_mounts,
            )
        return agent_image, image_path, seed_info

    # ------------------------------------------------------------------
    # Terminal status resolution
    # ------------------------------------------------------------------

    def _resolve_terminal_status(
        self,
        session_state: dict[str, Any],
    ) -> tuple[RunStatus, WorkerStatus, PauseReason | None]:
        phase = str(session_state.get("phase") or "")
        raw_pause = session_state.get("pause")
        pause = str(raw_pause) if raw_pause else None
        tokens = int(session_state.get("total_tokens") or 0)

        with self._lock:
            stop_reason = self._stop_reason

        if pause == str(PauseReason.STEP_TIMEOUT) or stop_reason == PauseReason.STEP_TIMEOUT:
            return RunStatus.CAP_REACHED, WorkerStatus.PAUSED, PauseReason.STEP_TIMEOUT
        if pause == str(PauseReason.WALL_TIMEOUT) or stop_reason == PauseReason.WALL_TIMEOUT:
            return RunStatus.CAP_REACHED, WorkerStatus.PAUSED, PauseReason.WALL_TIMEOUT
        if pause == str(PauseReason.USAGE_LIMIT) or stop_reason == PauseReason.USAGE_LIMIT:
            return RunStatus.HOLD, WorkerStatus.HOLD, PauseReason.USAGE_LIMIT
        if (
            pause in (str(PauseReason.OPERATOR_STOP), "interrupted")
            or stop_reason == PauseReason.OPERATOR_STOP
            or self._signal_stop_requested
        ):
            return RunStatus.PAUSED, WorkerStatus.PAUSED, PauseReason.OPERATOR_STOP
        if pause == str(PauseReason.CONFIGURATION):
            return RunStatus.FAILED, WorkerStatus.FAILED, PauseReason.CONFIGURATION
        if pause == str(PauseReason.WORKSPACE_ERROR):
            return RunStatus.FAILED, WorkerStatus.FAILED, PauseReason.WORKSPACE_ERROR
        if phase == "complete" and pause is None:
            return RunStatus.COMPLETED, WorkerStatus.DONE, None
        max_tokens = int(self.config.max_total_tokens)
        if (
            pause == str(PauseReason.TOKEN_FUSE)
            or stop_reason == PauseReason.TOKEN_FUSE
            or (max_tokens > 0 and tokens >= max_tokens)
        ):
            return RunStatus.PAUSED, WorkerStatus.PAUSED, PauseReason.TOKEN_FUSE
        if pause in (str(PauseReason.TRANSIENT), str(PauseReason.CONTEXT_LENGTH)):
            return RunStatus.PAUSED, WorkerStatus.PAUSED, PauseReason(pause)
        return RunStatus.PAUSED, WorkerStatus.PAUSED, stop_reason

    # ------------------------------------------------------------------
    # Main execution lifecycle
    # ------------------------------------------------------------------

    def _set_step_phase(
        self,
        phase: StepPhase | str,
        *,
        step: MultiStepSpec | None = None,
        persist_run_state: bool = True,
        run_status: RunStatus = RunStatus.RUNNING,
        reset_timestamp: bool = True,
    ) -> None:
        if not self._is_multi_step_chain:
            return
        step_idx = step.index if step is not None else self._active_step_index
        step_nm = step.name if step is not None else self._active_step_name
        if self._chain_state is not None:
            phase_str, phase_ts = self._chain_state.set_phase(
                phase,
                step_index=step_idx,
                step_name=step_nm,
                reset_timestamp=reset_timestamp,
            )
        else:
            phase_str = str(phase)
            phase_ts = utc_now_iso()
        self._step_phase = phase_str
        self._step_phase_started_at = phase_ts
        if persist_run_state:
            self._persist_state(status=run_status)

    def run(self) -> SingleAgentResult:
        run_lock = RunDirLock(
            self.run_dir,
            run_id=self.config.run_id,
            mode=str(RunMode.SINGLE),
            arm=str(self.config.arm),
        )
        lock_warnings = run_lock.acquire()
        if lock_warnings:
            _emit_warnings(lock_warnings)
            self._merge_warnings(lock_warnings)
        try:
            return self._run_unlocked()
        finally:
            run_lock.release()

    def _run_unlocked(self) -> SingleAgentResult:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self._segment_start_mono = time.monotonic()

        # 1. Warn-only launch / resume integrity audit (NEVER hard-blocks).
        self._audit_launch_and_resume()

        all_steps, selected_steps, reward_strategy = self._resolve_multi_step_plan()
        if self._is_multi_step_chain:
            self._selected_steps_count = len(selected_steps)
        step_results: list[dict[str, Any]] = []
        multi_step_summary: dict[str, Any] | None = None
        if self._is_multi_step_chain and self.config.resume:
            step_results = load_saved_chain_step_results(self.run_dir)
            self._completed_steps = sum(bool(r.get("score_eligible")) for r in step_results)

        if self.config.resume and self.session_db.is_file():
            saved_turns, saved_tokens = _read_saved_session_counters(self.session_db)
            self._update_worker_snapshot(turns=saved_turns, total_tokens=saved_tokens)

        self._persist_state(status=RunStatus.INITIALIZING)

        # Install clean SIGINT / SIGTERM handlers when on the main thread.
        in_main = threading.current_thread() is threading.main_thread()
        prev_int = signal.getsignal(signal.SIGINT) if in_main else None
        prev_term = signal.getsignal(signal.SIGTERM) if in_main else None

        def _on_signal(_signum: int, _frame: Any) -> None:
            self._signal_stop_requested = True
            with self._lock:
                if self._stop_reason is None:
                    self._stop_reason = PauseReason.OPERATOR_STOP
            self._stop_event.set()
            self._cancel_event.set()

        if in_main:
            signal.signal(signal.SIGINT, _on_signal)
            signal.signal(signal.SIGTERM, _on_signal)

        # Resources tracked for guaranteed zero-leak teardown.
        delivery: DeliveryCheckpoints | None = None
        pf_rpc_server: PFRpcServer | None = None
        git_rpc_server: GitRpcServer | None = None
        has_host_rpc = self.config.arm == Arm.PF or not self.config.use_local_workspace
        if has_host_rpc:
            init_cli_step = (
                selected_steps[0].index
                if (self._is_multi_step_chain and selected_steps)
                else self._resolve_active_step_index()
            )
            self._cli_recorder = CliExecRecorderHub(
                run_dir=self.run_dir,
                run_id=self.config.run_id,
                worker_ids=(self.worker_id,),
                step_index=init_cli_step,
            )
            self._merge_warnings(self._cli_recorder.resume_warnings())
        else:
            self._cli_recorder = None
        mounted: MountedSession | None = None
        tool_store: Store | None = None
        rpc_store: Store | None = None
        container: AgentContainer | None = None
        container_removed = False
        ctl_sock_tmp_dir: Path | None = None
        rpc_sock_tmp_dir: Path | None = None

        at_base_lock = threading.RLock()
        at_base_containers: set[AgentContainer] = set()
        at_base_container_chown: dict[AgentContainer, tuple[bool, tuple[str, ...]]] = {}

        runs_as_root = False
        container_uid: int | None = None
        reclaim_exclude_paths: tuple[str, ...] = ()
        passthrough_targets: tuple[str, ...] = ()

        active_export_root: Path | None = None
        final_ws_dir = self.run_dir / FINAL_WORKSPACE_DIRNAME
        final_ws_exported = False
        verification: VerificationResult | None = None
        final_state: RunState | None = None
        summary: SummaryMetrics | None = None
        summary_path: Path | None = None
        fatal_error = False

        pf_trunk_frozen = threading.Event()
        pf_freeze_reason = ""

        def _record_container_cpu(ctr: AgentContainer) -> None:
            with at_base_lock:
                if getattr(ctr, "_cpu_collected", False):
                    return
                ctr._cpu_collected = True  # type: ignore[attr-defined]
            ctr_cpu_ms = collect_container_cpu_ms(
                getattr(ctr, "container_id", None) or getattr(ctr, "name", None),
                docker_bin=getattr(getattr(self, "adapter", None), "docker_bin", "docker"),
            )
            if ctr_cpu_ms is not None:
                with at_base_lock:
                    self._container_cpu_ms_by_worker[self.worker_id] = (
                        self._container_cpu_ms_by_worker.get(self.worker_id, 0) + ctr_cpu_ms
                    )

        def _cleanup_at_base_containers() -> None:
            with at_base_lock:
                ctrs = list(at_base_containers)
                at_base_containers.clear()
                chown_info = {c: at_base_container_chown.pop(c, (False, ())) for c in ctrs}
            for ab_ctr in ctrs:
                ab_root, ab_targets = chown_info.get(ab_ctr, (False, ()))
                if ab_targets:
                    _chown_root_owned_best_effort(
                        ab_ctr,
                        ab_targets,
                        runs_as_root=ab_root,
                        timeout_sec=3.0,
                    )
                _record_container_cpu(ab_ctr)
                with contextlib.suppress(Exception):
                    ab_ctr.remove(force=True)

        def _reclaim_and_remove_agent_container() -> None:
            nonlocal container_removed
            if container is None or container_removed:
                return
            if self.config.arm == Arm.PF:
                if passthrough_targets:
                    _chown_root_owned_best_effort(
                        container,
                        passthrough_targets,
                        runs_as_root=runs_as_root,
                        timeout_sec=5.0,
                    )
            else:
                host_uid = os.getuid()
                host_gid = os.getgid()
                if host_uid != 0:
                    needs_reclaim = runs_as_root or (container_uid is not None and container_uid != host_uid)
                    if needs_reclaim:
                        if reclaim_exclude_paths:
                            _chown_worktree_owner_best_effort(
                                container,
                                self.spec.workdir,
                                host_uid,
                                host_gid,
                                exclude_paths=reclaim_exclude_paths,
                                timeout_sec=3.0,
                            )
                        else:
                            _chown_container_paths_best_effort(
                                container,
                                (self.spec.workdir,),
                                runs_as_root=True,
                                host_uid=host_uid,
                                host_gid=host_gid,
                                timeout_sec=3.0,
                            )
            _record_container_cpu(container)
            with contextlib.suppress(Exception):
                container.remove(force=True)
            container_removed = True

        try:
            runtime_dir = self.run_dir / "runtime"
            bin_dir = runtime_dir / "bin"
            native_bin_dir = Path(self.config.native_bin_dir).expanduser().resolve()

            snapshot_cb: Callable[[], str]
            workspace: Any
            container_name_recorded: str | None = None
            pf_store_db_path: Path | None = None
            pf_active_policy_path: Path | None = None
            pf_mountpoint: Path | None = None
            pf_rpc_lock: Any = None
            pf_reload_policy_cb: Callable[[], None] | None = None
            git_bare_repo_dir: Path | None = None
            git_wt_dir: Path | None = None
            git_reclaim_cb: Callable[[Sequence[str]], bool] | None = None
            git_grant_cb: Callable[[], bool] | None = None

            if self.config.arm == Arm.PF:
                pf_state_dir = self.run_dir / PF_STATE_DIRNAME
                store_db_path = pf_state_dir / STORE_DB_FILENAME
                seed_dir = pf_state_dir / "seed"
                mounts_dir = pf_state_dir / "mounts"
                effective_policy_path = self.run_dir / EFFECTIVE_POLICY_FILENAME

                pf_is_fresh = not store_db_path.is_file()
                agent_image, image_path, seed_info = self._prepare_seed_workspace(
                    seed_dir,
                    existing_state=not pf_is_fresh,
                )
                store_db_path, active_policy_path = _init_pf_single_store(
                    pf_state_dir,
                    effective_policy_path,
                    spec=self.spec,
                    seed_dir=seed_dir,
                    host_task_policy_path=self.config.host_task_policy_path,
                    session_id=self.session_id,
                    worker_id=self.worker_id,
                )
                pf_store_db_path = store_db_path
                delivery = DeliveryCheckpoints(
                    store_db_path, self.config.run_id, self.spec.slug,
                    session=self.session_id, features=self._checkpoint_features,
                )
                pf_active_policy_path = active_policy_path

                _prepare_pf_single_bin_dir(bin_dir, native_bin_dir)

                mounts_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
                os.chmod(mounts_dir, 0o700)
                mountpoint = mounts_dir / self.worker_id
                ensure_private_mount_parent(mountpoint)
                mountpoint.mkdir(mode=0o755, parents=True, exist_ok=True)

                trace_dir = self.session_dir / "pf-trace"
                trace_dir.mkdir(parents=True, exist_ok=True)
                os.chmod(trace_dir, 0o700)

                ctl_sock, ctl_sock_tmp_dir = _short_control_sock_path(
                    pf_state_dir / "sessions" / self.session_id / "mount-ctl.sock"
                )

                if self.config.use_local_workspace:
                    fuse_uid = os.getuid()
                    fuse_gid = os.getgid()
                    effective_user: str | None = None
                    effective_home: str | None = None
                    runs_as_root = False
                    pf_rpc_sock, rpc_sock_tmp_dir = _short_control_sock_path(runtime_dir / "pf-rpc" / "pf.sock")
                    pf_rpc_dir = pf_rpc_sock.parent
                    rpc_sock_env_val = str(pf_rpc_sock)
                    sock_mode = 0o600
                    dir_mode = 0o700
                else:
                    if self.effective_allow_other and seed_info is not None:
                        fuse_uid = seed_info.runtime_info.uid
                        fuse_gid = seed_info.runtime_info.gid
                        effective_user = None
                        effective_home = None
                    else:
                        fuse_uid = os.getuid()
                        fuse_gid = os.getgid()
                        effective_user = f"{fuse_uid}:{fuse_gid}"
                        effective_home = "/tmp"
                    runs_as_root = effective_user is None and fuse_uid == 0
                    pf_rpc_dir = runtime_dir / "pf-rpc"
                    pf_rpc_sock = pf_rpc_dir / "pf.sock"
                    rpc_sock_env_val = PF_RPC_SOCK
                    sock_mode = 0o666 if self.effective_allow_other else 0o600
                    dir_mode = 0o755 if self.effective_allow_other else 0o700

                pf_rpc_server = PFRpcServer(
                    pf_rpc_sock,
                    session_dispatchers={},
                    sock_mode=sock_mode,
                    dir_mode=dir_mode,
                ).start()

                mounted = MountedSession(
                    store_db_path,
                    self.session_id,
                    mountpoint,
                    uid=fuse_uid,
                    gid=fuse_gid,
                    allow_other=(self.effective_allow_other if not self.config.use_local_workspace else False),
                    fallback_to_private=True,
                    host_task_policy_path=active_policy_path,
                    control_sock=ctl_sock,
                    shared_target_prefix=None,
                )

                delivery.mount = mounted

                def _reload_policy_cb() -> None:
                    if mounted is not None and getattr(mounted, "control_sock", None) is not None:
                        with contextlib.suppress(OSError, ValueError, RuntimeError):
                            send_control_request(mounted.control_sock, {"op": "reload_policy"}, timeout=2.0)

                pf_mountpoint = mountpoint
                pf_reload_policy_cb = _reload_policy_cb

                # Open dedicated tool_store first to inspect seed_scratch entries for WP-4 passthrough & skip prefixes.
                tool_store = Store(store_db_path, host_task_policy=active_policy_path)
                seed_scratch_entries = tool_store.seed_scratch_entries()
                workdir_for_trace = str(mountpoint) if self.config.use_local_workspace else self.spec.workdir
                trace_skip_prefixes = build_trace_skip_prefixes(workdir_for_trace, seed_scratch_entries)

                if self.config.use_local_workspace:
                    mounted.start()
                    rpc_store = Store(store_db_path, host_task_policy=active_policy_path)
                    rpc_runner = ValidationRunner(
                        rpc_store,
                        self.session_id,
                        mountpoint,
                        boundary=mounted,
                        trace_bin=str(bin_dir / "pf-trace"),
                        trace_dir=trace_dir,
                        trace_skip_prefixes=trace_skip_prefixes,
                    )
                    tool_runner = ValidationRunner(
                        tool_store,
                        self.session_id,
                        mountpoint,
                        boundary=mounted,
                        trace_bin=str(bin_dir / "pf-trace"),
                        trace_dir=trace_dir,
                        trace_skip_prefixes=trace_skip_prefixes,
                    )
                    pf_cli_local = PFCliDispatcher(
                        rpc_runner,
                        on_policy_published=_reload_policy_cb,
                        checkpoints=delivery.features,
                        checkpoint_context=delivery.context,
                        managed_delivery=True,
                    )
                    dispatcher = _LockedDispatcher(
                        pf_cli_local,
                        frozen_event=pf_trunk_frozen,
                        freeze_reason_fn=lambda: pf_freeze_reason,
                        worker_id=self.worker_id,
                        cli_recorder=self._cli_recorder,
                    )
                    pf_rpc_lock = dispatcher.lock
                    pf_rpc_server.register_session(self.session_id, dispatcher)

                    def _pf_snap_local() -> str:
                        with dispatcher.lock:
                            raw = format_status_text(rpc_runner.status()).strip()
                        bounded, _ = truncate_head_tail(raw, max_chars=_COMPACTION_SNAPSHOT_SECTION_MAX_CHARS)
                        return build_pf_workspace_snapshot(lambda: bounded, board_list_fn=None)

                    snapshot_cb = _pf_snap_local
                    if self._workspace_override is not None:
                        workspace = self._workspace_override
                    else:
                        local_env = {
                            "PATH": f"{bin_dir}:{image_path}",
                            "PF_WORKER_ID": self.worker_id,
                            PF_SESSION_ENV: self.session_id,
                            PF_RPC_SOCK_ENV: rpc_sock_env_val,
                            PF_WORKSPACE_ROOT_ENV: str(mountpoint),
                        }
                        call_ctx_local = threading.local()
                        eff_rec_local: Any = (
                            _CallContextActivityRecorder(
                                tool_runner.recorder,
                                worker_id=self.worker_id,
                                cli_recorder=self._cli_recorder,
                                call_ctx=call_ctx_local,
                            )
                            if self._cli_recorder is not None
                            else tool_runner.recorder
                        )
                        base_ws: Any = LocalToolWorkspace(
                            mountpoint,
                            fsop_bin=bin_dir / "pf-fsop",
                            trace_bin=bin_dir / "pf-trace",
                            trace_enabled=True,
                            trace_dir=trace_dir,
                            trace_skip_prefixes=trace_skip_prefixes,
                            bash_timeout_sec=self.config.bash_timeout_sec,
                            fsop_timeout_sec=self.config.fsop_timeout_sec,
                            activity_recorder=eff_rec_local,
                            boundary=mounted,
                            snapshot_callback=_pf_snap_local,
                            expose_act_id=True,
                            extra_env=local_env,
                        )
                        workspace = PFAnnotatedToolWorkspace(
                            base_ws,
                            tool_store,
                            self.session_id,
                            str(mountpoint),
                            worker_id=self.worker_id,
                            cli_recorder=self._cli_recorder,
                            call_ctx=call_ctx_local,
                            cli_dispatcher=pf_cli_local,
                        )
                else:
                    assert agent_image is not None
                    ac_mounts = seed_info.anti_cheat_mounts if seed_info is not None else ()
                    passthrough_mounts: list[MountSpec] = []
                    passthrough_target_list: list[str] = []
                    if self.effective_allow_other and seed_scratch_entries:
                        scratch_root = tool_store.session_scratch_dir(self.session_id)
                        for rel, host_src in select_passthrough_dep_entries(seed_scratch_entries, scratch_root):
                            target = posixpath.join(self.spec.workdir, rel)
                            passthrough_mounts.append(
                                MountSpec(source=str(host_src), target=target, read_only=False)
                            )
                            passthrough_target_list.append(target)
                    passthrough_targets = tuple(passthrough_target_list)

                    # Strictly NO board RPC mount and NO PF_SHARED_DIR mount in single-agent mode!
                    trace_channel = new_trace_channel(trace_dir)
                    base_extra_mounts = (
                        MountSpec(source=str(bin_dir), target=CONTAINER_BIN_DIR, read_only=True),
                        MountSpec(source=str(pf_rpc_dir), target=PF_RPC_DIR, read_only=False),
                        MountSpec(source=str(trace_channel), target=PF_TRACE_DIR, read_only=True),
                    )
                    all_extra_mounts = base_extra_mounts + tuple(passthrough_mounts)
                    extra_env: dict[str, str] = {
                        "PATH": f"{CONTAINER_BIN_DIR}:{image_path}",
                        "PF_WORKER_ID": self.worker_id,
                        PF_SESSION_ENV: self.session_id,
                        PF_RPC_SOCK_ENV: rpc_sock_env_val,
                        PF_WORKSPACE_ROOT_ENV: self.spec.workdir,
                    }
                    if effective_home is not None:
                        extra_env["HOME"] = effective_home

                    cname = _build_single_container_name(Arm.PF, self.config.run_id, self.worker_id)
                    container_name_recorded = cname

                    if self.effective_allow_other:
                        mounted.start()
                        agent_ctr_kwargs: dict[str, Any] = {
                            "container_name": cname,
                            "allow_internet": self._network.agent_allow_internet,
                            "host_user_fallback": False,
                            "run_id": self.config.run_id,
                            "arm": Arm.PF,
                            "worker_id": self.worker_id,
                            "session_id": self.session_id,
                            "extra_mounts": all_extra_mounts,
                            "extra_env": extra_env,
                            "protect_anti_cheat": bool(ac_mounts),
                            "image": agent_image,
                            "runtime_info": seed_info.runtime_info if seed_info is not None else None,
                            "cap_add": ("SYS_PTRACE",),
                            "security_opt": ("seccomp=unconfined",),
                        }
                        if _callable_accepts_kwarg(self.adapter.start_agent_container, "network_policy"):
                            agent_ctr_kwargs["network_policy"] = self._network.network_policy
                        container = self.adapter.start_agent_container(
                            self.spec,
                            mountpoint,
                            **agent_ctr_kwargs,
                        )
                    else:
                        agent_ctr_kwargs = {
                            "container_name": cname,
                            "allow_internet": self._network.agent_allow_internet,
                            "host_user_fallback": True,
                            "run_id": self.config.run_id,
                            "arm": Arm.PF,
                            "worker_id": self.worker_id,
                            "session_id": self.session_id,
                            "extra_mounts": base_extra_mounts,
                            "extra_env": extra_env,
                            "protect_anti_cheat": bool(ac_mounts),
                            "image": agent_image,
                            "runtime_info": seed_info.runtime_info if seed_info is not None else None,
                            "cap_add": ("SYS_PTRACE",),
                            "security_opt": ("seccomp=unconfined",),
                            "workspace_bind_propagation": "rslave",
                        }
                        if _callable_accepts_kwarg(self.adapter.start_agent_container, "network_policy"):
                            agent_ctr_kwargs["network_policy"] = self._network.network_policy
                        container = self.adapter.start_agent_container(
                            self.spec,
                            mountpoint,
                            **agent_ctr_kwargs,
                        )
                        mounted.start()

                    assert container.container_id is not None
                    rpc_store = Store(store_db_path, host_task_policy=active_policy_path)

                    exec_prefix: list[str] = [self.adapter.docker_bin, "exec", "-i"]
                    if effective_user is not None:
                        exec_prefix.extend(["--user", effective_user])
                    if effective_home is not None:
                        exec_prefix.extend(["-e", f"HOME={effective_home}"])
                    exec_prefix.extend(["-w", self.spec.workdir, container.container_id])

                    def _on_at_base_created(
                        ctr: AgentContainer,
                        ab_runs_as_root: bool,
                        ab_targets: tuple[str, ...],
                    ) -> None:
                        with at_base_lock:
                            at_base_containers.add(ctr)
                            if ab_targets:
                                at_base_container_chown[ctr] = (ab_runs_as_root, ab_targets)

                    def _on_at_base_removed(ctr: AgentContainer) -> None:
                        with at_base_lock:
                            at_base_containers.discard(ctr)
                            at_base_container_chown.pop(ctr, None)

                    at_base_runner = make_container_at_base_runner(
                        adapter=self.adapter,
                        spec=self.spec,
                        agent_image=agent_image,
                        pf_state_dir=pf_state_dir,
                        run_id=self.config.run_id,
                        worker_id=self.worker_id,
                        session_id=self.session_id,
                        fuse_uid=fuse_uid,
                        fuse_gid=fuse_gid,
                        effective_user=effective_user,
                        effective_home=effective_home,
                        effective_allow_other=self.effective_allow_other,
                        allow_internet=self._network.agent_allow_internet,
                        ac_mounts=ac_mounts,
                        on_container_created=_on_at_base_created,
                        on_container_before_remove=_record_container_cpu,
                        on_container_removed=_on_at_base_removed,
                    )

                    rpc_runner = ValidationRunner(
                        rpc_store,
                        self.session_id,
                        self.spec.workdir,
                        boundary=mounted,
                        trace_bin=CONTAINER_TRACE_BIN,
                        trace_dir=trace_dir,
                        container_trace_dir=PF_TRACE_DIR,
                        trace_channel=trace_channel,
                        trace_skip_prefixes=trace_skip_prefixes,
                        exec_prefix=exec_prefix,
                        at_base_runner=at_base_runner,
                        allow_other_snapshots=self.effective_allow_other,
                    )
                    tool_runner = ValidationRunner(
                        tool_store,
                        self.session_id,
                        self.spec.workdir,
                        boundary=mounted,
                        trace_bin=CONTAINER_TRACE_BIN,
                        trace_dir=trace_dir,
                        container_trace_dir=PF_TRACE_DIR,
                        trace_channel=trace_channel,
                        trace_skip_prefixes=trace_skip_prefixes,
                        exec_prefix=exec_prefix,
                        at_base_runner=at_base_runner,
                        allow_other_snapshots=self.effective_allow_other,
                    )

                    pf_cli_docker = PFCliDispatcher(
                        rpc_runner,
                        on_policy_published=_reload_policy_cb,
                        checkpoints=delivery.features,
                        checkpoint_context=delivery.context,
                        managed_delivery=True,
                    )
                    dispatcher = _LockedDispatcher(
                        pf_cli_docker,
                        frozen_event=pf_trunk_frozen,
                        freeze_reason_fn=lambda: pf_freeze_reason,
                        worker_id=self.worker_id,
                        cli_recorder=self._cli_recorder,
                    )
                    pf_rpc_lock = dispatcher.lock
                    pf_rpc_server.register_session(self.session_id, dispatcher)

                    def _pf_snap_docker() -> str:
                        with dispatcher.lock:
                            raw = format_status_text(rpc_runner.status()).strip()
                        bounded, _ = truncate_head_tail(raw, max_chars=_COMPACTION_SNAPSHOT_SECTION_MAX_CHARS)
                        return build_pf_workspace_snapshot(lambda: bounded, board_list_fn=None)

                    snapshot_cb = _pf_snap_docker
                    if self._workspace_override is not None:
                        workspace = self._workspace_override
                    else:
                        call_ctx_docker = threading.local()
                        eff_rec_docker: Any = (
                            _CallContextActivityRecorder(
                                tool_runner.recorder,
                                worker_id=self.worker_id,
                                cli_recorder=self._cli_recorder,
                                call_ctx=call_ctx_docker,
                            )
                            if self._cli_recorder is not None
                            else tool_runner.recorder
                        )
                        base_ws = ContainerToolWorkspace(
                            container.container_id,
                            workdir=self.spec.workdir,
                            user=effective_user,
                            home=effective_home,
                            fsop_bin=CONTAINER_FSOP_BIN,
                            trace_bin=CONTAINER_TRACE_BIN,
                            trace_enabled=True,
                            host_trace_dir=trace_dir,
                            container_trace_dir=PF_TRACE_DIR,
                            trace_channel=trace_channel,
                            trace_skip_prefixes=trace_skip_prefixes,
                            bash_timeout_sec=self.config.bash_timeout_sec,
                            fsop_timeout_sec=self.config.fsop_timeout_sec,
                            activity_recorder=eff_rec_docker,
                            boundary=mounted,
                            snapshot_callback=_pf_snap_docker,
                            expose_act_id=True,
                            allowed_bind_mounts=tuple(m.target for m in ac_mounts),
                        )
                        workspace = PFAnnotatedToolWorkspace(
                            base_ws,
                            tool_store,
                            self.session_id,
                            self.spec.workdir,
                            worker_id=self.worker_id,
                            cli_recorder=self._cli_recorder,
                            call_ctx=call_ctx_docker,
                            cli_dispatcher=pf_cli_docker,
                        )

                active_export_root = mountpoint
            else:
                # Git arm: bare.git (main initial seed) + worktrees/w1 + GitRpcServer + pf-fsop (NO pf/pf-trace/board).
                git_state_dir = self.run_dir / GIT_STATE_DIRNAME
                bare_repo_dir = git_state_dir / "bare.git"
                seed_dir = git_state_dir / "seed"
                events_log_path = git_state_dir / GIT_EVENTS_FILENAME

                git_is_fresh = not bare_repo_dir.exists()
                agent_image, image_path, seed_info = self._prepare_seed_workspace(
                    seed_dir,
                    existing_state=not git_is_fresh,
                )
                bare_repo_dir, worktrees_repo_dir, wt_dir = _init_git_single_workspace(
                    git_state_dir,
                    seed_dir,
                    slug=self.spec.slug,
                    worker_id=self.worker_id,
                )
                git_bare_repo_dir = bare_repo_dir
                git_wt_dir = wt_dir
                _prepare_git_single_bin_dir(
                    bin_dir,
                    native_bin_dir,
                    install_git_shim=not self.config.use_local_workspace,
                )

                def _git_snap() -> str:
                    if not wt_dir.is_dir():
                        return build_git_workspace_snapshot(lambda: "", board_list_fn=None)
                    proc = _run_host_git(["status", "-s"], cwd=wt_dir, timeout_sec=15.0, check=False)
                    raw = (proc.stdout or proc.stderr).strip()
                    bounded, _ = truncate_head_tail(raw, max_chars=_COMPACTION_SNAPSHOT_SECTION_MAX_CHARS)
                    return build_git_workspace_snapshot(lambda: bounded, board_list_fn=None)

                snapshot_cb = _git_snap
                active_export_root = wt_dir

                if self.config.use_local_workspace:
                    if self._workspace_override is not None:
                        workspace = self._workspace_override
                    else:
                        workspace = LocalToolWorkspace(
                            wt_dir,
                            fsop_bin=bin_dir / "pf-fsop",
                            trace_bin=bin_dir / "pf-trace",
                            trace_enabled=False,
                            bash_timeout_sec=self.config.bash_timeout_sec,
                            fsop_timeout_sec=self.config.fsop_timeout_sec,
                            snapshot_callback=_git_snap,
                            extra_env={"PATH": f"{bin_dir}:{image_path}"},
                        )
                else:
                    assert agent_image is not None
                    git_rpc_dir = runtime_dir / "git-rpc"
                    git_rpc_sock = git_rpc_dir / "git.sock"
                    git_rpc_server = GitRpcServer(
                        git_rpc_sock,
                        container_workdir=self.spec.workdir,
                        events_log_path=events_log_path,
                        bare_repo_dir=bare_repo_dir,
                        git_state_dir=git_state_dir,
                        worktrees_repo_dir=worktrees_repo_dir,
                        run_dir=self.run_dir,
                        socket_mode=0o666,
                        cli_recorder=self._cli_recorder,
                    ).start()
                    git_rpc_server.register_worker(self.worker_id, wt_dir)

                    host_uid = os.getuid()
                    host_gid = os.getgid()
                    effective_user = f"{host_uid}:{host_gid}" if self.host_user_fallback else None
                    effective_home = "/tmp" if self.host_user_fallback else None
                    if self.host_user_fallback:
                        container_uid = host_uid
                        container_gid = host_gid
                        runs_as_root = host_uid == 0
                    elif seed_info is not None:
                        container_uid = seed_info.runtime_info.uid
                        container_gid = seed_info.runtime_info.gid
                        runs_as_root = container_uid == 0
                    else:
                        container_uid = 0
                        container_gid = 0
                        runs_as_root = True

                    needs_uid_reclaim = container_uid != host_uid
                    needs_container_ownership = False
                    if not self.host_user_fallback and container_uid != 0 and container_uid != host_uid:
                        info = seed_info.runtime_info if seed_info is not None else None
                        if info is None or info.workdir_mode is None:
                            needs_container_ownership = True
                        else:
                            wd_uid = info.workdir_uid if info.workdir_uid is not None else 0
                            wd_gid = info.workdir_gid if info.workdir_gid is not None else 0
                            needs_container_ownership = is_dir_writable_by(
                                info.workdir_mode, wd_uid, wd_gid, container_uid, container_gid
                            )

                    # Strictly NO board mount/env, NO pf/pf-trace!
                    git_extra_mounts = (
                        MountSpec(source=str(bin_dir), target=CONTAINER_BIN_DIR, read_only=True),
                        MountSpec(source=str(git_rpc_dir), target=GIT_RPC_DIR, read_only=False),
                    )
                    git_extra_env: dict[str, str] = {
                        "PATH": f"{CONTAINER_BIN_DIR}:{image_path}",
                        "PF_WORKER_ID": self.worker_id,
                        PF_SESSION_ENV: self.session_id,
                    }
                    if effective_home is not None:
                        git_extra_env["HOME"] = effective_home

                    ac_mounts = seed_info.anti_cheat_mounts if seed_info is not None else ()
                    cname = _build_single_container_name(Arm.GIT, self.config.run_id, self.worker_id)
                    container_name_recorded = cname

                    git_ctr_kwargs: dict[str, Any] = {
                        "container_name": cname,
                        "allow_internet": self._network.agent_allow_internet,
                        "host_user_fallback": self.host_user_fallback,
                        "run_id": self.config.run_id,
                        "arm": Arm.GIT,
                        "worker_id": self.worker_id,
                        "session_id": self.session_id,
                        "extra_mounts": git_extra_mounts,
                        "extra_env": git_extra_env,
                        "protect_anti_cheat": bool(ac_mounts),
                        "image": agent_image,
                        "runtime_info": seed_info.runtime_info if seed_info is not None else None,
                    }
                    if _callable_accepts_kwarg(self.adapter.start_agent_container, "network_policy"):
                        git_ctr_kwargs["network_policy"] = self._network.network_policy
                    container = self.adapter.start_agent_container(
                        self.spec,
                        wt_dir,
                        **git_ctr_kwargs,
                    )
                    assert container.container_id is not None

                    ac_targets = tuple(m.target for m in ac_mounts)
                    reclaim_exclude_paths = ac_targets
                    norm_wd = posixpath.normpath(self.spec.workdir)
                    wd_posix = PurePosixPath(norm_wd)
                    ac_relpaths = tuple(
                        PurePosixPath(posixpath.normpath(t)).relative_to(wd_posix).as_posix()
                        for t in ac_targets
                        if PurePosixPath(posixpath.normpath(t)) != wd_posix
                        and PurePosixPath(posixpath.normpath(t)).is_relative_to(wd_posix)
                    )

                    reclaim_cb: Callable[[Sequence[str]], bool] | None = None
                    if needs_uid_reclaim:

                        def _reclaim_cb(
                            container_paths: Sequence[str],
                            _ctr: AgentContainer = container,
                            _ac_targets: tuple[str, ...] = ac_targets,
                            _wd: str = norm_wd,
                            _host_uid: int = host_uid,
                            _host_gid: int = host_gid,
                        ) -> bool:
                            if (
                                len(container_paths) == 1
                                and posixpath.normpath(container_paths[0]) == _wd
                                and _ac_targets
                            ):
                                return _chown_worktree_owner_best_effort(
                                    _ctr,
                                    _wd,
                                    _host_uid,
                                    _host_gid,
                                    exclude_paths=_ac_targets,
                                )
                            return _chown_container_paths_best_effort(
                                _ctr,
                                container_paths,
                                runs_as_root=True,
                                host_uid=_host_uid,
                                host_gid=_host_gid,
                            )

                        reclaim_cb = _reclaim_cb

                    grant_cb: Callable[[], bool] | None = None
                    if needs_container_ownership:
                        grant_excludes = (posixpath.join(norm_wd, ".git"), *ac_targets)
                        _chown_worktree_owner_best_effort(
                            container,
                            norm_wd,
                            container_uid,
                            container_gid,
                            exclude_paths=grant_excludes,
                        )

                        def _grant_cb(
                            _ctr: AgentContainer = container,
                            _wd: str = norm_wd,
                            _uid: int = container_uid,
                            _gid: int = container_gid,
                            _excludes: tuple[str, ...] = grant_excludes,
                            _host_uid: int = host_uid,
                        ) -> bool:
                            return _chown_worktree_owner_best_effort(
                                _ctr,
                                _wd,
                                _uid,
                                _gid,
                                exclude_paths=_excludes,
                                only_uid=_host_uid,
                            )

                        grant_cb = _grant_cb

                    if reclaim_cb is not None or grant_cb is not None or ac_relpaths:
                        git_rpc_server.register_worker(
                            self.worker_id,
                            wt_dir,
                            reclaim_ownership=reclaim_cb,
                            grant_ownership=grant_cb,
                            exclude_relpaths=ac_relpaths,
                        )
                    git_reclaim_cb = reclaim_cb
                    git_grant_cb = grant_cb

                    if self._workspace_override is not None:
                        workspace = self._workspace_override
                    else:
                        base_git_ws = ContainerToolWorkspace(
                            container.container_id,
                            workdir=self.spec.workdir,
                            user=effective_user,
                            home=effective_home,
                            fsop_bin=CONTAINER_FSOP_BIN,
                            trace_bin=CONTAINER_TRACE_BIN,
                            trace_enabled=False,
                            bash_timeout_sec=self.config.bash_timeout_sec,
                            fsop_timeout_sec=self.config.fsop_timeout_sec,
                            snapshot_callback=_git_snap,
                            allowed_bind_mounts=tuple(m.target for m in ac_mounts),
                        )
                        workspace = (
                            GitContextToolWorkspace(
                                base_git_ws,
                                worker_id=self.worker_id,
                                cli_recorder=self._cli_recorder,
                            )
                            if self._cli_recorder is not None
                            else base_git_ws
                        )

            if self.config.on_workspace_ready is not None:
                self.config.on_workspace_ready(workspace)

            # Update status to RUNNING before launching the host loop.
            self._update_worker_snapshot(
                status=WorkerStatus.RUNNING,
                container_name=container_name_recorded,
                clear_pause=True,
            )
            self._persist_state(status=RunStatus.RUNNING)

            wall_start_mono = float(self._clock())
            self._segment_start_mono = wall_start_mono
            self._wall_clock_paused = False
            wall_deadline = wall_start_mono + float(self.config.wall_timeout_sec)

            def _configure_ws_cancellation(deadline_val: float | None) -> None:
                cfg_fn = getattr(workspace, "configure_cancellation", None)
                if not callable(cfg_fn):
                    return
                cfg_kwargs: dict[str, Any] = {
                    "cancel_event": self._cancel_event,
                    "wall_deadline": deadline_val,
                }
                if _callable_accepts_kwarg(cfg_fn, "clock"):
                    cfg_kwargs["clock"] = self._clock
                cfg_fn(**cfg_kwargs)

            _configure_ws_cancellation(wall_deadline)

            def _should_pause() -> bool:
                if self._signal_stop_requested or self._stop_event.is_set():
                    return True
                arb = self._active_arbiter
                if arb is not None and arb.is_closed:
                    return True
                bud = self._active_budget
                if bud is not None:
                    return bud.check_deadline() != BudgetExpiryKind.NONE
                return float(self._clock()) >= wall_deadline

            def _pause_reason() -> str | None:
                arb = self._active_arbiter
                if arb is not None and arb.decision is not None:
                    return str(arb.decision.reason)
                with self._lock:
                    if self._stop_reason is not None:
                        return str(self._stop_reason)
                bud = self._active_budget
                if bud is not None:
                    bud_reason = bud.pause_reason_if_expired()
                    if bud_reason is not None:
                        return str(bud_reason)
                if float(self._clock()) >= wall_deadline:
                    return str(PauseReason.WALL_TIMEOUT)
                if self._signal_stop_requested:
                    return str(PauseReason.OPERATOR_STOP)
                return None

            def _on_progress(turns_now: int, tokens_now: int) -> None:
                self._update_worker_snapshot(turns=int(turns_now), total_tokens=int(tokens_now))
                bud = self._active_budget
                if bud is not None and bud.is_active:
                    bud.heartbeat(persist=True)
                    expiry = bud.check_deadline()
                    if expiry != BudgetExpiryKind.NONE:
                        arb = self._active_arbiter
                        if arb is not None:
                            kind = (
                                StepClosureKind.STEP_TIMEOUT
                                if expiry == BudgetExpiryKind.STEP_TIMEOUT
                                else StepClosureKind.SEGMENT_WALL_TIMEOUT
                            )
                            arb.try_commit(kind, reason=str(expiry))
                        self._cancel_event.set()
                        if expiry == BudgetExpiryKind.SEGMENT_WALL_TIMEOUT:
                            with self._lock:
                                if self._stop_reason is None:
                                    self._stop_reason = PauseReason.WALL_TIMEOUT
                            self._stop_event.set()
                max_tokens = int(self.config.max_total_tokens)
                if max_tokens > 0 and int(tokens_now) >= max_tokens and not self._stop_event.is_set():
                    with self._lock:
                        if self._stop_reason is None:
                            self._stop_reason = PauseReason.TOKEN_FUSE
                    self._stop_event.set()
                    self._cancel_event.set()
                self._persist_state(status=RunStatus.RUNNING)

            session_transport = _bind_cancellable_transport(self.config.transport, _should_pause)

            # Symmetric neutral prompts with pinned original task context across Tier-2 compactions.
            system_prompt = build_single_agent_system_prompt(self.config.arm, checkpoint_features=self._checkpoint_features)

            if not self._is_multi_step_chain:
                active_step_idx = self._resolve_active_step_index()
                active_step_nm = self._resolve_active_step_name()
                pinned_step = _resolve_pinned_step_spec(
                    self.spec,
                    step_index=active_step_idx,
                    step_name=active_step_nm,
                )
                if (
                    pinned_step is not None
                    and not (getattr(self.spec, "instruction_text", "") or "").strip()
                ):
                    pinned_step_instr = pinned_step.read_instruction()
                    task_prompt = build_single_agent_task_prompt(
                        self.spec,
                        step_index=pinned_step.index,
                        step_name=pinned_step.name,
                        instruction_text=pinned_step_instr,
                    )
                    pinned_task_context = build_single_agent_persistent_context(
                        self.spec,
                        step_index=pinned_step.index,
                        step_name=pinned_step.name,
                        instruction_text=pinned_step_instr,
                    )
                else:
                    task_prompt = build_single_agent_task_prompt(self.spec)
                    pinned_task_context = build_single_agent_persistent_context(self.spec)

                has_saved_ckpt = self.config.resume and _has_saved_session_checkpoint(self.session_db)
                session_task: str | None = None if has_saved_ckpt else task_prompt

                step_timeout_res = resolve_step_agent_timeout(self.spec, step=pinned_step)
                single_budget = StepBudgetTracker(
                    step_index=int(active_step_idx or 1),
                    step_name=str(active_step_nm or self.spec.slug),
                    step_timeout_sec=step_timeout_res.timeout_sec,
                    timeout_source=step_timeout_res.source,
                    segment_wall_timeout_sec=float(self.config.wall_timeout_sec),
                    chain_state=None,
                    segment_id=f"seg-{self._resume_count + 1}-{uuid.uuid4().hex[:8]}",
                    clock=self._clock,
                    utc_now_fn=self._utc_now_fn,
                )
                if self.config.resume and self._accumulated_wall_ms > 0:
                    single_budget._base_consumed_ms = int(self._accumulated_wall_ms)
                    single_budget._budget_doc["consumed_ms"] = int(self._accumulated_wall_ms)
                single_arbiter = StepClosureArbiter(
                    step_index=int(active_step_idx or 1),
                    step_name=str(active_step_nm or self.spec.slug),
                )
                single_prior_complete = bool(
                    self.config.resume
                    and _read_saved_session_checkpoint_meta(self.session_db).get("phase") == "complete"
                    and _read_saved_session_checkpoint_meta(self.session_db).get("pause") is None
                )
                self._active_budget = single_budget
                self._active_arbiter = single_arbiter
                single_budget.begin_segment()
                eff_rem = single_budget.effective_remaining_sec()
                eff_deadline = single_budget.effective_deadline_mono()
                _configure_ws_cancellation(eff_deadline)

                single_run_kwargs: dict[str, Any] = {
                    "task": session_task,
                    "transport": session_transport,
                    "wait": self.config.wait,
                    "system": system_prompt,
                    "snapshot_callback": snapshot_cb,
                    "compact_threshold_tokens": self.config.compact_threshold_tokens,
                    "compact_tail_tokens": self.config.compact_tail_tokens,
                    "wall_timeout_sec": (eff_rem if eff_rem is not None else max(0.0, wall_deadline - float(self._clock()))),
                    "acknowledge_uncertain": self.config.acknowledge_uncertain,
                    "renew_paused_fuse": self.config.resume,
                    "pause_requested": _should_pause,
                    "pause_reason_fn": _pause_reason,
                    "on_progress": _on_progress,
                    "git_commit_short": self.git_commit_short,
                    "pinned_task_context": pinned_task_context,
                }
                if self.config.resume and self.config.arm == Arm.PF and _callable_accepts_kwarg(
                    run_session, "refresh_system"
                ):
                    single_run_kwargs["refresh_system"] = True
                if _callable_accepts_kwarg(run_session, "clock"):
                    single_run_kwargs["clock"] = self._clock
                session_state = run_session(
                    self.session_dir,
                    self.config.provider,
                    workspace,
                    **single_run_kwargs,
                )

                self._merge_warnings(session_state.get("warnings") or ())
                final_turns = int(session_state.get("turns") or 0)
                final_tokens = int(session_state.get("total_tokens") or 0)

                expiry_after = single_budget.check_deadline()
                raw_pause_s = str(session_state.get("pause") or "")
                if raw_pause_s == str(PauseReason.STEP_TIMEOUT) or expiry_after == BudgetExpiryKind.STEP_TIMEOUT:
                    _, single_win = single_arbiter.try_commit(
                        StepClosureKind.STEP_TIMEOUT, reason=str(PauseReason.STEP_TIMEOUT)
                    )
                elif raw_pause_s == str(PauseReason.WALL_TIMEOUT) or expiry_after == BudgetExpiryKind.SEGMENT_WALL_TIMEOUT:
                    _, single_win = single_arbiter.try_commit(
                        StepClosureKind.SEGMENT_WALL_TIMEOUT, reason=str(PauseReason.WALL_TIMEOUT)
                    )
                elif session_state.get("phase") == "complete" and not raw_pause_s:
                    _, single_win = single_arbiter.try_commit(
                        StepClosureKind.FINALIZED, reason=str(StepClosureKind.FINALIZED)
                    )
                else:
                    _, single_win = single_arbiter.try_commit(
                        closure_kind_for_pause_reason(raw_pause_s or self._stop_reason),
                        reason=raw_pause_s or str(self._stop_reason or PauseReason.OPERATOR_STOP),
                    )
                delta_single_ms, _ = single_budget.settle_segment(stop_reason=single_win.reason)
                self._accumulated_wall_ms += delta_single_ms
                self._wall_clock_paused = True
                self._active_budget = None
                self._active_arbiter = None

                if single_win.kind == StepClosureKind.STEP_TIMEOUT:
                    run_status, worker_status, pause_reason = (
                        RunStatus.CAP_REACHED,
                        WorkerStatus.PAUSED,
                        PauseReason.STEP_TIMEOUT,
                    )
                elif single_win.kind == StepClosureKind.SEGMENT_WALL_TIMEOUT:
                    run_status, worker_status, pause_reason = (
                        RunStatus.CAP_REACHED,
                        WorkerStatus.PAUSED,
                        PauseReason.WALL_TIMEOUT,
                    )
                else:
                    run_status, worker_status, pause_reason = self._resolve_terminal_status(session_state)
                self._update_worker_snapshot(
                    status=worker_status,
                    pause_reason=pause_reason,
                    clear_pause=(pause_reason is None),
                    turns=final_turns,
                    total_tokens=final_tokens,
                )

                # Quiescence: freeze & stop RPC servers, clean up at_base & agent containers FIRST.
                pf_freeze_reason = str(pause_reason or run_status)
                pf_trunk_frozen.set()
                if pf_rpc_server is not None:
                    with contextlib.suppress(Exception):
                        pf_rpc_server.stop()
                    pf_rpc_server = None
                if git_rpc_server is not None:
                    with contextlib.suppress(Exception):
                        git_rpc_server.freeze_trunk(pf_freeze_reason)
                    with contextlib.suppress(Exception):
                        git_rpc_server.close()
                    git_rpc_server = None
                if self._cli_recorder is not None:
                    with contextlib.suppress(Exception):
                        self._cli_recorder.close(reason=pf_freeze_reason)
                    self._merge_warnings(self._cli_recorder.integrity_warnings())

                _cleanup_at_base_containers()
                _reclaim_and_remove_agent_container()

                # Direct live-workspace final export BEFORE FUSE unmount (NO forced git commit or pf publish!).
                verifier_root = self.run_dir / VERIFIER_DIRNAME
                active_step_name = self._resolve_active_step_name()
                resolved_step_idx = int(self.config.step_index or 1)
                resolved_step_label = active_step_name or "single"
                is_single_cap = run_status == RunStatus.CAP_REACHED
                is_single_timeout = bool(
                    single_win is not None and single_win.kind == StepClosureKind.STEP_TIMEOUT
                )
                single_sub_type = resolve_submission_type(
                    cap_reached=is_single_cap,
                    step_timeout_reached=is_single_timeout,
                    is_finalized=(not is_single_cap and not is_single_timeout),
                )
                single_published_fresh = None
                if run_status in (RunStatus.COMPLETED, RunStatus.CAP_REACHED) and active_export_root is not None:
                    if self.config.arm == Arm.PF and mounted is not None:
                        mounted.freeze()
                    if not (single_prior_complete and not is_single_cap):
                        pf_is_live_mount = bool(
                            self.config.arm == Arm.PF
                            and pf_store_db_path is not None
                            and pf_store_db_path.is_file()
                            and os.path.ismount(active_export_root)
                        )

                        def _single_export_fn(dst: Path) -> None:
                            if self.config.arm == Arm.PF:
                                if pf_is_live_mount:
                                    assert pf_store_db_path is not None
                                    materialize_pf_session(
                                        pf_store_db_path,
                                        self.session_id,
                                        dst,
                                        exclude_top_level_git=False,
                                    )
                                else:
                                    _copy_workspace_tree(active_export_root, dst, exclude_top_level_git=False)
                            else:
                                _copy_workspace_tree(active_export_root, dst, exclude_top_level_git=True)

                        single_published_fresh = publish_submission_generation(
                            verifier_root,
                            export_fn=_single_export_fn,
                            run_id=self.config.run_id,
                            task_slug=self.spec.slug,
                            step_index=resolved_step_idx,
                            step_name=resolved_step_label,
                            submission_type=single_sub_type,
                            compat_workspace_path=final_ws_dir,
                            exclude_top_level_git=(self.config.arm == Arm.GIT),
                        )
                        final_ws_exported = True
                    else:
                        final_ws_exported = bool(final_ws_dir.is_dir())

                # Unmount FUSE & close stores cleanly before WAL checkpoint and verification.
                if mounted is not None:
                    with contextlib.suppress(Exception):
                        mounted.stop()
                    mounted = None
                if tool_store is not None:
                    with contextlib.suppress(Exception):
                        tool_store.close()
                    tool_store = None
                if rpc_store is not None:
                    with contextlib.suppress(Exception):
                        rpc_store.close()
                    rpc_store = None

                if self.config.arm == Arm.PF:
                    _checkpoint_sqlite_wal(self.run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME)
                _checkpoint_sqlite_wal(self.session_db)

                # Freeze active wall clock and ended_at BEFORE separate Harbor verification so live
                # summary.json, run_config.json["accumulated_wall_ms"], calendar_span_ms, and offline
                # recomputation match identically (verifier runtime stays in verification.duration_ms).
                ended_at = utc_now_iso()
                wall_clock_ms = self._current_wall_ms()

                # Run clean separate Harbor verifier (or injected verifier_fn) on isolated copy of sealed snapshot.
                if final_ws_exported and not self.config.skip_verifier:
                    def _single_verify_fn(iso_ws: Path, attempt_logs: Path) -> VerificationResult | None:
                        if self.config.verifier_fn is not None:
                            raw_ver = self.config.verifier_fn(iso_ws)
                            if isinstance(raw_ver, VerificationResult):
                                return raw_ver
                            if raw_ver is not None:
                                reward_val = float(raw_ver)
                                return VerificationResult(
                                    reward=reward_val,
                                    verified=True,
                                    exit_code=0 if reward_val > 0.0 else 1,
                                )
                            return None
                        verify_kwargs: dict[str, Any] = {
                            "log_dir": attempt_logs,
                            "allow_internet": bool(self._network.verifier_allow_internet),
                            "run_id": self.config.run_id,
                            "arm": self.config.arm,
                        }
                        if _callable_accepts_kwarg(self.adapter.verify_workspace, "network_policy"):
                            verify_kwargs["network_policy"] = self._network.network_policy
                        if active_step_name is not None or _callable_accepts_kwarg(
                            self.adapter.verify_workspace, "step_name"
                        ):
                            verify_kwargs["step_name"] = active_step_name
                        return self.adapter.verify_workspace(
                            self.spec,
                            iso_ws,
                            **verify_kwargs,
                        )

                    single_ver_id = compute_verifier_identity(
                        self.spec,
                        step_name=active_step_name,
                        adapter=self.adapter,
                        verifier_allow_internet=bool(self._network.verifier_allow_internet),
                        network_policy=self._network.network_policy,
                        verifier_fn=self.config.verifier_fn,
                    )
                    single_outcome = resolve_or_verify_step_submission(
                        step_root=verifier_root,
                        verifier_root=verifier_root,
                        compat_workspace_path=final_ws_dir,
                        run_id=self.config.run_id,
                        task_slug=self.spec.slug,
                        step_index=resolved_step_idx,
                        step_name=resolved_step_label,
                        submission_type=single_sub_type,
                        verifier_identity=single_ver_id,
                        export_fn=None,
                        verify_fn=_single_verify_fn,
                        allow_saved_reuse=True,
                        allow_fresh_export=False,
                        skip_verifier=False,
                        saved_lifecycle="exported",
                        saved_export_digest=(
                            single_published_fresh.manifest.manifest_digest
                            if single_published_fresh is not None
                            else ""
                        ),
                        saved_manifest_algorithm=(
                            single_published_fresh.manifest.algorithm
                            if single_published_fresh is not None
                            else None
                        ),
                        closure_reason=str(
                            single_win.reason if single_win is not None else run_status
                        ),
                        cap_reached=is_single_cap,
                        step_timeout_reached=is_single_timeout,
                        exclude_top_level_git=(self.config.arm == Arm.GIT),
                        emit_step_name_in_verification_json=(active_step_name is not None),
                    )
                    if single_outcome.warnings:
                        _emit_warnings(list(single_outcome.warnings))
                        self._merge_warnings(single_outcome.warnings)
                    verification = single_outcome.verification
            else:
                # ------------------------------------------------------------------
                # Multi-step chain progression (keep container, FUSE, RPC, stores,
                # workspace, and session.sqlite3 ALIVE across steps 1..K).
                # ------------------------------------------------------------------
                def _snapshot_active_step_workspace(step_snapshot_dir: Path) -> WorkspaceSnapshotResult:
                    if self.config.arm == Arm.PF:
                        lock_ctx: Any = pf_rpc_lock if pf_rpc_lock is not None else contextlib.nullcontext()
                        with lock_ctx:
                            if delivery and delivery.frozen is not None and pf_store_db_path is not None:
                                try:
                                    return materialize_pf_session(
                                        pf_store_db_path, self.session_id, step_snapshot_dir, frozen=delivery.frozen
                                    )
                                except Exception as exc:
                                    delivery.invalidate_export(step_snapshot_dir, exc)
                            if mounted is not None:
                                mounted.freeze()
                            if pf_mountpoint is not None and os.path.ismount(pf_mountpoint):
                                assert pf_store_db_path is not None
                                return materialize_pf_session(
                                    pf_store_db_path,
                                    self.session_id,
                                    step_snapshot_dir,
                                    exclude_top_level_git=True,
                                )
                            if (
                                pf_mountpoint is not None
                                and pf_mountpoint.is_dir()
                                and any(pf_mountpoint.iterdir())
                            ):
                                return snapshot_workspace_clean(
                                    pf_mountpoint,
                                    step_snapshot_dir,
                                    exclude_top_level_git=True,
                                )
                            if pf_store_db_path is not None and pf_store_db_path.is_file():
                                return materialize_pf_session(
                                    pf_store_db_path,
                                    self.session_id,
                                    step_snapshot_dir,
                                    exclude_top_level_git=True,
                                )
                            assert pf_mountpoint is not None
                            return snapshot_workspace_clean(
                                pf_mountpoint,
                                step_snapshot_dir,
                                exclude_top_level_git=True,
                            )

                    assert git_wt_dir is not None
                    try:
                        if git_reclaim_cb is not None:
                            with contextlib.suppress(Exception):
                                git_reclaim_cb((self.spec.workdir,))
                        return snapshot_workspace_clean(
                            git_wt_dir,
                            step_snapshot_dir,
                            exclude_top_level_git=True,
                        )
                    finally:
                        if git_grant_cb is not None:
                            with contextlib.suppress(Exception):
                                git_grant_cb()

                deliverables_block = _spec_deliverables_block(self.spec)
                steps_root_dir = self.run_dir / "steps"
                chain_report_path = steps_root_dir / "chain_report.json"

                self._chain_state = ChainStateStore(
                    self.run_dir,
                    total_steps=len(all_steps),
                    selected_steps=len(selected_steps),
                    resume=self.config.resume,
                )

                def _make_n1_immutable_rebuild_fn(
                    step_idx: int,
                ) -> Callable[[Path], tuple[str, str] | None]:
                    """Attempt rebuild ONLY from a step-recorded immutable Git commit or PF publication."""
                    cs_rec = self._chain_state.get_step(step_idx)
                    recorded_commit = str(cs_rec.get("source_commit") or "").strip()
                    recorded_pub = str(cs_rec.get("source_pub_ref") or "").strip()

                    def _rebuild(dst_ws: Path) -> tuple[str, str] | None:
                        if self.config.arm == Arm.GIT:
                            if not recorded_commit:
                                return None
                            repo_dir = (
                                git_wt_dir
                                if (git_wt_dir is not None and git_wt_dir.is_dir())
                                else git_bare_repo_dir
                            )
                            if repo_dir is None or not repo_dir.exists():
                                return None
                            import subprocess
                            import tarfile
                            import tempfile

                            with tempfile.TemporaryFile() as arch_fh:
                                proc = subprocess.run(
                                    ["git", "archive", "--format=tar", recorded_commit],
                                    cwd=str(repo_dir),
                                    stdout=arch_fh,
                                    stderr=subprocess.PIPE,
                                    check=False,
                                )
                                if proc.returncode != 0:
                                    return None
                                arch_fh.seek(0)
                                with tarfile.open(fileobj=arch_fh, mode="r:") as tf:
                                    tf.extractall(dst_ws, filter="tar")
                            return ("git_commit", recorded_commit)

                        if self.config.arm == Arm.PF:
                            if not recorded_pub or pf_store_db_path is None or not pf_store_db_path.is_file():
                                return None
                            pub_id = parse_pf_trunk_version(recorded_pub)
                            materialize_pf_trunk(
                                pf_store_db_path,
                                dst_ws,
                                publication=pub_id,
                                include_shared_dir=False,
                            )
                            return ("pf_publication", recorded_pub)
                        return None

                    return _rebuild

                def _record_n1_immutable_source_candidate(step_idx: int, step_name_str: str) -> None:
                    if self.config.arm == Arm.GIT and git_wt_dir is not None and git_wt_dir.is_dir():
                        with contextlib.suppress(Exception):
                            proc = _run_host_git(["rev-parse", "HEAD"], cwd=git_wt_dir, check=False)
                            sha = (proc.stdout or "").strip()
                            if proc.returncode == 0 and sha:
                                self._chain_state.update_step(
                                    step_idx,
                                    step_name=step_name_str,
                                    source_commit=sha,
                                )
                    elif self.config.arm == Arm.PF and pf_store_db_path is not None and pf_store_db_path.is_file():
                        with contextlib.suppress(Exception):
                            pub_ref = _query_pf_trunk_version(pf_store_db_path)
                            if pub_ref:
                                self._chain_state.update_step(
                                    step_idx,
                                    step_name=step_name_str,
                                    source_pub_ref=pub_ref,
                                )

                completed_step_indices: set[int] = {
                    int(rec["step_index"])
                    for rec in step_results
                    if isinstance(rec.get("step_index"), int)
                    and not isinstance(rec.get("step_index"), bool)
                    and rec.get("status") in CLOSED_AGENT_STEP_STATUSES
                }
                prior_revealed_steps: list[tuple[int, str]] = [
                    (int(rec["step_index"]), str(rec.get("step_name") or ""))
                    for rec in step_results
                    if isinstance(rec.get("step_index"), int)
                    and not isinstance(rec.get("step_index"), bool)
                    and rec.get("status") in CLOSED_AGENT_STEP_STATUSES
                ]

                # Audit already-reported steps on --resume (catches retroactive W6+ tampering
                # WITHOUT ever backfilling an earlier step from a later workspace!).
                if self.config.resume and step_results:
                    steps_by_idx = {st.index: st for st in selected_steps}
                    for rec_idx, rec in enumerate(list(step_results)):
                        r_sidx = rec.get("step_index")
                        r_sname = str(rec.get("step_name") or "")
                        r_dig = str(rec.get("manifest_digest") or "")
                        r_ed = rec.get("export_dir")
                        if not (isinstance(r_sidx, int) and not isinstance(r_sidx, bool) and r_sname and r_dig and isinstance(r_ed, str)):
                            continue
                        if rec.get("status") not in CLOSED_AGENT_STEP_STATUSES or rec.get("cap_reached"):
                            continue
                        st_obj = steps_by_idx.get(r_sidx)
                        if st_obj is None:
                            continue
                        st_dir_root = steps_root_dir / st_obj.name
                        st_ver_root = st_dir_root / VERIFIER_DIRNAME
                        st_ws_compat = st_dir_root / "workspace"
                        st_ver_id = compute_verifier_identity(
                            self.spec,
                            step=st_obj,
                            step_name=st_obj.name,
                            adapter=self.adapter,
                            verifier_allow_internet=bool(self._network.verifier_allow_internet),
                            network_policy=self._network.network_policy,
                            verifier_fn=self.config.verifier_fn,
                        )

                        def _audit_verify_fn(
                            iso_ws: Path,
                            attempt_logs: Path,
                            _st: MultiStepSpec = st_obj,
                        ) -> VerificationResult | None:
                            if self.config.verifier_fn is not None:
                                fn_kw: dict[str, Any] = {}
                                if _callable_accepts_kwarg(self.config.verifier_fn, "step_name"):
                                    fn_kw["step_name"] = _st.name
                                if _callable_accepts_kwarg(self.config.verifier_fn, "step_index"):
                                    fn_kw["step_index"] = _st.index
                                raw_v = self.config.verifier_fn(iso_ws, **fn_kw)
                                if isinstance(raw_v, VerificationResult):
                                    return raw_v
                                if raw_v is not None:
                                    rv = float(raw_v)
                                    return VerificationResult(reward=rv, verified=True, exit_code=0 if rv > 0.0 else 1)
                                return None
                            vk: dict[str, Any] = {
                                "log_dir": attempt_logs,
                                "allow_internet": bool(self._network.verifier_allow_internet),
                                "run_id": self.config.run_id,
                                "arm": self.config.arm,
                                "step_name": _st.name,
                            }
                            if _callable_accepts_kwarg(self.adapter.verify_workspace, "network_policy"):
                                vk["network_policy"] = self._network.network_policy
                            return self.adapter.verify_workspace(self.spec, iso_ws, **vk)

                        audit_out = resolve_or_verify_step_submission(
                            step_root=st_dir_root,
                            verifier_root=st_ver_root,
                            compat_workspace_path=st_ws_compat,
                            run_id=self.config.run_id,
                            task_slug=self.spec.slug,
                            step_index=st_obj.index,
                            step_name=st_obj.name,
                            submission_type=resolve_submission_type(
                                cap_reached=bool(rec.get("cap_reached")),
                                step_timeout_reached=bool(rec.get("step_timeout_reached")),
                                is_finalized=not bool(rec.get("cap_reached") or rec.get("step_timeout_reached")),
                            ),
                            verifier_identity=st_ver_id,
                            export_fn=None,
                            verify_fn=_audit_verify_fn,
                            rebuild_source_fn=_make_n1_immutable_rebuild_fn(st_obj.index),
                            allow_saved_reuse=True,
                            allow_fresh_export=False,
                            skip_verifier=bool(self.config.skip_verifier),
                            saved_lifecycle=str(self._chain_state.get_step(st_obj.index).get("lifecycle") or "reported"),
                            saved_export_digest=r_dig,
                            saved_manifest_algorithm=rec.get("manifest_algorithm"),
                            closure_reason=str(rec.get("closure_reason") or "finalized"),
                            cap_reached=bool(rec.get("cap_reached")),
                            step_timeout_reached=bool(rec.get("step_timeout_reached")),
                            exclude_top_level_git=True,
                        )
                        if audit_out.warnings:
                            _emit_warnings(list(audit_out.warnings))
                            self._merge_warnings(audit_out.warnings)
                        upd = audited_step_result(rec, audit_out, st_obj, self.config.pass_threshold)
                        step_results[rec_idx] = upd

                last_exported_step_dir: Path | None = None
                last_step_verification: VerificationResult | None = None
                last_step_name: str | None = None
                already_stopped_by_min_reward: dict[str, Any] | None = None
                official = [r for r in step_results if r.get("score_eligible")]
                if official:
                    prev_last = official[-1]
                    raw_prev_dir = prev_last.get("export_dir")
                    if isinstance(raw_prev_dir, str) and raw_prev_dir.strip():
                        cand_prev = Path(raw_prev_dir)
                        if cand_prev.is_dir():
                            last_exported_step_dir = cand_prev
                    last_step_name = _normalize_step_name(prev_last.get("step_name"))
                    raw_prev_ver = prev_last.get("verification_path")
                    if isinstance(raw_prev_ver, str) and raw_prev_ver.strip():
                        last_step_verification = _load_saved_verification(
                            Path(raw_prev_ver),
                            expected_step_name=last_step_name,
                            require_meta=False,
                        )
                    for rec in step_results:
                        if rec.get("min_reward_failed"):
                            already_stopped_by_min_reward = rec
                            break

                run_status = RunStatus.COMPLETED
                worker_status = WorkerStatus.DONE
                pause_reason = None
                final_turns = int(self._worker_snapshot.turns)
                final_tokens = int(self._worker_snapshot.total_tokens)
                stopped_early = False
                stopped_by_min_reward = False
                stop_reason: str | None = None
                first_step_in_this_segment = True
                segment_wall_remaining_sec = float(self.config.wall_timeout_sec)
                self._wall_clock_paused = True

                # Keep the previously disclosed session position, even if older evidence is incomplete.
                resume_index = self._resumed_step_index or 1
                pending = next((
                    r for r in step_results if r.get("status") == VERIFICATION_PENDING_STATUS
                    and (r.get("step_index") or 0) >= resume_index
                ), None)
                if pending:
                    stopped_early = True
                    stop_reason = f"verification_pending:{pending.get('step_name')}"
                elif already_stopped_by_min_reward is not None:
                    stopped_by_min_reward = True
                    stopped_early = True
                    stop_reason = (
                        f"step {already_stopped_by_min_reward.get('step_index')} "
                        f"({already_stopped_by_min_reward.get('step_name')}) "
                        f"below min_reward {already_stopped_by_min_reward.get('min_reward')}"
                    )
                else:
                    for idx, step in enumerate(selected_steps):
                        if step.index in completed_step_indices:
                            continue

                        if delivery:
                            delivery.activate(steps_root_dir, selected_steps[:idx], (self.session_id,))
                        self._active_step_index = step.index
                        self._active_step_name = step.name
                        self._completed_steps = sum(bool(r.get("score_eligible")) for r in step_results)
                        if self._cli_recorder is not None:
                            self._cli_recorder.set_step_index(step.index)

                        cs_step = self._chain_state.get_step(step.index)
                        saved_lifecycle = str(cs_step.get("lifecycle") or "")
                        saved_closure_reason = str(cs_step.get("closure_reason") or "")
                        step_overlay_dict: dict[str, Any] | None = (
                            dict(cs_step["workdir_overlay"])
                            if isinstance(cs_step.get("workdir_overlay"), dict)
                            else None
                        )
                        workdir_updated = bool(
                            step_overlay_dict.get("applied") if isinstance(step_overlay_dict, dict) else False
                        )

                        step_task_id = f"step:{step.index}:{step.name}"
                        saved_ckpt_meta = _read_saved_session_checkpoint_meta(self.session_db)
                        already_revealed_this_step = has_worker_received_step_reveal(
                            self.session_db,
                            step_index=step.index,
                            step_name=step.name,
                            is_first_step=(step.index == selected_steps[0].index),
                        )
                        is_resuming_this_step = bool(
                            self.config.resume
                            and first_step_in_this_segment
                            and already_revealed_this_step
                        )
                        # Window 1-5 recovery: session already finished or closed by official
                        # step_timeout before crash — skip `run_session` and go straight to verify/report!
                        step_already_closed_by_timeout = bool(
                            self.config.resume
                            and saved_closure_reason == str(PauseReason.STEP_TIMEOUT)
                            and saved_lifecycle
                            in ("closing_timeout", "exporting", "exported", "verifying", "verified", VERIFICATION_PENDING_STATUS)
                        )
                        step_already_completed_session = bool(
                            is_resuming_this_step
                            and saved_ckpt_meta.get("phase") == "complete"
                            and saved_ckpt_meta.get("pause") is None
                            and saved_lifecycle != "cap_reached_reported"
                            and not step_already_closed_by_timeout
                        )

                        # Unified idempotent workspace preparation for ALL steps (Step 1 & Step k+1,
                        # fresh & resume) — NO first-start flag branch! Must reach `committed` or
                        # `not_required` BEFORE revealing this step's instructions.
                        step_unsynced_workers: set[str] = set()
                        step_conflict_evidence: dict[str, str] = {}
                        if not (step_already_closed_by_timeout or step_already_completed_session):
                            if step.index > selected_steps[0].index and not is_step_workspace_ready(
                                self._chain_state, step.index
                            ):
                                self._set_step_phase(
                                    StepPhase.ADVANCING,
                                    step=step,
                                    persist_run_state=True,
                                    reset_timestamp=True,
                                )

                            known_prior_entries = collect_prior_committed_manifest_entries(
                                self._chain_state,
                                before_step_index=step.index,
                            )

                            def _get_single_baseline() -> str | None:
                                if self.config.arm == Arm.PF:
                                    if pf_store_db_path is not None and pf_store_db_path.is_file():
                                        with contextlib.suppress(sqlite3.Error):
                                            c = sqlite3.connect(
                                                f"file:{pf_store_db_path.resolve()}?mode=ro",
                                                uri=True,
                                                timeout=2.0,
                                            )
                                            try:
                                                r = c.execute("SELECT COALESCE(MAX(id), 0) FROM publications").fetchone()
                                                if r is not None and int(r[0] or 0) > 0:
                                                    return f"pub:{int(r[0])}"
                                            finally:
                                                c.close()
                                    return None
                                if git_bare_repo_dir is not None and git_bare_repo_dir.is_dir():
                                    proc = _run_host_git(
                                        ["rev-parse", "--verify", "refs/heads/main"],
                                        cwd=git_bare_repo_dir,
                                        check=False,
                                    )
                                    if proc.returncode == 0 and proc.stdout.strip():
                                        return proc.stdout.strip()
                                return None

                            def _apply_single_overlay(
                                st: MultiStepSpec,
                                *,
                                manifest: Any = None,
                                target_baseline: str | None = None,
                                worker_ids: Sequence[str] = (),
                                isolated_workers: Sequence[str] = (),
                                on_trunk_landed: Callable[..., None] | None = None,
                                on_member_synced: Callable[[str, Mapping[str, Any]], None] | None = None,
                                _known_prior: dict[str, dict[str, Any]] = known_prior_entries,
                            ) -> Any:
                                if self.config.arm == Arm.PF:
                                    assert pf_store_db_path is not None
                                    return apply_single_pf_step_workdir(
                                        st,
                                        store_db_path=pf_store_db_path,
                                        session_id=self.session_id,
                                        mountpoint=pf_mountpoint,
                                        mounted=mounted,
                                        rpc_lock=pf_rpc_lock,
                                        reload_policy_cb=pf_reload_policy_cb,
                                        host_task_policy_path=pf_active_policy_path,
                                        manifest=manifest,
                                        target_baseline=target_baseline,
                                        worker_ids=worker_ids,
                                        isolated_workers=isolated_workers,
                                        preserve_local_edits=True,
                                        known_baseline_entries=_known_prior,
                                        run_dir=self.run_dir,
                                        on_trunk_landed=on_trunk_landed,
                                        on_member_synced=on_member_synced,
                                    )
                                assert git_wt_dir is not None
                                return apply_single_git_step_workdir(
                                    st,
                                    git_wt_dir,
                                    reclaim_cb=git_reclaim_cb,
                                    grant_cb=git_grant_cb,
                                    container_workdir=self.spec.workdir,
                                    bare_repo_dir=git_bare_repo_dir,
                                    worker_id=self.worker_id,
                                    manifest=manifest,
                                    target_baseline=target_baseline,
                                    worker_ids=worker_ids,
                                    isolated_workers=isolated_workers,
                                    preserve_local_edits=True,
                                    known_baseline_entries=_known_prior,
                                    run_dir=self.run_dir,
                                    on_trunk_landed=on_trunk_landed,
                                    on_member_synced=on_member_synced,
                                )

                            prep_res = prepare_step_workspace(
                                chain_state=self._chain_state,
                                step=step,
                                arm=self.config.arm,
                                worker_ids=(self.worker_id,),
                                isolated_workers=(),
                                get_baseline_version=_get_single_baseline,
                                apply_overlay_fn=_apply_single_overlay,
                            )
                            if prep_res.warnings:
                                self._merge_warnings(prep_res.warnings)
                            if not prep_res.is_ready:
                                raise RuntimeError(
                                    f"Step {step.index} ({step.name}) workspace preparation not committed: {prep_res.status}"
                                )
                            step_overlay_dict = prep_res.to_overlay_dict()
                            workdir_updated = prep_res.workdir_updated
                            step_unsynced_workers = set(prep_res.unsynced_workers)
                            step_conflict_evidence = dict(prep_res.overlay_result.conflict_evidence)
                            self._applied_workdir_steps.add(step.index)

                        self._chain_state.ensure_watermarks_start(
                            step.index,
                            step_name=step.name,
                            arm=self.config.arm,
                        )

                        step_instruction = step.read_instruction()
                        if step.index == selected_steps[0].index:
                            step_prompt = build_single_agent_task_prompt(
                                self.spec,
                                step_index=step.index,
                                step_name=step.name,
                                instruction_text=step_instruction,
                            )
                        else:
                            step_prompt = build_single_agent_step_prompt(
                                slug=self.spec.slug,
                                workdir=self.spec.workdir,
                                deliverables_block=deliverables_block,
                                step_index=step.index,
                                step_name=step.name,
                                instruction_text=step_instruction,
                                workdir_updated=workdir_updated,
                            )
                        if self.worker_id in step_unsynced_workers:
                            ev_rel = step_conflict_evidence.get(self.worker_id)
                            ev_note = f" (conflict evidence: {ev_rel})" if ev_rel else ""
                            step_prompt = (
                                f"{step_prompt.rstrip()}\n\n"
                                f"[Workspace Notice] Existing local edits collided with Step {step.index} "
                                f"overlay inputs and were preserved intact{ev_note}. Inspect your workspace "
                                f"and reconcile as needed."
                            )
                        pinned_ctx = build_single_agent_persistent_context(
                            self.spec,
                            step_index=step.index,
                            step_name=step.name,
                            instruction_text=step_instruction if (step_instruction.strip() or step.index > 1) else None,
                            prior_steps=prior_revealed_steps,
                        )

                        use_resume_flags = bool(self.config.resume and first_step_in_this_segment)
                        first_step_in_this_segment = False

                        self._chain_state.update_step(step.index, step_name=step.name, min_reward=step.min_reward)
                        step_timeout_res = resolve_step_agent_timeout(self.spec, step=step)
                        step_budget = StepBudgetTracker(
                            step_index=step.index,
                            step_name=step.name,
                            step_timeout_sec=step_timeout_res.timeout_sec,
                            timeout_source=step_timeout_res.source,
                            segment_wall_timeout_sec=segment_wall_remaining_sec,
                            chain_state=self._chain_state,
                            segment_id=f"seg-{self._resume_count + 1}-s{step.index}-{uuid.uuid4().hex[:8]}",
                            clock=self._clock,
                            utc_now_fn=self._utc_now_fn,
                        )
                        self._merge_warnings(step_budget.warnings)
                        step_arbiter = StepClosureArbiter(step_index=step.index, step_name=step.name)

                        if step_already_closed_by_timeout:
                            _, step_decision = step_arbiter.try_commit(
                                StepClosureKind.STEP_TIMEOUT,
                                reason=str(PauseReason.STEP_TIMEOUT),
                            )
                            step_run_status = RunStatus.COMPLETED
                            step_worker_status = WorkerStatus.DONE
                            step_pause_reason = None
                            final_turns = int(saved_ckpt_meta.get("turns") or final_turns)
                            final_tokens = int(saved_ckpt_meta.get("total_tokens") or final_tokens)
                            step_agent_wall_ms = step_budget.consumed_ms()
                        elif step_already_completed_session:
                            _, step_decision = step_arbiter.try_commit(
                                StepClosureKind.FINALIZED,
                                reason=str(StepClosureKind.FINALIZED),
                            )
                            step_run_status = RunStatus.COMPLETED
                            step_worker_status = WorkerStatus.DONE
                            step_pause_reason = None
                            final_turns = int(saved_ckpt_meta.get("turns") or final_turns)
                            final_tokens = int(saved_ckpt_meta.get("total_tokens") or final_tokens)
                            step_agent_wall_ms = step_budget.consumed_ms()
                        else:
                            session_task = None if already_revealed_this_step else step_prompt
                            self._cancel_event.clear()
                            self._chain_state.update_step(
                                step.index,
                                step_name=step.name,
                                lifecycle="running",
                                closure_reason=None,
                            )
                            self._set_step_phase(
                                StepPhase.RUNNING,
                                step=step,
                                persist_run_state=True,
                                reset_timestamp=(not is_resuming_this_step),
                            )

                            self._active_budget = step_budget
                            self._active_arbiter = step_arbiter
                            step_budget.begin_segment()
                            self._segment_start_mono = float(self._clock())
                            self._wall_clock_paused = False
                            eff_rem = step_budget.effective_remaining_sec()
                            eff_deadline = step_budget.effective_deadline_mono()
                            _configure_ws_cancellation(eff_deadline)

                            pre_expiry = step_budget.check_deadline()
                            if pre_expiry != BudgetExpiryKind.NONE:
                                session_state = {
                                    "phase": "paused",
                                    "pause": str(pre_expiry),
                                    "turns": final_turns,
                                    "total_tokens": final_tokens,
                                    "warnings": [],
                                }
                            else:
                                run_session_kwargs: dict[str, Any] = {
                                    "task": session_task,
                                    "task_id": step_task_id,
                                    "transport": session_transport,
                                    "wait": self.config.wait,
                                    "system": system_prompt,
                                    "snapshot_callback": snapshot_cb,
                                    "compact_threshold_tokens": self.config.compact_threshold_tokens,
                                    "compact_tail_tokens": self.config.compact_tail_tokens,
                                    "wall_timeout_sec": (
                                        eff_rem if eff_rem is not None else segment_wall_remaining_sec
                                    ),
                                    "acknowledge_uncertain": (
                                        self.config.acknowledge_uncertain if use_resume_flags else False
                                    ),
                                    "renew_paused_fuse": use_resume_flags,
                                    "pause_requested": _should_pause,
                                    "pause_reason_fn": _pause_reason,
                                    "on_progress": _on_progress,
                                    "git_commit_short": self.git_commit_short,
                                    "pinned_task_context": pinned_ctx,
                                }
                                if self.config.resume and self.config.arm == Arm.PF and _callable_accepts_kwarg(
                                    run_session, "refresh_system"
                                ):
                                    run_session_kwargs["refresh_system"] = True
                                if _callable_accepts_kwarg(run_session, "step_index"):
                                    run_session_kwargs["step_index"] = int(step.index)
                                if _callable_accepts_kwarg(run_session, "step_remaining_sec"):
                                    run_session_kwargs["step_remaining_sec"] = step_budget.step_remaining_sec
                                if _callable_accepts_kwarg(run_session, "clock"):
                                    run_session_kwargs["clock"] = self._clock
                                if _callable_accepts_kwarg(run_session, "on_task_persisted"):
                                    def _on_single_task_persisted(
                                        _meta: dict[str, Any],
                                        _st_idx: int = step.index,
                                        _st_name: str = step.name,
                                    ) -> None:
                                        with contextlib.suppress(Exception):
                                            record_step_reveal(
                                                self._chain_state,
                                                step_index=_st_idx,
                                                step_name=_st_name,
                                                worker_id=self.worker_id,
                                            )

                                    run_session_kwargs["on_task_persisted"] = _on_single_task_persisted
                                session_state = run_session(
                                    self.session_dir,
                                    self.config.provider,
                                    workspace,
                                    **run_session_kwargs,
                                )

                            self._merge_warnings(session_state.get("warnings") or ())
                            final_turns = int(session_state.get("turns") or 0)
                            final_tokens = int(session_state.get("total_tokens") or 0)

                            # Single-commit arbitration between completion, step_timeout, segment wall_timeout, and HOLD/pause.
                            raw_pause = str(session_state.get("pause") or "")
                            post_expiry = step_budget.check_deadline()
                            if raw_pause == str(PauseReason.STEP_TIMEOUT) or post_expiry == BudgetExpiryKind.STEP_TIMEOUT:
                                _, step_decision = step_arbiter.try_commit(
                                    StepClosureKind.STEP_TIMEOUT,
                                    reason=str(PauseReason.STEP_TIMEOUT),
                                )
                            elif raw_pause == str(PauseReason.WALL_TIMEOUT) or post_expiry == BudgetExpiryKind.SEGMENT_WALL_TIMEOUT:
                                _, step_decision = step_arbiter.try_commit(
                                    StepClosureKind.SEGMENT_WALL_TIMEOUT,
                                    reason=str(PauseReason.WALL_TIMEOUT),
                                )
                            elif raw_pause == str(PauseReason.USAGE_LIMIT) or self._stop_reason == PauseReason.USAGE_LIMIT:
                                _, step_decision = step_arbiter.try_commit(
                                    StepClosureKind.HOLD,
                                    reason=str(PauseReason.USAGE_LIMIT),
                                )
                            elif session_state.get("phase") == "complete" and not raw_pause and not self._stop_event.is_set():
                                _, step_decision = step_arbiter.try_commit(
                                    StepClosureKind.FINALIZED,
                                    reason=str(StepClosureKind.FINALIZED),
                                )
                            else:
                                fallback_reason = raw_pause or str(self._stop_reason or PauseReason.OPERATOR_STOP)
                                _, step_decision = step_arbiter.try_commit(
                                    closure_kind_for_pause_reason(fallback_reason),
                                    reason=fallback_reason,
                                )

                            delta_step_wall_ms, step_agent_wall_ms = step_budget.settle_segment(
                                stop_reason=step_decision.reason
                            )
                            self._accumulated_wall_ms += delta_step_wall_ms
                            self._wall_clock_paused = True
                            segment_wall_remaining_sec = max(
                                0.0, segment_wall_remaining_sec - (delta_step_wall_ms / 1000.0)
                            )
                            self._active_budget = None
                            self._active_arbiter = None

                            if step_decision.kind == StepClosureKind.STEP_TIMEOUT:
                                step_run_status = RunStatus.COMPLETED
                                step_worker_status = WorkerStatus.DONE
                                step_pause_reason = None
                                self._chain_state.update_step(
                                    step.index,
                                    step_name=step.name,
                                    lifecycle="closing_timeout",
                                    closure_reason=str(PauseReason.STEP_TIMEOUT),
                                )
                            elif step_decision.kind == StepClosureKind.SEGMENT_WALL_TIMEOUT:
                                step_run_status = RunStatus.CAP_REACHED
                                step_worker_status = WorkerStatus.PAUSED
                                step_pause_reason = PauseReason.WALL_TIMEOUT
                                self._chain_state.update_step(
                                    step.index,
                                    step_name=step.name,
                                    closure_reason=str(PauseReason.WALL_TIMEOUT),
                                )
                            else:
                                step_run_status, step_worker_status, step_pause_reason = self._resolve_terminal_status(
                                    session_state
                                )
                                self._chain_state.update_step(
                                    step.index,
                                    step_name=step.name,
                                    closure_reason=step_decision.reason,
                                )

                            self._update_worker_snapshot(
                                status=step_worker_status,
                                pause_reason=step_pause_reason,
                                clear_pause=(step_pause_reason is None),
                                turns=final_turns,
                                total_tokens=final_tokens,
                            )

                            if step_decision.kind in (
                                StepClosureKind.HOLD,
                                StepClosureKind.OPERATOR_STOP,
                                StepClosureKind.TOKEN_FUSE,
                                StepClosureKind.WORKER_ISOLATED,
                                StepClosureKind.FAILED,
                            ) or step_run_status in (RunStatus.HOLD, RunStatus.PAUSED, RunStatus.FAILED):
                                run_status = step_run_status
                                worker_status = step_worker_status
                                pause_reason = step_pause_reason
                                stopped_early = True
                                stop_reason = str(step_pause_reason or step_decision.reason or step_run_status)
                                break

                        is_cap = bool(step_decision.kind == StepClosureKind.SEGMENT_WALL_TIMEOUT)
                        is_step_timeout = bool(step_decision.kind == StepClosureKind.STEP_TIMEOUT)
                        self._chain_state.record_watermarks_end(
                            step.index,
                            step_name=step.name,
                            arm=self.config.arm,
                            overwrite=(not (step_already_completed_session or step_already_closed_by_timeout)),
                        )
                        self._set_step_phase(
                            StepPhase.VERIFYING,
                            step=step,
                            persist_run_state=True,
                            reset_timestamp=True,
                        )

                        step_dir_root = steps_root_dir / step.name
                        step_snapshot_dir = step_dir_root / "workspace"
                        step_verifier_root = step_dir_root / VERIFIER_DIRNAME
                        cleanup_stale_export_staging(step_dir_root)

                        cs_latest = self._chain_state.get_step(step.index)
                        saved_export_digest = str(cs_latest.get("export_manifest_digest") or "")
                        saved_manifest_alg = (
                            str(cs_latest.get("export_manifest_algorithm") or "") or None
                        )
                        allow_saved_reuse = bool(
                            self.config.resume and not is_cap and saved_lifecycle != "cap_reached_reported"
                        )

                        def _step_export_fn(dst_ws: Path, _st: MultiStepSpec = step, _cap: bool = is_cap) -> None:
                            if not _cap:
                                _record_n1_immutable_source_candidate(_st.index, _st.name)
                            _snapshot_active_step_workspace(dst_ws)

                        def _step_verify_fn(
                            iso_ws: Path,
                            attempt_logs: Path,
                            _st: MultiStepSpec = step,
                        ) -> VerificationResult | None:
                            if self.config.verifier_fn is not None:
                                fn_kwargs: dict[str, Any] = {}
                                if _callable_accepts_kwarg(self.config.verifier_fn, "step_name"):
                                    fn_kwargs["step_name"] = _st.name
                                if _callable_accepts_kwarg(self.config.verifier_fn, "step_index"):
                                    fn_kwargs["step_index"] = _st.index
                                raw_ver = self.config.verifier_fn(iso_ws, **fn_kwargs)
                                if isinstance(raw_ver, VerificationResult):
                                    return raw_ver
                                if raw_ver is not None:
                                    reward_val = float(raw_ver)
                                    return VerificationResult(
                                        reward=reward_val,
                                        verified=True,
                                        exit_code=0 if reward_val > 0.0 else 1,
                                    )
                                return None
                            step_verify_kwargs: dict[str, Any] = {
                                "log_dir": attempt_logs,
                                "allow_internet": bool(self._network.verifier_allow_internet),
                                "run_id": self.config.run_id,
                                "arm": self.config.arm,
                                "step_name": _st.name,
                            }
                            if _callable_accepts_kwarg(self.adapter.verify_workspace, "network_policy"):
                                step_verify_kwargs["network_policy"] = self._network.network_policy
                            return self.adapter.verify_workspace(
                                self.spec,
                                iso_ws,
                                **step_verify_kwargs,
                            )

                        def _on_step_lc(
                            lc_state: str,
                            lc_fields: dict[str, Any],
                            _st: MultiStepSpec = step,
                        ) -> None:
                            self._chain_state.update_step(
                                _st.index,
                                step_name=_st.name,
                                lifecycle=lc_state,
                                **lc_fields,
                            )

                        step_ver_identity = compute_verifier_identity(
                            self.spec,
                            step=step,
                            step_name=step.name,
                            adapter=self.adapter,
                            verifier_allow_internet=bool(self._network.verifier_allow_internet),
                            network_policy=self._network.network_policy,
                            verifier_fn=self.config.verifier_fn,
                        )
                        ver_outcome = resolve_or_verify_step_submission(
                            chain_step=True,
                            step_root=step_dir_root,
                            verifier_root=step_verifier_root,
                            compat_workspace_path=step_snapshot_dir,
                            run_id=self.config.run_id,
                            task_slug=self.spec.slug,
                            step_index=step.index,
                            step_name=step.name,
                            submission_type=resolve_submission_type(
                                cap_reached=is_cap,
                                step_timeout_reached=is_step_timeout,
                                is_finalized=(not is_cap and not is_step_timeout),
                            ),
                            verifier_identity=step_ver_identity,
                            export_fn=_step_export_fn,
                            delivery_checkpoint=delivery.begin if delivery and delivery.features.capture and not is_cap else None,
                            verify_fn=_step_verify_fn,
                            rebuild_source_fn=_make_n1_immutable_rebuild_fn(step.index),
                            allow_saved_reuse=allow_saved_reuse,
                            skip_verifier=bool(self.config.skip_verifier),
                            saved_lifecycle=saved_lifecycle,
                            saved_export_digest=saved_export_digest,
                            saved_manifest_algorithm=saved_manifest_alg,
                            closure_reason=step_decision.reason,
                            cap_reached=is_cap,
                            step_timeout_reached=is_step_timeout,
                            exclude_top_level_git=True,
                            on_lifecycle=_on_step_lc,
                        )
                        if delivery and not is_cap:
                            delivery.confirm(step_dir_root, step.index, step.name)
                        if ver_outcome.warnings:
                            _emit_warnings(list(ver_outcome.warnings))
                            self._merge_warnings(ver_outcome.warnings)

                        snap_digest = ver_outcome.manifest_digest or ""
                        step_ver: VerificationResult | None = ver_outcome.verification
                        if not is_cap and ver_outcome.export_dir is not None and ver_outcome.export_dir.is_dir():
                            last_exported_step_dir = ver_outcome.export_dir
                        if not is_cap:
                            last_step_name = step.name
                            last_step_verification = step_ver

                        step_reward = step_ver.reward if step_ver is not None else None
                        step_verified = bool(step_ver.verified) if step_ver is not None else False
                        step_passed = bool(
                            step_verified
                            and step_reward is not None
                            and float(step_reward) >= float(self.config.pass_threshold)
                        )
                        prog = evaluate_harbor_step_progression(
                            closure_kind=step_decision.kind,
                            step_index=step.index,
                            step_name=step.name,
                            min_reward=step.min_reward,
                            skip_verifier=self.config.skip_verifier,
                            verified=step_verified,
                            reward=step_reward,
                            has_next_step=(idx + 1 < len(selected_steps)),
                            pause_reason=str(step_pause_reason) if step_pause_reason is not None else None,
                        )
                        min_reward_failed = prog.min_reward_failed
                        eff_step_status = (
                            VERIFICATION_PENDING_STATUS
                            if (ver_outcome.verification_pending and not min_reward_failed and not prog.cap_reached)
                            else prog.step_status
                        )

                        cs_now = self._chain_state.get_step(step.index)
                        wm_start = cs_now.get("watermarks_start") if isinstance(cs_now, dict) else None
                        wm_end = cs_now.get("watermarks_end") if isinstance(cs_now, dict) else None
                        verifier_dur_ms = int(step_ver.duration_ms) if step_ver is not None else 0
                        if self._cli_recorder is not None:
                            with contextlib.suppress(Exception):
                                self._cli_recorder.close_window(reason="step_complete")
                            self._merge_warnings(self._cli_recorder.integrity_warnings())
                        acc = collect_step_accounting(
                            self.run_dir,
                            arm=self.config.arm,
                            workers_count=1,
                            expected_worker_ids=(self.worker_id,),
                            step_index=step.index,
                            step_name=step.name,
                            agent_wall_clock_ms=step_agent_wall_ms,
                            verifier_duration_ms=verifier_dur_ms,
                            watermarks_start=wm_start,
                            watermarks_end=wm_end,
                        )
                        if self._chain_state is not None and isinstance(acc.get("cost_timing"), dict):
                            step_cov = acc["cost_timing"].get("cli_coverage")
                            if isinstance(step_cov, dict):
                                self._chain_state.record_step_cli_archive_integrity(
                                    step.index,
                                    {
                                        "integrity_status": step_cov.get("integrity_status"),
                                        "archive_protocol": step_cov.get("archive_protocol"),
                                        "legacy_pre_7_6": bool(step_cov.get("legacy_pre_7_6", False)),
                                        "observed_count": step_cov.get("observed_count"),
                                        "trusted_total": step_cov.get("trusted_total"),
                                        "gaps_count": int(step_cov.get("gaps_count") or 0),
                                    },
                                    step_name=step.name,
                                )

                        step_record: dict[str, Any] = {
                            "step_index": int(step.index),
                            "step_name": step.name,
                            "status": eff_step_status,
                            "closure_reason": prog.closure_reason,
                            "step_timeout_reached": prog.step_timeout_reached,
                            "reward": step_reward,
                            "verified": step_verified,
                            "passed": step_passed,
                            "cap_reached": prog.cap_reached,
                            "min_reward": step.min_reward,
                            "min_reward_failed": min_reward_failed,
                            "manifest_digest": snap_digest,
                            "manifest_algorithm": ver_outcome.manifest_algorithm,
                            "identity_digest": (
                                ver_outcome.identity.identity_digest if ver_outcome.identity is not None else None
                            ),
                            "submission_generation": ver_outcome.submission_generation,
                            "attempt_id": ver_outcome.attempt_id,
                            "score_quarantined": bool(ver_outcome.score_quarantined),
                            "quarantine_path": (
                                str(ver_outcome.quarantine_path) if ver_outcome.quarantine_path is not None else None
                            ),
                            "verification_provenance": ver_outcome.to_provenance_dict(),
                            "export_dir": str(ver_outcome.export_dir or step_snapshot_dir),
                            "verification_path": (
                                str(ver_outcome.verification_path)
                                if ver_outcome.verification_path is not None and step_ver is not None
                                else None
                            ),
                            "duration_ms": verifier_dur_ms,
                            "agent_wall_clock_ms": step_agent_wall_ms,
                            "step_budget": step_budget.snapshot(),
                            "workdir_overlay": step_overlay_dict,
                            "reward_details": dict(step_ver.reward_details) if step_ver is not None else {},
                            "ctrf_passed": int(step_ver.ctrf_passed) if step_ver is not None else 0,
                            "ctrf_failed": int(step_ver.ctrf_failed) if step_ver is not None else 0,
                            "ctrf_skipped": int(step_ver.ctrf_skipped) if step_ver is not None else 0,
                            "ctrf_total": int(step_ver.ctrf_total) if step_ver is not None else 0,
                            "cost_timing": acc["cost_timing"],
                            "collaboration": acc["collaboration"],
                            "per_worker": acc["per_worker"],
                        }
                        cs_prep_now = cs_now.get("workspace_prep") if isinstance(cs_now, Mapping) else None
                        if isinstance(cs_prep_now, Mapping):
                            step_record["workspace_prep"] = {
                                "status": cs_prep_now.get("status"),
                                "generation": cs_prep_now.get("generation"),
                                "input_digest": cs_prep_now.get("input_digest"),
                                "target_baseline": cs_prep_now.get("target_baseline"),
                                "trunk_target_version": cs_prep_now.get("trunk_target_version"),
                                "trunk_committed": cs_prep_now.get("trunk_committed"),
                                "trunk_adopted": cs_prep_now.get("trunk_adopted"),
                                "trunk_advanced": cs_prep_now.get("trunk_advanced"),
                                "members": dict(cs_prep_now.get("members") or {}),
                            }
                            if isinstance(cs_prep_now.get("system_injection"), Mapping):
                                step_record["system_workspace_injection"] = dict(cs_prep_now["system_injection"])
                        if "breakdown" in acc:
                            step_record["breakdown"] = acc["breakdown"]
                        elif step_ver is not None and isinstance(step_ver.reward_details.get("breakdown"), dict):
                            step_record["breakdown"] = dict(step_ver.reward_details["breakdown"])

                        step_record = normalize_step_result(step_record, self.config.pass_threshold)
                        upsert_step_result(step_results, step_record)
                        if not prog.cap_reached:
                            completed_step_indices.add(step.index)
                            if (step.index, step.name) not in prior_revealed_steps:
                                prior_revealed_steps.append((step.index, step.name))
                        self._completed_steps = sum(bool(r.get("score_eligible")) for r in step_results)

                        if prog.cap_reached:
                            run_status = RunStatus.CAP_REACHED
                            worker_status = step_worker_status
                            pause_reason = step_pause_reason
                            stopped_early = self._completed_steps < len(all_steps)
                            stop_reason = prog.stop_reason or str(PauseReason.WALL_TIMEOUT)
                        elif min_reward_failed:
                            stopped_by_min_reward = True
                            stopped_early = True
                            stop_reason = f"step {step.index} ({step.name}) below min_reward {step.min_reward}"
                            run_status = RunStatus.COMPLETED
                            worker_status = WorkerStatus.DONE
                            pause_reason = None
                        elif prog.stop_reason is not None:
                            stopped_early = self._completed_steps < len(all_steps)
                            stop_reason = prog.stop_reason
                            run_status = RunStatus.COMPLETED
                            worker_status = WorkerStatus.DONE
                            pause_reason = None

                        incremental_summary = build_multi_step_summary(
                            step_results,
                            total_steps=len(all_steps),
                            selected_steps=len(selected_steps),
                            reward_strategy=reward_strategy,
                            pass_threshold=self.config.pass_threshold,
                            stopped_early=stopped_early,
                            stopped_by_min_reward=stopped_by_min_reward,
                            stop_reason=stop_reason,
                        )
                        self._chain_progress = chain_progress(incremental_summary)
                        _atomic_write_text(
                            chain_report_path,
                            json.dumps(incremental_summary, indent=2, ensure_ascii=False) + "\n",
                        )
                        self._chain_state.update_step(
                            step.index,
                            step_name=step.name,
                            lifecycle=(
                                "cap_reached_reported"
                                if prog.cap_reached
                                else (VERIFICATION_PENDING_STATUS if not step_record["score_eligible"] else "reported")
                            ),
                            closure_reason=prog.closure_reason,
                        )

                        if not prog.should_advance:
                            break

                        # Cleanly close any interrupted tool calls before revealing Step k+1.
                        if is_step_timeout:
                            with contextlib.suppress(Exception):
                                close_pending_step_tools(
                                    self.session_dir,
                                    reason=str(PauseReason.STEP_TIMEOUT),
                                    step_index=step.index,
                                )
                        self._cancel_event.clear()

                        # Check chain-level budget/stop conditions before revealing Step k+1.
                        if idx + 1 < len(selected_steps):
                            max_tokens = int(self.config.max_total_tokens)
                            if max_tokens > 0 and final_tokens >= max_tokens:
                                run_status = RunStatus.PAUSED
                                worker_status = WorkerStatus.PAUSED
                                pause_reason = PauseReason.TOKEN_FUSE
                                stopped_early = True
                                stop_reason = str(PauseReason.TOKEN_FUSE)
                                break
                            if segment_wall_remaining_sec <= 0.0:
                                run_status = RunStatus.CAP_REACHED
                                worker_status = WorkerStatus.PAUSED
                                pause_reason = PauseReason.WALL_TIMEOUT
                                stopped_early = True
                                stop_reason = str(PauseReason.WALL_TIMEOUT)
                                break
                            if self._signal_stop_requested or self._stop_event.is_set():
                                pr_raw = _pause_reason()
                                if pr_raw == str(PauseReason.WALL_TIMEOUT):
                                    run_status = RunStatus.CAP_REACHED
                                    worker_status = WorkerStatus.PAUSED
                                    pause_reason = PauseReason.WALL_TIMEOUT
                                elif pr_raw == str(PauseReason.USAGE_LIMIT):
                                    run_status = RunStatus.HOLD
                                    worker_status = WorkerStatus.HOLD
                                    pause_reason = PauseReason.USAGE_LIMIT
                                else:
                                    run_status = RunStatus.PAUSED
                                    worker_status = WorkerStatus.PAUSED
                                    pause_reason = (
                                        PauseReason(pr_raw)
                                        if pr_raw in {str(r) for r in PauseReason}
                                        else PauseReason.OPERATOR_STOP
                                    )
                                stopped_early = True
                                stop_reason = str(pause_reason)
                                break

                if run_status == RunStatus.COMPLETED:
                    self._set_step_phase(
                        StepPhase.COMPLETED,
                        persist_run_state=False,
                        reset_timestamp=True,
                    )

                self._update_worker_snapshot(
                    status=worker_status,
                    pause_reason=pause_reason,
                    clear_pause=(pause_reason is None),
                    turns=final_turns,
                    total_tokens=final_tokens,
                )

                # Normal teardown after step loop completes (or stops early).
                pf_freeze_reason = str(pause_reason or run_status)
                pf_trunk_frozen.set()
                if pf_rpc_server is not None:
                    with contextlib.suppress(Exception):
                        pf_rpc_server.stop()
                    pf_rpc_server = None
                if git_rpc_server is not None:
                    with contextlib.suppress(Exception):
                        git_rpc_server.freeze_trunk(pf_freeze_reason)
                    with contextlib.suppress(Exception):
                        git_rpc_server.close()
                    git_rpc_server = None
                if self._cli_recorder is not None:
                    with contextlib.suppress(Exception):
                        self._cli_recorder.close(reason=pf_freeze_reason)
                    self._merge_warnings(self._cli_recorder.integrity_warnings())

                _cleanup_at_base_containers()
                _reclaim_and_remove_agent_container()

                if mounted is not None:
                    with contextlib.suppress(Exception):
                        mounted.stop()
                    mounted = None
                if tool_store is not None:
                    with contextlib.suppress(Exception):
                        tool_store.close()
                    tool_store = None
                if rpc_store is not None:
                    with contextlib.suppress(Exception):
                        rpc_store.close()
                    rpc_store = None

                if self.config.arm == Arm.PF:
                    _checkpoint_sqlite_wal(self.run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME)
                _checkpoint_sqlite_wal(self.session_db)

                if last_exported_step_dir is not None and last_exported_step_dir.is_dir():
                    _copy_workspace_tree(
                        last_exported_step_dir,
                        final_ws_dir,
                        exclude_top_level_git=True,
                    )
                    final_ws_exported = True

                ended_at = utc_now_iso()
                wall_clock_ms = self._current_wall_ms()

                multi_step_summary = build_multi_step_summary(
                    step_results,
                    total_steps=len(all_steps),
                    selected_steps=len(selected_steps),
                    reward_strategy=reward_strategy,
                    pass_threshold=self.config.pass_threshold,
                    stopped_early=stopped_early,
                    stopped_by_min_reward=stopped_by_min_reward,
                    stop_reason=stop_reason,
                )
                self._chain_progress = chain_progress(multi_step_summary)
                self._completed_steps = multi_step_summary["completed_steps"]
                _atomic_write_text(
                    chain_report_path,
                    json.dumps(multi_step_summary, indent=2, ensure_ascii=False) + "\n",
                )

                verification = last_step_verification
                if step_results:
                    verifier_root = self.run_dir / VERIFIER_DIRNAME
                    top_ver_payload: dict[str, Any] = {
                        **chain_progress(multi_step_summary),
                        "stopped_early": multi_step_summary["stopped_early"],
                        "multi_step": multi_step_summary,
                        "outcome_metrics": chain_outcome(
                            multi_step_summary, cap_reached=run_status == RunStatus.CAP_REACHED,
                        ).to_dict(),
                    }
                    if last_step_name is not None:
                        top_ver_payload["step_name"] = last_step_name
                    if last_step_verification is not None:
                        top_ver_payload["verification"] = last_step_verification.to_dict()
                    _atomic_write_text(
                        verifier_root / "verification.json",
                        json.dumps(top_ver_payload, indent=2, ensure_ascii=False) + "\n",
                    )

            if run_status == RunStatus.HOLD and not self._hold_counted_this_segment:
                self._hold_count += 1
                self._hold_counted_this_segment = True
            self._host_load_end = collect_host_load_snapshot(
                docker_bin=getattr(getattr(self, "adapter", None), "docker_bin", "docker")
            )
            self._resume_segments.append(
                {
                    "segment_index": self._resume_count + 1,
                    **({"workspace_checkpoints": asdict(self._checkpoint_features)} if self.config.arm == Arm.PF else {}),
                    "ended_at": ended_at,
                    "git_commit_short": self.git_commit_short,
                    "git_dirty": self.git_dirty,
                    "model": self.config.provider.model,
                    "provider": self.config.provider.provider,
                    "accumulated_wall_ms": wall_clock_ms,
                    "end_status": str(run_status),
                    "pause_reason": str(pause_reason) if pause_reason is not None else None,
                }
            )
            pending_final_state = self._snapshot_run_state(
                status=run_status,
                pause_reason=pause_reason,
                ended_at=ended_at,
            )
            self._persist_run_config(accumulated_wall_ms=wall_clock_ms)
            summary, summary_path = write_summary_metrics(
                self.run_dir,
                run_state=pending_final_state,
                verification=verification,
                wall_clock_ms=wall_clock_ms,
                multi_step_summary=multi_step_summary,
            )
            if pending_final_state.chain_progress is not None:
                pending_final_state = replace(pending_final_state, chain_cost=chain_cost(summary.cost_timing))
            final_state = self._persist_run_state_snapshot(
                pending_final_state,
                accumulated_wall_ms=wall_clock_ms,
            )
        except BaseException:
            fatal_error = True
            raise
        finally:
            if in_main:
                if prev_int is not None:
                    signal.signal(signal.SIGINT, prev_int)
                if prev_term is not None:
                    signal.signal(signal.SIGTERM, prev_term)

            pf_trunk_frozen.set()
            if pf_rpc_server is not None:
                with contextlib.suppress(Exception):
                    pf_rpc_server.stop()
            if git_rpc_server is not None:
                with contextlib.suppress(Exception):
                    git_rpc_server.close()
            if self._cli_recorder is not None:
                with contextlib.suppress(Exception):
                    self._cli_recorder.close()
            _cleanup_at_base_containers()
            _reclaim_and_remove_agent_container()
            if mounted is not None:
                with contextlib.suppress(Exception):
                    mounted.stop()
            if tool_store is not None:
                with contextlib.suppress(Exception):
                    tool_store.close()
            if rpc_store is not None:
                with contextlib.suppress(Exception):
                    rpc_store.close()
            if ctl_sock_tmp_dir is not None:
                shutil.rmtree(ctl_sock_tmp_dir, ignore_errors=True)
            if rpc_sock_tmp_dir is not None:
                shutil.rmtree(rpc_sock_tmp_dir, ignore_errors=True)

            if self.config.arm == Arm.PF:
                _checkpoint_sqlite_wal(self.run_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME)
            _checkpoint_sqlite_wal(self.session_db)

            if fatal_error and final_state is None:
                with contextlib.suppress(Exception):
                    err_reason = self._stop_reason or PauseReason.WORKSPACE_ERROR
                    self._update_worker_snapshot(
                        status=WorkerStatus.FAILED,
                        pause_reason=err_reason,
                    )
                    self._persist_state(
                        status=RunStatus.FAILED,
                        pause_reason=err_reason,
                        ended_at=utc_now_iso(),
                    )

        assert final_state is not None
        assert summary is not None
        assert summary_path is not None
        return SingleAgentResult(
            run_id=final_state.run_id,
            task_slug=final_state.task_slug,
            arm=final_state.arm,
            run_dir=self.run_dir,
            run_state=final_state,
            summary=summary,
            summary_path=summary_path,
            final_workspace_dir=final_ws_dir if final_ws_exported else None,
            verification=verification,
            warnings=final_state.warnings,
            turns=int(final_state.workers[0].turns) if final_state.workers else 0,
            total_tokens=int(final_state.workers[0].total_tokens) if final_state.workers else 0,
            wall_clock_ms=int(summary.cost_timing.wall_clock_ms),
            step_results=tuple(step_results),
            multi_step_summary=multi_step_summary,
        )


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------


def run_single_agent(
    task_dir: Path | str,
    arm: Arm | str,
    run_dir: Path | str,
    run_id: str | None = None,
    model: str | None = None,
    *,
    provider: Provider | None = None,
    provider_name: str | None = None,
    config_path: Path | str | None = None,
    reasoning_effort: str | None = None,
    reasoning_summary: str | None = None,
    compact_threshold_tokens: int | None = None,
    compact_tail_tokens: int | None = DEFAULT_COMPACT_TAIL_TOKENS,
    wall_timeout_sec: float | None = None,
    max_total_tokens: int | None = None,
    max_request_seconds: float | None = None,
    network_policy: str = DEFAULT_RUNNER_NETWORK_POLICY,
    allow_internet: bool | None = None,
    verifier_allow_internet: bool | None = None,
    host_user_fallback: bool | None = None,
    host_task_policy_path: Path | str | None = None,
    native_bin_dir: Path | str = DEFAULT_HOST_NATIVE_BIN_DIR,
    bash_timeout_sec: float = DEFAULT_BASH_TIMEOUT_SEC,
    fsop_timeout_sec: float = DEFAULT_FSOP_TIMEOUT_SEC,
    skip_verifier: bool = False,
    resume: bool = False,
    acknowledge_uncertain: bool = False,
    tasks_root: Path | str = DEFAULT_TASKS_ROOT,
    repo_root: str | None = None,
    git_commit_short: str | None = None,
    git_dirty: bool | None = None,
    comparison_unit_id: str | None = None,
    model_batch_id: str | None = None,
    order_seed: str | None = None,
    order_slot: int | None = None,
    run_kind: str = "primary",
    repeat_idx: int = 1,
    parent_unit_id: str | None = None,
    step_index: int | None = None,
    step_name: str | None = None,
    max_steps: int | None = None,
    pass_threshold: float = 1.0,
    transport: Callable[..., dict[str, Any]] = send,
    wait: Callable[[float], None] = time.sleep,
    adapter: HarborAdapter | None = None,
    spec: HarborTaskSpec | None = None,
    workspace_override: Any = None,
    use_local_workspace: bool = False,
    seed_dir_override: Path | str | None = None,
    verifier_fn: Callable[..., VerificationResult | float | None] | None = None,
    on_workspace_ready: Callable[[Any], None] | None = None,
) -> SingleAgentResult:
    """Execute or resume a strictly symmetric single-agent (`--mode single`) run."""
    resolved_arm = _coerce_arm(arm)
    resolved_task_dir = (
        Path(task_dir).expanduser().resolve()
        if spec is not None
        else resolve_task_dir(task_dir, tasks_root=Path(tasks_root))
    )
    resolved_run_id = run_id or default_run_id(resolved_arm)
    resolved_run_dir = Path(run_dir).expanduser().resolve()
    resolved_tail = (
        DEFAULT_COMPACT_TAIL_TOKENS if compact_tail_tokens is None else int(compact_tail_tokens)
    )
    resolved_wall = (
        float(DEFAULT_WALL_TIMEOUT_SEC) if wall_timeout_sec is None else float(wall_timeout_sec)
    )
    resolved_max_tokens = (
        DEFAULT_MAX_TOTAL_TOKENS if max_total_tokens is None else int(max_total_tokens)
    )
    resolved_provider = _resolve_single_provider(
        provider=provider,
        model=model,
        provider_name=provider_name,
        config_path=config_path,
        reasoning_effort=reasoning_effort,
        reasoning_summary=reasoning_summary,
        compact_threshold_tokens=compact_threshold_tokens,
        compact_tail_tokens=resolved_tail,
        max_request_seconds=max_request_seconds,
    )
    resolved_policy = (
        Path(host_task_policy_path).expanduser().resolve()
        if host_task_policy_path is not None
        else None
    )
    resolved_seed_override = (
        Path(seed_dir_override).expanduser().resolve()
        if seed_dir_override is not None
        else None
    )

    cfg = SingleAgentConfig(
        task_dir=resolved_task_dir,
        arm=resolved_arm,
        run_dir=resolved_run_dir,
        run_id=resolved_run_id,
        provider=resolved_provider,
        wall_timeout_sec=resolved_wall,
        max_total_tokens=resolved_max_tokens,
        network_policy=network_policy,
        allow_internet=None if allow_internet is None else bool(allow_internet),
        verifier_allow_internet=None if verifier_allow_internet is None else bool(verifier_allow_internet),
        host_user_fallback=host_user_fallback,
        host_task_policy_path=resolved_policy,
        compact_threshold_tokens=compact_threshold_tokens,
        compact_tail_tokens=resolved_tail,
        native_bin_dir=Path(native_bin_dir).expanduser().resolve(),
        bash_timeout_sec=float(bash_timeout_sec),
        fsop_timeout_sec=float(fsop_timeout_sec),
        skip_verifier=bool(skip_verifier),
        resume=bool(resume),
        acknowledge_uncertain=bool(acknowledge_uncertain),
        repo_root=repo_root,
        git_commit_short=git_commit_short,
        git_dirty=git_dirty,
        comparison_unit_id=comparison_unit_id,
        model_batch_id=model_batch_id,
        order_seed=order_seed,
        order_slot=order_slot,
        run_kind=run_kind,
        repeat_idx=repeat_idx,
        parent_unit_id=parent_unit_id,
        step_index=step_index,
        step_name=step_name,
        max_steps=max_steps,
        pass_threshold=float(pass_threshold),
        use_local_workspace=bool(use_local_workspace),
        seed_dir_override=resolved_seed_override,
        transport=transport,
        wait=wait,
        verifier_fn=verifier_fn,
        on_workspace_ready=on_workspace_ready,
    )
    return _SingleAgentRunner(
        cfg,
        adapter=adapter,
        spec=spec,
        workspace_override=workspace_override,
    ).run()


__all__ = [
    "FINAL_WORKSPACE_DIRNAME",
    "PF_SINGLE_ALLOWED_BINS",
    "SINGLE_AGENT_WORKER_ID",
    "SingleAgentConfig",
    "SingleAgentResult",
    "run_single_agent",
]
