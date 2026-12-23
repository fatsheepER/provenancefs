"""Track B Fork Protocol: silent-prefix capture and symmetric Git/PF arm resume.

Implements two complementary interfaces:
1. `--mode silent-prefix --fork-at-tokens <N> [--fork-at-turns <M>]`:
   - Runs a single agent session on a real `libfuse3` FUSE mount (`MountedSession`)
     with background `pf-trace` + `ActivityRecorder` capture into `store.sqlite3`.
   - Enforces ZERO `pf` CLI mounted in the container (only `pf-fsop` and `pf-trace`)
     and ZERO `pf_context` leakage in prompts, env vars, or tool results.
   - At the fork checkpoint, freezes the FUSE view, generates/persists the 5-section
     compacted handoff summary, exports the exact workspace tree, checkpoints
     `store.sqlite3` + `cas/`, and writes `manifest.json` into `<checkpoint_dir>`.
2. `--resume-fork <checkpoint_dir> --arm {git,pf}`:
   - Instantiates a byte-identical initial workspace for BOTH Git and PF arms from
     the same `<checkpoint_dir>`.
   - For the PF arm, clones `store.sqlite3` + `cas/` into `<output_dir>/pf-state/`
     so the PF arm can immediately query silently captured prefix history (`activities`,
     `versions`, `events`, `drafts`, `pf status`, `pf check`, `pf impact`).
   - Enforces Operator Sovereignty: integrity/digest drift emits `IntegrityWarning`
     without ever hard-blocking resume.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import inspect
import json
import logging
import os
import posixpath
import re
import shutil
import signal
import sqlite3
import stat
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pf_core.activity import ActivityRecorder, list_activities
from pf_core.cli import PFCliDispatcher
from pf_core.contracts import (
    CONTAINER_BIN_DIR,
    CONTAINER_FSOP_BIN,
    CONTAINER_TRACE_BIN,
    PF_RPC_DIR,
    PF_RPC_SOCK,
    PF_RPC_SOCK_ENV,
    PF_SESSION_ENV,
    PF_SHARED_DIR,
    PF_SHARED_DIR_ENV,
    PF_TRACE_DIR,
    PF_WORKSPACE_ROOT_ENV,
    SHARED_DIRNAME,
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
from pf_core.store import (
    SEED_SCRATCH_DIRNAME,
    SEED_SCRATCH_MANIFEST_FILENAME,
    Store,
    _clone_entry_reflink,
)
from pf_core.trace_stream import new_trace_channel
from pf_core.validation import StatusReport, ValidationRunner, format_status_text
from pf_plugins.harbor.adapter import HarborAdapter, SeedWorkspaceInfo
from pf_plugins.harbor.docker import AgentContainer, MountSpec
from pf_plugins.harbor.results import VerificationResult
from pf_plugins.harbor.spec import DEFAULT_NETWORK_POLICY, VALID_NETWORK_POLICIES, HarborTaskSpec
from pf_runner.compaction import (
    _COMPACTION_SUMMARY_HEADER,
    _WORKSPACE_SNAPSHOT_HEADER,
    COMPACTION_SECTION_TITLES,
    Tier2CompactionResult,
    build_git_workspace_snapshot,
    build_pf_workspace_snapshot,
    compact_tier2,
    truncate_head_tail,
)
from pf_runner.contracts import (
    DEFAULT_COMPACT_TAIL_TOKENS,
    DEFAULT_MAX_TOTAL_TOKENS,
    DEFAULT_RUNNER_NETWORK_POLICY,
    DEFAULT_WALL_TIMEOUT_SEC,
    DOCKER_LABEL_ARM,
    DOCKER_LABEL_RUN_ID,
    DOCKER_LABEL_SESSION_ID,
    PF_STATE_DIRNAME,
    RECOVERY_TAX_FILENAME,
    RUN_STATE_FILENAME,
    SESSION_DB_FILENAME,
    VERIFIER_DIRNAME,
    WORKERS_DIRNAME,
    Arm,
    IntegrityWarning,
    PauseReason,
    RecoveryTaxLedger,
    RunMode,
    RunState,
    RunStatus,
    SummaryMetrics,
    WorkerStateSnapshot,
    WorkerStatus,
    check_network_resume_drift,
    collect_repo_git_metadata,
    load_run_config,
    resolve_runner_network,
    utc_now_iso,
    write_run_config,
)
from pf_runner.git_runtime import (
    GIT_EVENTS_FILENAME,
    GIT_RPC_DIR,
    GIT_RPC_SOCK,
    GIT_SHIM_MARKER,
    GIT_STATE_DIRNAME,
    GitRpcServer,
    _chown_container_paths_best_effort,
    _clean_git_env,
    _configure_relative_worktrees,
    _copy_seed_without_git,
    _run_host_git,
    _worker_git_env,
    inspect_image_default_path,
)
from pf_runner.host_archive import archive, encode, event, summarize_session_usage
from pf_runner.host_loop import (
    DEFAULT_BASH_TIMEOUT_SEC,
    DEFAULT_FSOP_TIMEOUT_SEC,
    DEFAULT_HOST_NATIVE_BIN_DIR,
    SYSTEM,
    ContainerToolWorkspace,
    LocalToolWorkspace,
    run_session,
)
from pf_runner.host_provider import Provider, send
from pf_runner.metrics import write_summary_metrics
from pf_runner.orchestrator import DEFAULT_TASKS_ROOT, resolve_task_dir
from pf_runner.pf_runtime import (
    PFAnnotatedToolWorkspace,
    _chmod_shared_dir_best_effort,
    _chown_root_owned_best_effort,
    _ensure_shared_dir,
    _LockedDispatcher,
    build_trace_skip_prefixes,
    make_container_at_base_runner,
    materialize_pf_trunk,
    select_passthrough_dep_entries,
)
from pf_runner.policy_gen import EFFECTIVE_POLICY_FILENAME, write_effective_policy
from pf_runner.single_prompts import (
    FORK_CONTINUATION_HEADER,
    ORIGINAL_TASK_HEADER,
    build_fork_continuation_handoff,
    build_single_agent_task_prompt,
)
from pf_runner.single_prompts import (
    build_post_fork_system_prompt as _shared_build_post_fork_system_prompt,
)

logger = logging.getLogger(__name__)
_REPO_ROOT = Path(__file__).resolve().parents[1]

FORK_MANIFEST_SCHEMA_VERSION = "pf.fork_manifest.v1"
FORK_MANIFEST_FILENAME = "manifest.json"
FORK_SUMMARY_FILENAME = "compacted_summary.json"
FORK_WORKSPACE_DIRNAME = "workspace"
FORK_PREFIX_SESSION_DB = "prefix_session.sqlite3"
FORK_SESSION_SCRATCH_DIRNAME = "session_scratch"
FORK_PREFIX_RUN_DIRNAME = "_prefix_run"
DEFAULT_PREFIX_SESSION_ID = "prefix_s1"
FORK_WORKER_ID = "w1"
_SNAPSHOT_SECTION_MAX_CHARS = 8_000

# Binaries permitted inside a silent-prefix container: STRICTLY NO `pf` CLI!
SILENT_PREFIX_ALLOWED_BINS: tuple[str, ...] = ("pf-fsop", "pf-trace")
PF_FORK_ALLOWED_BINS: tuple[str, ...] = ("pf", "pf-fsop", "pf-trace")


# ---------------------------------------------------------------------------
# Workspace tree hashing & lossless copy helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class WorkspaceDigest:
    """Deterministic content & structure digest of a workspace directory tree."""

    tree_sha256: str
    file_count: int
    total_bytes: int
    files: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "tree_sha256": self.tree_sha256,
            "file_count": self.file_count,
            "total_bytes": self.total_bytes,
            "files": self.files,
        }


def compute_workspace_digest(
    root: str | Path,
    *,
    ignore_git_metadata: bool = False,
) -> WorkspaceDigest:
    """Compute a deterministic SHA-256 digest over every file and symlink under `root`."""
    base = Path(root).resolve()
    if not base.is_dir():
        raise ValueError(f"Workspace directory does not exist: {base}")

    entries: dict[str, dict[str, Any]] = {}
    total_bytes = 0

    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        dirnames.sort()
        filenames.sort()
        cur = Path(dirpath)
        rel_dir = cur.relative_to(base)

        if ignore_git_metadata and rel_dir == Path("."):
            dirnames[:] = [d for d in dirnames if d != ".git"]
            filenames[:] = [f for f in filenames if f != ".git"]

        # Include symlinks pointing to directories (os.walk puts them in dirnames).
        kept_dirs: list[str] = []
        for dname in dirnames:
            dpath = cur / dname
            if dpath.is_symlink():
                rel = dname if rel_dir == Path(".") else f"{rel_dir.as_posix()}/{dname}"
                target = os.readlink(dpath)
                entries[rel] = {"kind": "symlink", "target": target}
            else:
                kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in filenames:
            fpath = cur / fname
            rel = fname if rel_dir == Path(".") else f"{rel_dir.as_posix()}/{fname}"
            st = os.lstat(fpath)
            if stat.S_ISLNK(st.st_mode):
                entries[rel] = {"kind": "symlink", "target": os.readlink(fpath)}
            elif stat.S_ISREG(st.st_mode):
                h = hashlib.sha256()
                size = 0
                with fpath.open("rb") as fh:
                    while True:
                        chunk = fh.read(65536)
                        if not chunk:
                            break
                        h.update(chunk)
                        size += len(chunk)
                total_bytes += size
                entries[rel] = {
                    "kind": "file",
                    "sha256": h.hexdigest(),
                    "size": size,
                    "exec": bool(st.st_mode & 0o111),
                }

    tree_hasher = hashlib.sha256()
    for rel in sorted(entries):
        rec = entries[rel]
        line = json.dumps({"path": rel, **rec}, sort_keys=True, separators=(",", ":")) + "\n"
        tree_hasher.update(line.encode("utf-8"))

    return WorkspaceDigest(
        tree_sha256=tree_hasher.hexdigest(),
        file_count=len(entries),
        total_bytes=total_bytes,
        files=entries,
    )


def copy_workspace_tree(
    src: str | Path,
    dst: str | Path,
    *,
    preserve_git_metadata: bool = False,
    exclude_top_level_git: bool = False,
) -> None:
    """Losslessly copy a workspace directory tree preserving files, symlinks, and permissions."""
    src_root = Path(src).resolve()
    dst_root = Path(dst).resolve()
    if preserve_git_metadata and dst_root.exists():
        for child in list(dst_root.iterdir()):
            if child.name == ".git":
                continue
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()
    else:
        if dst_root.exists():
            shutil.rmtree(dst_root)
        dst_root.mkdir(parents=True, exist_ok=True)

    skip_git = preserve_git_metadata or exclude_top_level_git
    for dirpath, dirnames, filenames in os.walk(src_root, followlinks=False):
        dirnames.sort()
        filenames.sort()
        cur = Path(dirpath)
        rel_dir = cur.relative_to(src_root)
        if skip_git and rel_dir == Path("."):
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
                os.chmod(dp, stat.S_IMODE(st.st_mode))
                kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in filenames:
            sp = cur / fname
            dp = target_dir / fname
            st = os.lstat(sp)
            if stat.S_ISLNK(st.st_mode):
                if dp.exists() or dp.is_symlink():
                    dp.unlink()
                os.symlink(os.readlink(sp), dp)
            elif stat.S_ISREG(st.st_mode):
                shutil.copyfile(sp, dp)
                os.chmod(dp, stat.S_IMODE(st.st_mode))


def _short_control_sock_path(preferred: Path) -> tuple[Path, Path | None]:
    """Return a Linux AF_UNIX-safe socket path (< 96 bytes), plus optional temp dir to clean up."""
    if len(os.fsencode(str(preferred))) < 96:
        return preferred, None
    sock_dir = Path(tempfile.mkdtemp(prefix="pf-ctl-"))
    os.chmod(sock_dir, 0o700)
    return sock_dir / "ctl.sock", sock_dir
def _checkpoint_sqlite_wal(db_path: Path) -> None:
    """Flush WAL frames cleanly into the main SQLite file before copying."""
    conn = sqlite3.connect(db_path, timeout=30.0)
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()


def _prepare_silent_prefix_bin_dir(target_dir: Path, native_bin_dir: Path) -> list[str]:
    """Populate a host directory containing ONLY `pf-fsop` and `pf-trace` (strictly NO `pf` CLI)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    installed: list[str] = []
    for name in SILENT_PREFIX_ALLOWED_BINS:
        src = native_bin_dir / name
        if not src.is_file():
            raise FileNotFoundError(
                f"Required C11 static binary missing: {src}. Run `make -C native` first."
            )
        dst = target_dir / name
        shutil.copy2(src, dst)
        os.chmod(dst, 0o755)
        installed.append(name)
    # Explicitly guarantee `pf` CLI is NOT present in the mounted bin dir.
    pf_bin = target_dir / "pf"
    if pf_bin.exists():
        pf_bin.unlink()
    return installed


def _prepare_pf_fork_bin_dir(target_dir: Path, native_bin_dir: Path) -> list[str]:
    """Populate container/host bin dir for PF post-fork arm (`pf`, `pf-fsop`, `pf-trace`)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    installed: list[str] = []
    for name in PF_FORK_ALLOWED_BINS:
        src = native_bin_dir / name
        if not src.is_file():
            raise FileNotFoundError(
                f"Required C11 static binary missing: {src}. Run `make -C native` first."
            )
        dst = target_dir / name
        shutil.copy2(src, dst)
        os.chmod(dst, 0o755)
        installed.append(name)
    return installed


def _prepare_git_fork_bin_dir(target_dir: Path, native_bin_dir: Path, *, install_git_shim: bool) -> list[str]:
    """Populate bin dir for Git post-fork arm (`pf-fsop`, `pf-trace`, optional `git` RPC shim; NO `pf`)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    installed: list[str] = []
    for name in SILENT_PREFIX_ALLOWED_BINS:
        src = native_bin_dir / name
        if not src.is_file():
            raise FileNotFoundError(
                f"Required C11 static binary missing: {src}. Run `make -C native` first."
            )
        dst = target_dir / name
        shutil.copy2(src, dst)
        os.chmod(dst, 0o755)
        installed.append(name)

    pf_dst = target_dir / "pf"
    if pf_dst.exists():
        pf_dst.unlink()

    if install_git_shim:
        pf_src = native_bin_dir / "pf"
        if not pf_src.is_file():
            raise FileNotFoundError(
                f"Required C11 static RPC binary missing: {pf_src}. Run `make -C native` first."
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
        installed.append("git")
    else:
        for stale in ("git", ".git-rpc"):
            p = target_dir / stale
            if p.exists():
                p.unlink()
    return installed


def _sanitize_identifier(raw: str, *, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", str(raw or "").strip()).strip("-._")
    if not cleaned or not cleaned[0].isalnum():
        cleaned = f"{fallback}-{cleaned}" if cleaned else fallback
    return cleaned[:128]


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _clone_dir_reflink(src: Path, dst: Path) -> None:
    """Replace `dst` with a reflinked (Btrfs `FICLONE` with copy fallback) clone of directory `src`."""
    if dst.exists() or dst.is_symlink():
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    if src.is_dir():
        _clone_entry_reflink(src, dst, prefer_reflink=True)


def _merge_tree_reflink(src_root: Path, dst_root: Path) -> None:
    """Recursively merge directory `src_root` into `dst_root` using O(1) `FICLONE` without clobbering siblings."""
    if not src_root.is_dir():
        return
    dst_root.mkdir(parents=True, exist_ok=True)
    for dirpath, dirnames, filenames in os.walk(src_root, followlinks=False):
        dirnames.sort()
        filenames.sort()
        cur = Path(dirpath)
        rel_dir = cur.relative_to(src_root)
        target_dir = dst_root if rel_dir == Path(".") else (dst_root / rel_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        kept_dirs: list[str] = []
        for dname in dirnames:
            sp = cur / dname
            dp = target_dir / dname
            if sp.is_symlink():
                _clone_entry_reflink(sp, dp, prefer_reflink=True)
            else:
                dp.mkdir(parents=True, exist_ok=True)
                kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in filenames:
            _clone_entry_reflink(cur / fname, target_dir / fname, prefer_reflink=True)


def _restore_pf_state_from_checkpoint(
    ckpt_dir: Path,
    manifest: ForkManifest,
    pf_state_dir: Path,
    *,
    allow_other: bool = False,
) -> Path:
    """Clone `store.sqlite3`, `cas/`, `shared/`, `seed_scratch/`, and `session_scratch/` into `pf_state_dir`."""
    pf_state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(pf_state_dir, 0o700)
    dst_store_path = pf_state_dir / STORE_DB_FILENAME
    shutil.copy2(ckpt_dir / manifest.store_filename, dst_store_path)

    src_cas = ckpt_dir / "cas"
    dst_cas = pf_state_dir / "cas"
    _clone_dir_reflink(src_cas, dst_cas)

    src_shared = ckpt_dir / SHARED_DIRNAME
    dst_shared = pf_state_dir / SHARED_DIRNAME
    if src_shared.is_dir():
        _clone_dir_reflink(src_shared, dst_shared)
    _ensure_shared_dir(dst_shared, allow_other=allow_other, recursive_allow_other=True)

    src_seed_scratch = ckpt_dir / SEED_SCRATCH_DIRNAME
    if src_seed_scratch.is_dir():
        _clone_dir_reflink(src_seed_scratch, pf_state_dir / SEED_SCRATCH_DIRNAME)
    src_seed_manifest = ckpt_dir / SEED_SCRATCH_MANIFEST_FILENAME
    if src_seed_manifest.is_file():
        shutil.copy2(src_seed_manifest, pf_state_dir / SEED_SCRATCH_MANIFEST_FILENAME)

    src_sess_scratch = ckpt_dir / FORK_SESSION_SCRATCH_DIRNAME
    if src_sess_scratch.is_dir():
        sess_dir = pf_state_dir / "sessions" / manifest.prefix_session_id
        sess_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        _clone_dir_reflink(src_sess_scratch, sess_dir / "scratch")

    return dst_store_path


def _build_pinned_task_context(task_prompt: str | None) -> str | None:
    """Wrap a non-empty task prompt with `[Original Task Requirements]` without doubling the header."""
    cleaned = (task_prompt or "").strip()
    if not cleaned:
        return None
    if cleaned.startswith(ORIGINAL_TASK_HEADER):
        return cleaned
    return f"{ORIGINAL_TASK_HEADER}\n\n{cleaned}"


def build_post_fork_system_prompt(arm: Arm | str, *, base_system: str = SYSTEM) -> str:
    """Build a 100% symmetric single-agent post-fork system prompt (no time/turn pressure copy)."""
    return _shared_build_post_fork_system_prompt(arm, base_system=base_system)


def _extract_existing_summary_body(content: str) -> str:
    """Extract the 5-section summary slice from a prior compacted user message if present."""
    text = content.strip()
    if not text:
        return ""
    if _WORKSPACE_SNAPSHOT_HEADER in text:
        text, _, _ = text.partition(_WORKSPACE_SNAPSHOT_HEADER)
        text = text.strip()
    if _COMPACTION_SUMMARY_HEADER in text:
        _, _, after = text.partition(_COMPACTION_SUMMARY_HEADER)
        return f"{_COMPACTION_SUMMARY_HEADER}\n\n{after.strip()}" if after.strip() else _COMPACTION_SUMMARY_HEADER
    return text


def _is_handoff_slot_message(content: str) -> bool:
    stripped = content.lstrip()
    return (
        _WORKSPACE_SNAPSHOT_HEADER in content
        or _COMPACTION_SUMMARY_HEADER in content
        or stripped.startswith(FORK_CONTINUATION_HEADER)
        or stripped.startswith(ORIGINAL_TASK_HEADER)
    )


def inject_recovery_snapshot_messages(
    initial_messages: Sequence[dict[str, Any]],
    *,
    summary_text: str,
    workspace_snapshot: str,
    system_prompt: str | None = None,
    task_prompt: str | None = None,
) -> list[dict[str, Any]]:
    """Build the post-fork initial message list with byte-identical framing across Git and PF arms.

    Post-fork initial user message structure (100% identical across arms except `[Host Objective Workspace Snapshot]`):
    1. `[Session Continuation Handoff]` (`build_fork_continuation_handoff()`)
    2. `[Original Task Requirements]\\n\\n<manifest.task_prompt>` (when `task_prompt` is non-empty)
    3. `[Compacted Session Handoff Summary]\\n\\n<summary_text>` (preserving exact 5-section summary)
    4. `[Host Objective Workspace Snapshot]\\n\\n<workspace_snapshot>` (PF: `pf status`, Git: `git status -s`)
    5. `*raw_tail` (empty list `[]` when `compact_tail_tokens == 0`).
    """
    msgs = [copy.deepcopy(m) for m in initial_messages]
    if system_prompt is not None:
        if msgs and msgs[0].get("role") == "system":
            msgs[0]["content"] = system_prompt
        else:
            msgs.insert(0, {"role": "system", "content": system_prompt})
    elif not msgs or msgs[0].get("role") != "system":
        msgs.insert(0, {"role": "system", "content": SYSTEM})

    slot_idx: int | None = None
    for idx in range(1, len(msgs)):
        if msgs[idx].get("role") != "user":
            continue
        content = str(msgs[idx].get("content") or "")
        if _is_handoff_slot_message(content):
            slot_idx = idx
            break

    continuation_block = build_fork_continuation_handoff().strip()
    pinned_block = _build_pinned_task_context(task_prompt)

    raw_summary = summary_text.strip()
    if raw_summary:
        if raw_summary.startswith(_COMPACTION_SUMMARY_HEADER):
            summary_body = raw_summary[len(_COMPACTION_SUMMARY_HEADER) :].strip()
            summary_block = (
                f"{_COMPACTION_SUMMARY_HEADER}\n\n{summary_body}" if summary_body else _COMPACTION_SUMMARY_HEADER
            )
        else:
            summary_block = f"{_COMPACTION_SUMMARY_HEADER}\n\n{raw_summary}"
    elif slot_idx is not None:
        extracted = _extract_existing_summary_body(str(msgs[slot_idx].get("content") or ""))
        summary_block = extracted or _COMPACTION_SUMMARY_HEADER
    else:
        summary_block = _COMPACTION_SUMMARY_HEADER

    ws_clean = workspace_snapshot.strip()
    if ws_clean.startswith(_WORKSPACE_SNAPSHOT_HEADER):
        ws_body = ws_clean[len(_WORKSPACE_SNAPSHOT_HEADER) :].strip()
    else:
        ws_body = ws_clean
    snapshot_block = f"{_WORKSPACE_SNAPSHOT_HEADER}\n\n{ws_body}" if ws_body else _WORKSPACE_SNAPSHOT_HEADER

    blocks = [continuation_block]
    if pinned_block:
        blocks.append(pinned_block)
    blocks.append(summary_block)
    blocks.append(snapshot_block)
    handoff_content = "\n\n".join(blocks)

    if slot_idx is not None:
        msgs[slot_idx]["content"] = handoff_content
    else:
        msgs.insert(1, {"role": "user", "content": handoff_content})
    return msgs


def _setup_git_worktree_from_checkpoint(
    ckpt_dir: Path,
    manifest: ForkManifest,
    git_state_dir: Path,
    *,
    worker_id: str = FORK_WORKER_ID,
) -> tuple[Path, Path, Path]:
    """Initialize `bare.git`, `worktrees.git`, and a standard Git worktree matching `<checkpoint_dir>/workspace/`.

    Seeds `bare.git` `main` from publication #1 of `<checkpoint_dir>/store.sqlite3` when available
    (so `git status -s` and `git diff` symmetrically reflect all edits made during the silent prefix),
    falling back cleanly to `<checkpoint_dir>/workspace/` if the checkpoint store is unavailable.
    Overlays `<checkpoint_dir>/workspace/` onto the worktree preserving `.git` so workspace files
    remain byte-for-byte identical to the PF arm (`fork_checkpoint_sha256`).
    """
    git_state_dir.mkdir(parents=True, exist_ok=True)
    bare_repo_dir = git_state_dir / "bare.git"
    worktrees_repo_dir = git_state_dir / "worktrees.git"
    worktrees_root = git_state_dir / "worktrees"
    worktrees_root.mkdir(parents=True, exist_ok=True)
    wt_dir = worktrees_root / worker_id
    ckpt_ws = ckpt_dir / FORK_WORKSPACE_DIRNAME

    if not bare_repo_dir.exists():
        _run_host_git(
            ["init", "--quiet", "--bare", "--initial-branch=main", str(bare_repo_dir)],
            cwd=git_state_dir,
        )
        with tempfile.TemporaryDirectory(prefix="pf-fork-git-seed-", dir=git_state_dir) as tmp:
            tmp_dir = Path(tmp)
            seed_src = ckpt_ws
            store_src = ckpt_dir / manifest.store_filename
            if store_src.is_file():
                pub1_dir = tmp_dir / "_pub1_seed"
                try:
                    materialize_pf_trunk(store_src, pub1_dir, publication=1)
                    ckpt_seed_scratch = ckpt_dir / SEED_SCRATCH_DIRNAME
                    if ckpt_seed_scratch.is_dir():
                        _merge_tree_reflink(ckpt_seed_scratch, pub1_dir)
                    seed_src = pub1_dir
                except Exception as exc:
                    logger.warning(
                        "Could not materialize publication #1 from %s for Git worktree baseline (%s); "
                        "falling back to checkpoint workspace commit.",
                        store_src,
                        exc,
                    )
            repo_tmp = tmp_dir / "repo"
            repo_tmp.mkdir(parents=True, exist_ok=True)
            _run_host_git(["init", "--quiet", "--initial-branch=main"], cwd=repo_tmp)
            if seed_src.is_dir():
                _copy_seed_without_git(seed_src, repo_tmp)
            _run_host_git(["add", "-A"], cwd=repo_tmp, env=_worker_git_env("seed"))
            _run_host_git(
                ["commit", "--quiet", "--allow-empty", "-m", "track-b baseline"],
                cwd=repo_tmp,
                env=_worker_git_env("seed"),
            )
            _run_host_git(["remote", "add", "origin", str(bare_repo_dir)], cwd=repo_tmp)
            _run_host_git(["push", "--quiet", "-u", "origin", "main"], cwd=repo_tmp, env=_worker_git_env("seed"))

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
        _run_host_git(["symbolic-ref", "HEAD", "refs/heads/_worktree_base"], cwd=worktrees_repo_dir)
        _run_host_git(["branch", "-D", "main"], cwd=worktrees_repo_dir, check=False)
        _run_host_git(["config", "pull.rebase", "false"], cwd=worktrees_repo_dir)
        _run_host_git(["config", "push.default", "upstream"], cwd=worktrees_repo_dir)
        _configure_relative_worktrees(worktrees_repo_dir)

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
            _run_host_git(["worktree", "add", "--quiet", str(wt_dir), branch_name], cwd=worktrees_repo_dir)
        else:
            _run_host_git(
                ["worktree", "add", "--quiet", "-b", branch_name, str(wt_dir), "origin/main"],
                cwd=worktrees_repo_dir,
            )
        _run_host_git(["config", f"branch.{branch_name}.remote", "origin"], cwd=wt_dir)
        _run_host_git(["config", f"branch.{branch_name}.merge", "refs/heads/main"], cwd=wt_dir)
        _run_host_git(["config", "pull.rebase", "false"], cwd=wt_dir)
        _run_host_git(["config", "push.default", "upstream"], cwd=wt_dir)
        if ckpt_ws.is_dir():
            copy_workspace_tree(ckpt_ws, wt_dir, preserve_git_metadata=True)

    return bare_repo_dir, worktrees_repo_dir, wt_dir


def _audit_zero_pf_leakage(
    *,
    bin_dir: Path | None,
    messages: Sequence[dict[str, Any]],
    container_id: str | None = None,
    docker_bin: str = "docker",
) -> dict[str, Any]:
    """Report observed exposure separately from probes that could not establish absence."""
    errors: list[str] = []
    mounted_bins: list[str] = []
    try:
        if bin_dir is None:
            errors.append("missing_bin_dir")
        else:
            mounted_bins = sorted(p.name for p in bin_dir.iterdir())
    except OSError:
        errors.append("unreadable_bin_dir")

    def probe(action: str, *args: str) -> str | None:
        # Never persist raw inspection data, environment values or Docker stderr.
        try:
            result = subprocess.run(
                [docker_bin, action, *args], capture_output=True, text=True, timeout=10.0, check=False
            )
        except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
            errors.append(f"{action}:{type(exc).__name__}")
            return None
        if result.returncode:
            errors.append(f"{action}:exit_{result.returncode}")
            return None
        return (result.stdout or "").strip()

    pf_cli_in_container: bool | None = False
    pf_env_in_container: list[str] | None = []
    if container_id is not None:
        pf_cli_in_container = None
        pf_env_in_container = None
        cli = probe(
            "exec",
            container_id,
            "/bin/sh",
            "-c",
            f"test -x {CONTAINER_BIN_DIR} || exit 1; "
            f"if test -e {CONTAINER_BIN_DIR}/pf || command -v pf >/dev/null 2>&1; "
            "then echo PRESENT; else echo ABSENT; fi",
        )
        if cli in ("PRESENT", "ABSENT"):
            pf_cli_in_container = cli == "PRESENT"
        elif cli is not None:
            errors.append("exec:invalid_response")

        raw = probe("inspect", "--type=container", container_id)
        if raw is not None:
            try:
                info = json.loads(raw)
                if not isinstance(info, list) or len(info) != 1:
                    raise ValueError
                env = info[0]["Config"]["Env"]
                if not isinstance(env, list) or not all(isinstance(e, str) and "=" in e for e in env):
                    raise ValueError
                pf_env_in_container = sorted({e.partition("=")[0] for e in env if e.startswith("PF_")})
            except (ValueError, KeyError, TypeError):
                errors.append("inspect:invalid_response")

    pf_context_refs = sum(
        1 for msg in messages if isinstance(msg.get("content"), str) and "pf_context" in msg["content"]
    )
    leaked = bool("pf" in mounted_bins or pf_cli_in_container or pf_env_in_container or pf_context_refs)
    status = "leaked" if leaked else "unverified" if errors else "passed"
    return {
        "status": status,
        "passed": status == "passed",
        "zero_pf_leakage_verified": status == "passed",
        "probe_errors": errors,
        "mounted_binaries": mounted_bins,
        "pf_cli_in_bin": "pf" in mounted_bins,
        "pf_cli_in_container": pf_cli_in_container,
        "pf_env_in_container": pf_env_in_container,
        "pf_context_references": pf_context_refs,
    }


def _record_prefix_audit(session_dir: Path, audit: dict[str, Any]) -> dict[str, Any]:
    """A clean replacement container cannot certify an earlier prefix segment."""
    with archive(session_dir) as db, db:
        event(db, "prefix_leakage_audit", audit)
        for (detail,) in db.execute("SELECT detail FROM events WHERE kind='prefix_leakage_audit' ORDER BY id"):
            segment = json.loads(detail)
            if segment.get("status") == "leaked":
                return segment
            if segment.get("zero_pf_leakage_verified") is not True:
                audit = segment
    return audit


# ---------------------------------------------------------------------------
# Checkpoint Manifest & Summary dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ForkManifest:
    """Serialized manifest saved at `<checkpoint_dir>/manifest.json`."""

    checkpoint_id: str
    created_at: str
    mode: str
    prefix_session_id: str
    fork_at_tokens: int | None
    fork_at_turns: int | None
    actual_turns: int
    actual_total_tokens: int
    compaction_tokens: int
    workspace_tree_sha256: str
    workspace_file_count: int
    workspace_total_bytes: int
    store_filename: str
    summary_filename: str
    prefix_session_db: str
    provider_identity: dict[str, Any]
    zero_pf_leakage: dict[str, Any]
    git_commit_short: str | None = None
    task_slug: str | None = None
    task_dir: str | None = None
    docker_image: str | None = None
    container_workdir: str = "/workspace"
    effective_policy_filename: str | None = None
    task_prompt: str | None = None
    completed_before_fork: bool = False
    stop_reason: str = "fork_checkpoint"
    schema_version: str = FORK_MANIFEST_SCHEMA_VERSION

    @property
    def zero_pf_leakage_verified(self) -> bool:
        audit = self.zero_pf_leakage
        return (
            audit.get("zero_pf_leakage_verified") is True
            and audit.get("passed", True) is True
            and audit.get("status", "passed") == "passed"
            and not audit.get("probe_errors")
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "checkpoint_id": self.checkpoint_id,
            "created_at": self.created_at,
            "mode": self.mode,
            "prefix_session_id": self.prefix_session_id,
            "fork_at_tokens": self.fork_at_tokens,
            "fork_at_turns": self.fork_at_turns,
            "actual_turns": self.actual_turns,
            "actual_total_tokens": self.actual_total_tokens,
            "compaction_tokens": self.compaction_tokens,
            "workspace_tree_sha256": self.workspace_tree_sha256,
            "workspace_file_count": self.workspace_file_count,
            "workspace_total_bytes": self.workspace_total_bytes,
            "store_filename": self.store_filename,
            "summary_filename": self.summary_filename,
            "prefix_session_db": self.prefix_session_db,
            "provider_identity": self.provider_identity,
            "zero_pf_leakage": self.zero_pf_leakage,
            "git_commit_short": self.git_commit_short,
            "task_slug": self.task_slug,
            "task_dir": self.task_dir,
            "docker_image": self.docker_image,
            "container_workdir": self.container_workdir,
            "effective_policy_filename": self.effective_policy_filename,
            "task_prompt": self.task_prompt,
            "completed_before_fork": self.completed_before_fork,
            "stop_reason": self.stop_reason,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ForkManifest:
        return cls(
            schema_version=str(data.get("schema_version", FORK_MANIFEST_SCHEMA_VERSION)),
            checkpoint_id=str(data["checkpoint_id"]),
            created_at=str(data["created_at"]),
            mode=str(data.get("mode", str(RunMode.SILENT_PREFIX))),
            prefix_session_id=str(data["prefix_session_id"]),
            fork_at_tokens=int(data["fork_at_tokens"]) if data.get("fork_at_tokens") is not None else None,
            fork_at_turns=int(data["fork_at_turns"]) if data.get("fork_at_turns") is not None else None,
            actual_turns=int(data.get("actual_turns", 0)),
            actual_total_tokens=int(data.get("actual_total_tokens", 0)),
            compaction_tokens=int(data.get("compaction_tokens", 0)),
            workspace_tree_sha256=str(data["workspace_tree_sha256"]),
            workspace_file_count=int(data.get("workspace_file_count", 0)),
            workspace_total_bytes=int(data.get("workspace_total_bytes", 0)),
            store_filename=str(data.get("store_filename", STORE_DB_FILENAME)),
            summary_filename=str(data.get("summary_filename", FORK_SUMMARY_FILENAME)),
            prefix_session_db=str(data.get("prefix_session_db", FORK_PREFIX_SESSION_DB)),
            provider_identity=dict(data.get("provider_identity") or {}),
            zero_pf_leakage=dict(data.get("zero_pf_leakage") or {}),
            git_commit_short=data.get("git_commit_short"),
            task_slug=data.get("task_slug"),
            task_dir=data.get("task_dir"),
            docker_image=data.get("docker_image"),
            container_workdir=str(data.get("container_workdir") or "/workspace"),
            effective_policy_filename=data.get("effective_policy_filename"),
            task_prompt=data.get("task_prompt"),
            completed_before_fork=bool(data.get("completed_before_fork", False)),
            stop_reason=str(data.get("stop_reason") or "fork_checkpoint"),
        )


@dataclass(frozen=True, slots=True)
class SilentPrefixResult:
    """Result of executing `--mode silent-prefix` and freezing a Track B checkpoint."""

    checkpoint_dir: Path
    manifest: ForkManifest
    summary_text: str
    sections: dict[str, str]
    workspace_digest: WorkspaceDigest
    prefix_state: dict[str, Any]
    activities_captured: int
    events_captured: int


# ---------------------------------------------------------------------------
# Phase 1: `--mode silent-prefix` checkpoint driver
# ---------------------------------------------------------------------------


def _load_run_state_dict(run_dir: Path) -> dict[str, Any]:
    rs_path = Path(run_dir) / RUN_STATE_FILENAME
    if not rs_path.is_file():
        return {}
    try:
        parsed = json.loads(rs_path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except (OSError, ValueError):
        return {}


def _read_session_task_prompt(session_dir: Path) -> str | None:
    db_path = session_dir / SESSION_DB_FILENAME
    if not db_path.is_file():
        return None
    try:
        conn = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)
        try:
            row = conn.execute("SELECT state FROM checkpoint WHERE id=1").fetchone()
        finally:
            conn.close()
        if not row:
            return None
        state = json.loads(row[0])
        tasks = state.get("tasks")
        if isinstance(tasks, list) and tasks:
            first = str(tasks[0] or "").strip()
            if first:
                return first
        pinned = state.get("pinned_task_context")
        if isinstance(pinned, str) and pinned.strip():
            cleaned = pinned.strip()
            if cleaned.startswith(ORIGINAL_TASK_HEADER):
                cleaned = cleaned[len(ORIGINAL_TASK_HEADER) :].strip()
            return cleaned or None
    except (OSError, ValueError, sqlite3.Error):
        return None
    return None


def _chown_root_owned_by_cid_best_effort(
    container_id: str,
    targets: Sequence[str],
    *,
    runs_as_root: bool,
    docker_bin: str = "docker",
    timeout_sec: float = 5.0,
) -> bool:
    """Incrementally reclaim root-owned files under `targets` in a plain Docker container by ID."""
    if not runs_as_root or not targets:
        return False
    eff_uid = os.getuid()
    eff_gid = os.getgid()
    if eff_uid == 0:
        return False
    clean_targets = list(
        dict.fromkeys(
            posixpath.normpath(p)
            for p in targets
            if p and posixpath.normpath(p) not in ("/", ".")
        )
    )
    if not clean_targets:
        return False
    owner = f"{eff_uid}:{eff_gid}"
    try:
        proc = subprocess.run(
            [docker_bin, "exec", "--user", "0:0", container_id, "find", *clean_targets, "-uid", "0", "-exec", "chown", "-h", owner, "{}", "+"],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode == 0:
            return True
    except (OSError, subprocess.SubprocessError):
        return False
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        fb = subprocess.run(
            [docker_bin, "exec", "--user", "0:0", container_id, "chown", "-Rh", owner, *clean_targets],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        return fb.returncode == 0
    return False


def _resolve_silent_prefix_stop_reason(prefix_state: dict[str, Any]) -> tuple[str, bool]:
    """Derive `(stop_reason, completed_before_fork)` from `run_session` state."""
    pause = prefix_state.get("pause")
    phase = prefix_state.get("phase")
    if pause == "fork_checkpoint":
        return "fork_checkpoint", False
    if phase == "complete":
        return "completed_before_fork", True
    if pause:
        return str(pause), False
    return "paused", False


def _resolve_silent_prefix_pause_status(
    stop_reason: str,
) -> tuple[RunStatus, PauseReason | None, WorkerStatus]:
    if stop_reason in ("fork_checkpoint", "completed_before_fork"):
        return RunStatus.COMPLETED, None, WorkerStatus.DONE
    if stop_reason == str(PauseReason.USAGE_LIMIT):
        return RunStatus.HOLD, PauseReason.USAGE_LIMIT, WorkerStatus.HOLD
    try:
        pr = PauseReason(stop_reason)
    except ValueError:
        pr = PauseReason.OPERATOR_STOP
    return RunStatus.PAUSED, pr, WorkerStatus.HOLD


def _callable_accepts_kwarg(fn: Any, kwarg: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == kwarg and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _start_silent_prefix_container(
    *,
    image: str,
    mountpoint: Path,
    bin_dir: Path,
    trace_dir: Path,
    workdir: str,
    run_id: str,
    session_id: str,
    user: str | None = None,
    allow_internet: bool = False,
    workspace_bind_propagation: str | None = None,
    extra_mounts: Sequence[MountSpec] = (),
) -> str:
    """Start an isolated Docker container for silent-prefix execution (ZERO `pf` CLI, ZERO `PF_*` env)."""
    cname = f"tb4-r2-prefix-{uuid.uuid4().hex[:10]}"
    ws_mount_opt = f"rw,{workspace_bind_propagation}" if workspace_bind_propagation else "rw"
    cmd = [
        "docker",
        "run",
        "-d",
        "--name",
        cname,
        "--cap-add=SYS_PTRACE",
        "--security-opt",
        "seccomp=unconfined",
        "--label",
        f"{DOCKER_LABEL_RUN_ID}={run_id}",
        "--label",
        f"{DOCKER_LABEL_ARM}=silent-prefix",
        "--label",
        f"{DOCKER_LABEL_SESSION_ID}={session_id}",
        "-v",
        f"{mountpoint}:{workdir}:{ws_mount_opt}",
        "-v",
        f"{bin_dir}:{CONTAINER_BIN_DIR}:ro",
        "-v",
        f"{trace_dir}:{PF_TRACE_DIR}:ro",
        "-w",
        workdir,
    ]
    if not allow_internet:
        cmd.extend(["--network", "none"])
    for mount in extra_mounts:
        mode = "ro" if mount.read_only else "rw"
        cmd.extend(["-v", f"{mount.source}:{mount.target}:{mode}"])
    if user is not None:
        cmd.extend(["--user", user])
    cmd.extend([image, "/bin/sh", "-c", "trap 'exit 0' TERM INT; while true; do sleep 1; done"])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60.0, check=False)
    if proc.returncode != 0:
        _remove_container(cname)
        err = (proc.stderr or proc.stdout).strip()
        hint = (
            " (Note: Docker bind-mounting a FUSE mount requires 'user_allow_other' in /etc/fuse.conf)"
            if ("permission denied" in err.lower() or "stat" in err.lower())
            else ""
        )
        raise RuntimeError(f"Failed to start silent-prefix container (rc={proc.returncode}): {err}{hint}")
    return proc.stdout.strip() or cname


def _remove_container(container_ref: str) -> None:
    subprocess.run(
        ["docker", "rm", "-f", container_ref],
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )


def _fork_container_name(arm_label: str, run_id: str, suffix: str) -> str:
    raw = f"tb4-r2-{arm_label}-{run_id.lower()}-{suffix}-{os.getpid()}"
    cleaned = "".join(ch if (ch.isalnum() or ch in "._-") else "-" for ch in raw)
    return cleaned[:63].strip("-")


def run_silent_prefix(
    *,
    source_dir: str | Path | None = None,
    checkpoint_dir: str | Path,
    provider: Provider,
    task: str | None = None,
    task_dir: str | Path | None = None,
    tasks_root: str | Path = DEFAULT_TASKS_ROOT,
    adapter: HarborAdapter | None = None,
    fork_at_tokens: int | None = None,
    fork_at_turns: int | None = None,
    session_id: str = DEFAULT_PREFIX_SESSION_ID,
    system: str = SYSTEM,
    transport: Callable[..., dict[str, Any]] = send,
    wait: Callable[[float], None] = time.sleep,
    docker_image: str | None = None,
    container_workdir: str = "/workspace",
    container_user: str | None = None,
    native_bin_dir: str | Path = DEFAULT_HOST_NATIVE_BIN_DIR,
    compact_threshold_tokens: int | None = None,
    compact_tail_tokens: int = DEFAULT_COMPACT_TAIL_TOKENS,
    wall_timeout_sec: float | None = None,
    git_commit_short: str | None = None,
    run_id: str | None = None,
    allow_other: bool | None = None,
    network_policy: str = DEFAULT_RUNNER_NETWORK_POLICY,
    allow_internet: bool | None = None,
    host_user_fallback: bool | None = None,
    host_task_policy_path: str | Path | None = None,
    rebuild_image: bool = False,
    run_dir: str | Path | None = None,
    resume: bool = False,
    acknowledge_uncertain: bool = False,
) -> SilentPrefixResult:
    """Execute Track B silent-prefix capture and freeze a symmetric checkpoint.

    Supports both direct `--source-dir` workspaces and Harbor tasks (`task_dir` / `--task <slug>`),
    plus real-time `run_config.json`/`run_state.json` observability and `--resume`:
    - Persists live runtime state under `<checkpoint_dir>/_prefix_run/` (or explicit `run_dir`)
      and `<checkpoint_dir>/workers/w1/session.sqlite3`, keeping `<checkpoint_dir>/workspace/`
      and `manifest.json` pure.
    - Mounts a real `libfuse3` session via `Store` + `MountedSession`, with WP-4 kernel
      passthrough mounts + `pf-trace --skip-prefix` when `seed_scratch` entries exist.
    - Mounts ZERO `pf` CLI and ZERO `PF_*` env vars in the silent-prefix container and leaks
      ZERO `pf_context`.
    - Pins `[Original Task Requirements]` across Tier-2 compactions so the original task is never lost.
    - On pause/timeout/SIGINT/SIGTERM, preserves `_prefix_run/` and `workers/w1/session.sqlite3`
      so `resume=True` continues cleanly toward `fork_at_turns` / `fork_at_tokens`.
    """
    ckpt_dir = Path(checkpoint_dir).resolve()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    native_bins = Path(native_bin_dir).resolve()
    user_policy = Path(host_task_policy_path).expanduser().resolve() if host_task_policy_path else None

    saved_cfg: dict[str, Any] = load_run_config(ckpt_dir) or {} if resume else {}
    saved_rs: dict[str, Any] = _load_run_state_dict(ckpt_dir) if resume else {}
    warnings: list[IntegrityWarning] = []

    if fork_at_tokens is None and fork_at_turns is None and resume:
        if saved_cfg.get("fork_at_tokens") is not None:
            fork_at_tokens = int(saved_cfg["fork_at_tokens"])
        if saved_cfg.get("fork_at_turns") is not None:
            fork_at_turns = int(saved_cfg["fork_at_turns"])

    if fork_at_tokens is None and fork_at_turns is None:
        raise ValueError("Specify at least one of fork_at_tokens or fork_at_turns")
    if fork_at_tokens is not None and fork_at_tokens <= 0:
        raise ValueError(f"fork_at_tokens must be > 0: {fork_at_tokens!r}")
    if fork_at_turns is not None and fork_at_turns <= 0:
        raise ValueError(f"fork_at_turns must be > 0: {fork_at_turns!r}")

    effective_task_dir_arg: str | Path | None = task_dir
    if resume and effective_task_dir_arg is None and saved_cfg.get("task_dir"):
        effective_task_dir_arg = str(saved_cfg["task_dir"])
    effective_source_dir_arg: str | Path | None = source_dir
    if resume and effective_source_dir_arg is None and effective_task_dir_arg is None and saved_cfg.get("source_dir"):
        effective_source_dir_arg = str(saved_cfg["source_dir"])

    work_root = Path(run_dir).resolve() if run_dir is not None else (ckpt_dir / FORK_PREFIX_RUN_DIRNAME)
    pf_state_dir = work_root / PF_STATE_DIRNAME
    store_db_path = pf_state_dir / STORE_DB_FILENAME
    session_dir = ckpt_dir / WORKERS_DIRNAME / FORK_WORKER_ID
    session_db_path = session_dir / SESSION_DB_FILENAME

    if not resume and effective_source_dir_arg is None and effective_task_dir_arg is None:
        raise ValueError("Specify at least one of source_dir or task_dir")
    if resume and not store_db_path.is_file() and effective_source_dir_arg is None and effective_task_dir_arg is None:
        raise ValueError("Cannot resume silent-prefix without existing _prefix_run/pf-state/store.sqlite3 or source_dir/task_dir")

    if not resume:
        if work_root.exists():
            shutil.rmtree(work_root, ignore_errors=True)
        if session_dir.exists():
            shutil.rmtree(session_dir, ignore_errors=True)

    work_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(work_root, 0o700)
    pf_state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(pf_state_dir, 0o700)
    mounts_dir = pf_state_dir / "mounts"
    mounts_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(mounts_dir, 0o700)
    mountpoint = mounts_dir / FORK_WORKER_ID
    ensure_private_mount_parent(mountpoint)
    mountpoint.mkdir(mode=0o755, parents=True, exist_ok=True)
    session_dir.mkdir(parents=True, exist_ok=True)
    trace_dir = work_root / "pf-trace"
    prefix_bin_dir = work_root / "prefix-bin"
    _prepare_silent_prefix_bin_dir(prefix_bin_dir, native_bins)

    repo_commit_short, git_dirty = collect_repo_git_metadata(_REPO_ROOT)
    effective_commit = git_commit_short or repo_commit_short
    effective_run_id = _sanitize_identifier(
        run_id
        or (str(saved_rs.get("run_id")) if saved_rs.get("run_id") else None)
        or (str(saved_cfg.get("run_id")) if saved_cfg.get("run_id") else None)
        or f"silent-prefix-{uuid.uuid4().hex[:8]}",
        fallback="silent-prefix",
    )
    started_at = str(saved_rs.get("started_at") or "") or utc_now_iso()

    if resume:
        saved_commit = saved_cfg.get("git_commit_short") or saved_rs.get("git_commit_short")
        if saved_commit and effective_commit and str(saved_commit) != str(effective_commit):
            warn = IntegrityWarning(
                code="resume_git_commit_drift",
                message="Resuming silent-prefix on a different git commit; continuing under operator sovereignty.",
                expected=str(saved_commit),
                actual=str(effective_commit),
            )
            logger.warning("[%s] %s", warn.code, warn.message)
            warnings.append(warn)
        saved_model = saved_cfg.get("model") or saved_rs.get("model")
        saved_prov = saved_cfg.get("provider") or saved_rs.get("provider")
        if (saved_model and str(saved_model) != provider.model) or (
            saved_prov and str(saved_prov) != provider.provider
        ):
            warn = IntegrityWarning(
                code="resume_provider_drift",
                message="Resuming silent-prefix with a different provider/model; continuing under operator sovereignty.",
                expected=f"{saved_prov}/{saved_model}",
                actual=f"{provider.provider}/{provider.model}",
            )
            logger.warning("[%s] %s", warn.code, warn.message)
            warnings.append(warn)

    harbor_ctr: AgentContainer | None = None
    container_id: str | None = None
    container_name_recorded: str | None = None
    mounted: MountedSession | None = None
    store: Store | None = None
    ctl_sock_tmp_dir: Path | None = None
    leakage_audit: dict[str, Any] = {}
    runs_as_root = False
    effective_allow_other = False
    fuse_uid: int | None = None
    passthrough_targets: tuple[str, ...] = ()
    docker_bin_for_teardown = "docker"
    task_slug = _sanitize_identifier(
        str(saved_rs.get("task_slug") or saved_cfg.get("task_slug") or "track-b-prefix"),
        fallback="track-b-prefix",
    )
    wall_timeout_int = max(1, int(wall_timeout_sec)) if wall_timeout_sec is not None else DEFAULT_WALL_TIMEOUT_SEC
    last_turns = 0
    last_total_tokens = 0

    def _write_prefix_run_state(
        status: RunStatus,
        *,
        worker_status: WorkerStatus,
        pause_reason: PauseReason | None = None,
        turns: int | None = None,
        total_tokens: int | None = None,
        ended_at: str | None = None,
    ) -> RunState:
        nonlocal last_turns, last_total_tokens
        if turns is not None:
            last_turns = int(turns)
        if total_tokens is not None:
            last_total_tokens = int(total_tokens)
        rs = RunState(
            run_id=effective_run_id,
            task_slug=task_slug,
            arm=Arm.PF,
            mode=RunMode.SILENT_PREFIX,
            status=status,
            workers_count=1,
            model=provider.model,
            provider=provider.provider,
            git_commit_short=effective_commit,
            wall_timeout_sec=wall_timeout_int,
            max_total_tokens=DEFAULT_MAX_TOTAL_TOKENS,
            pause_reason=pause_reason,
            started_at=started_at,
            updated_at=utc_now_iso(),
            ended_at=ended_at,
            workers=(
                WorkerStateSnapshot(
                    worker_id=FORK_WORKER_ID,
                    session_id=session_id,
                    status=worker_status,
                    container_name=container_name_recorded,
                    pause_reason=pause_reason,
                    turns=last_turns,
                    total_tokens=last_total_tokens,
                ),
            ),
            warnings=tuple(warnings),
        )
        _atomic_write_text(ckpt_dir / RUN_STATE_FILENAME, rs.to_json())
        return rs

    stop_event = threading.Event()
    signal_stop_reason: list[str] = []
    in_main = threading.current_thread() is threading.main_thread()
    prev_int = signal.getsignal(signal.SIGINT) if in_main else None
    prev_term = signal.getsignal(signal.SIGTERM) if in_main else None

    def _on_signal(_signum: int, _frame: Any) -> None:
        if not signal_stop_reason:
            signal_stop_reason.append(str(PauseReason.OPERATOR_STOP))
        stop_event.set()

    if in_main:
        signal.signal(signal.SIGINT, _on_signal)
        signal.signal(signal.SIGTERM, _on_signal)

    try:
        spec: HarborTaskSpec | None = None
        harbor: HarborAdapter | None = None
        seed_info: SeedWorkspaceInfo | None = None
        resolved_task_dir: Path | None = None
        active_policy_path: Path | None = user_policy
        effective_image = docker_image or (str(saved_cfg["docker_image"]) if (resume and saved_cfg.get("docker_image")) else None)
        effective_workdir = container_workdir
        if resume and saved_cfg.get("container_workdir") and container_workdir == "/workspace":
            effective_workdir = str(saved_cfg["container_workdir"])
        effective_task_prompt = task
        reusing_existing_store = resume and store_db_path.is_file()
        src_path: Path | None = None

        if effective_task_dir_arg is not None:
            resolved_task_dir = resolve_task_dir(effective_task_dir_arg, tasks_root=Path(tasks_root))
            harbor = adapter or HarborAdapter()
            docker_bin_for_teardown = harbor.docker_bin
            spec = harbor.load_task(resolved_task_dir)
            task_slug = _sanitize_identifier(spec.slug, fallback="track-b-prefix")
            effective_workdir = spec.workdir
            if not effective_task_prompt:
                effective_task_prompt = build_single_agent_task_prompt(spec)
            if effective_image is None:
                effective_image = harbor.ensure_agent_image(spec, rebuild=rebuild_image)
            if reusing_existing_store:
                runtime_info = harbor.inspect_agent_runtime(effective_image, workdir=spec.workdir)
                ac_mounts = harbor.prepare_anti_cheat_mounts(runtime_info)
                seed_info = SeedWorkspaceInfo(
                    dest_dir=work_root / "seed",
                    image=effective_image,
                    workdir=spec.workdir,
                    runtime_info=runtime_info,
                    extracted_entries=0,
                    skipped_protected_relpaths=(),
                    anti_cheat_mounts=ac_mounts,
                )
                saved_policy = work_root / EFFECTIVE_POLICY_FILENAME
                if active_policy_path is None and saved_policy.is_file():
                    active_policy_path = saved_policy
            elif effective_source_dir_arg is not None:
                src_path = Path(effective_source_dir_arg).resolve(strict=True)
                runtime_info = harbor.inspect_agent_runtime(effective_image, workdir=spec.workdir)
                ac_mounts = harbor.prepare_anti_cheat_mounts(runtime_info)
                seed_info = SeedWorkspaceInfo(
                    dest_dir=src_path,
                    image=effective_image,
                    workdir=spec.workdir,
                    runtime_info=runtime_info,
                    extracted_entries=0,
                    skipped_protected_relpaths=(),
                    anti_cheat_mounts=ac_mounts,
                )
                active_policy_path = write_effective_policy(
                    work_root / EFFECTIVE_POLICY_FILENAME,
                    spec=spec,
                    seed_dir=src_path,
                    user_policy_path=user_policy,
                )
            else:
                seed_extract_dir = work_root / "seed"
                seed_info = harbor.extract_seed_workspace(spec, seed_extract_dir, image=effective_image)
                src_path = seed_info.dest_dir
                active_policy_path = write_effective_policy(
                    work_root / EFFECTIVE_POLICY_FILENAME,
                    spec=spec,
                    seed_dir=src_path,
                    user_policy_path=user_policy,
                )
        else:
            if not reusing_existing_store:
                assert effective_source_dir_arg is not None
                src_path = Path(effective_source_dir_arg).resolve(strict=True)
            if not effective_task_prompt and resume:
                effective_task_prompt = (
                    (str(saved_cfg["task_prompt"]) if saved_cfg.get("task_prompt") else None)
                    or _read_session_task_prompt(session_dir)
                )
            if not effective_task_prompt:
                raise ValueError("task prompt is required when task_dir is not provided")

        use_container = effective_image is not None
        allow_other_avail = is_user_allow_other_enabled()
        if allow_other is not None:
            effective_allow_other = bool(allow_other) and allow_other_avail
        elif host_user_fallback is not None:
            effective_allow_other = allow_other_avail and (not bool(host_user_fallback))
        else:
            effective_allow_other = allow_other_avail if use_container else False

        effective_host_user_fallback = (
            bool(host_user_fallback)
            if host_user_fallback is not None
            else (not effective_allow_other)
        )

        net_cfg = resolve_runner_network(
            spec,
            network_policy=network_policy,
            allow_internet=allow_internet,
            verifier_allow_internet=None,
            include_verifier=False,
        )
        if resume:
            for nw in check_network_resume_drift(saved_cfg, net_cfg):
                logger.warning("[%s] %s", nw.code, nw.message)
                warnings.append(nw)

        # Persist run_config.json and initial run_state.json for swe-watch & --resume.
        write_run_config(
            ckpt_dir,
            {
                "mode": str(RunMode.SILENT_PREFIX),
                "run_id": effective_run_id,
                "task_slug": task_slug,
                "task_dir": str(resolved_task_dir) if resolved_task_dir is not None else None,
                "source_dir": str(Path(effective_source_dir_arg).resolve()) if effective_source_dir_arg is not None else None,
                "arm": str(Arm.PF),
                "workers_count": 1,
                "model": provider.model,
                "provider": provider.provider,
                "endpoint": provider.endpoint,
                "protocol": provider.protocol,
                "reasoning_effort": provider.reasoning_effort,
                "reasoning_summary": provider.reasoning_summary,
                "api_key_env": provider.api_key_env,
                "max_request_seconds": provider.max_request_seconds,
                "compact_threshold_tokens": compact_threshold_tokens,
                "compact_tail_tokens": compact_tail_tokens,
                "wall_timeout_sec": wall_timeout_int,
                "max_total_tokens": DEFAULT_MAX_TOTAL_TOKENS,
                **net_cfg.to_run_config_fields(),
                "host_user_fallback": effective_host_user_fallback,
                "checkpoint_dir": str(ckpt_dir),
                "fork_at_turns": fork_at_turns,
                "fork_at_tokens": fork_at_tokens,
                "docker_image": effective_image,
                "container_workdir": effective_workdir,
                "policy_path": str(user_policy) if user_policy is not None else None,
                "task_prompt": effective_task_prompt,
                "repo_root": str(_REPO_ROOT),
                "git_commit_short": effective_commit,
                "git_dirty": git_dirty,
                "updated_at": utc_now_iso(),
            },
        )
        _write_prefix_run_state(RunStatus.INITIALIZING, worker_status=WorkerStatus.WAITING)

        trace_dir.mkdir(mode=0o777 if (use_container and effective_allow_other) else 0o700, parents=True, exist_ok=True)
        trace_channel = new_trace_channel(trace_dir)

        # 1. Seed or resume PF store (Seed Tier 3 reflink + frozen effective_policy.toml when Harbor task is used).
        if reusing_existing_store:
            store = Store(store_db_path, host_task_policy=active_policy_path)
            try:
                store.session(session_id)
            except Exception:
                store.dispatch(session_id, worker_id="prefix")
        else:
            if resume:
                warn = IntegrityWarning(
                    code="prefix_resume_state_missing",
                    message="Resuming silent-prefix without existing _prefix_run/pf-state/store.sqlite3; initializing fresh store.",
                    expected=str(store_db_path),
                    actual="missing",
                )
                logger.warning("[%s] %s", warn.code, warn.message)
                warnings.append(warn)
            assert src_path is not None
            origin_label = f"tb4:{spec.slug}" if spec is not None else "track-b-seed"
            store = Store.initialize(
                store_db_path,
                src_path,
                origin=origin_label,
                host_task_policy=active_policy_path,
            )
            store.dispatch(session_id, worker_id="prefix")

        shared_dir = pf_state_dir / SHARED_DIRNAME
        _ensure_shared_dir(
            shared_dir,
            allow_other=False,
            recursive_allow_other=False,
        )

        # WP-4: Compute seed_scratch passthrough dep mounts & pf-trace --skip-prefix list.
        seed_scratch_entries = store.seed_scratch_entries()
        trace_skip_prefixes: tuple[str, ...] = (
            build_trace_skip_prefixes(effective_workdir, seed_scratch_entries) if use_container else ()
        )
        passthrough_mounts: list[MountSpec] = []
        passthrough_target_list: list[str] = []
        if use_container and effective_allow_other and seed_scratch_entries:
            scratch_root = store.session_scratch_dir(session_id)
            for rel, host_src in select_passthrough_dep_entries(seed_scratch_entries, scratch_root):
                target = posixpath.join(effective_workdir, rel)
                passthrough_mounts.append(MountSpec(source=str(host_src), target=target, read_only=False))
                passthrough_target_list.append(target)
        passthrough_targets = tuple(passthrough_target_list)

        # Determine FUSE UID/GID and container runtime USER.
        if use_container and effective_allow_other and seed_info is not None and container_user is None:
            fuse_uid = seed_info.runtime_info.uid
            fuse_gid = seed_info.runtime_info.gid
            effective_container_user: str | None = None
            effective_home: str | None = None
        elif use_container and container_user is not None:
            fuse_uid = os.getuid()
            fuse_gid = os.getgid()
            effective_container_user = container_user
            effective_home = None
        elif use_container and not effective_allow_other:
            fuse_uid = os.getuid()
            fuse_gid = os.getgid()
            effective_container_user = f"{fuse_uid}:{fuse_gid}"
            effective_home = "/tmp"
        else:
            fuse_uid = os.getuid()
            fuse_gid = os.getgid()
            effective_container_user = container_user
            effective_home = None
        runs_as_root = use_container and effective_container_user is None and (fuse_uid == 0 or seed_info is None)

        # 2. Prepare real libfuse3 session (using AF_UNIX-safe short control socket path; ZERO PF_SHARED_DIR mount).
        ctl_sock, ctl_sock_tmp_dir = _short_control_sock_path(
            pf_state_dir / "sessions" / session_id / "mount-ctl.sock"
        )
        mounted = MountedSession(
            store_db_path,
            session_id,
            mountpoint,
            uid=fuse_uid,
            gid=fuse_gid,
            allow_other=effective_allow_other,
            fallback_to_private=True,
            host_task_policy_path=active_policy_path,
            control_sock=ctl_sock,
            shared_target_prefix=None,
        )

        # Neutral, PF-free objective snapshot callback for silent-prefix compaction.
        def _neutral_snapshot() -> str:
            files = sorted(
                p.relative_to(mountpoint).as_posix()
                for p in mountpoint.rglob("*")
                if p.is_file() or p.is_symlink()
            )
            listing = "\n".join(files[:200]) if files else "(empty workspace)"
            return f"[Silent Prefix Workspace Files ({len(files)})]\n{listing}"

        # 3. Start FUSE mount + workspace backend (respecting rslave ordering when allow_other is disabled).
        if spec is not None and harbor is not None and effective_image is not None:
            ac_mounts = seed_info.anti_cheat_mounts if seed_info is not None else ()
            image_path = inspect_image_default_path(effective_image, docker_bin=harbor.docker_bin)
            prefix_extra_mounts = (
                MountSpec(source=str(prefix_bin_dir), target=CONTAINER_BIN_DIR, read_only=True),
                MountSpec(source=str(trace_channel), target=PF_TRACE_DIR, read_only=True),
            )
            prefix_extra_env: dict[str, str] = {
                "PATH": f"{CONTAINER_BIN_DIR}:{image_path}",
            }
            if effective_home is not None:
                prefix_extra_env["HOME"] = effective_home
            cname = _fork_container_name("prefix", effective_run_id, spec.slug)
            container_name_recorded = cname
            if effective_allow_other:
                mounted.start()
                prefix_ctr_kwargs: dict[str, Any] = {
                    "container_name": cname,
                    "allow_internet": net_cfg.agent_allow_internet,
                    "host_user_fallback": False,
                    "user_override": container_user,
                    "run_id": effective_run_id,
                    "arm": "silent-prefix",
                    "session_id": session_id,
                    "extra_mounts": prefix_extra_mounts + tuple(passthrough_mounts),
                    "extra_env": prefix_extra_env,
                    "protect_anti_cheat": bool(ac_mounts),
                    "image": effective_image,
                    "runtime_info": seed_info.runtime_info if seed_info is not None else None,
                    "cap_add": ("SYS_PTRACE",),
                    "security_opt": ("seccomp=unconfined",),
                }
                if _callable_accepts_kwarg(harbor.start_agent_container, "network_policy"):
                    prefix_ctr_kwargs["network_policy"] = net_cfg.network_policy
                harbor_ctr = harbor.start_agent_container(
                    spec,
                    mountpoint,
                    **prefix_ctr_kwargs,
                )
            else:
                prefix_ctr_kwargs = {
                    "container_name": cname,
                    "allow_internet": net_cfg.agent_allow_internet,
                    "host_user_fallback": effective_host_user_fallback,
                    "user_override": container_user,
                    "run_id": effective_run_id,
                    "arm": "silent-prefix",
                    "session_id": session_id,
                    "extra_mounts": prefix_extra_mounts,
                    "extra_env": prefix_extra_env,
                    "protect_anti_cheat": bool(ac_mounts),
                    "image": effective_image,
                    "runtime_info": seed_info.runtime_info if seed_info is not None else None,
                    "cap_add": ("SYS_PTRACE",),
                    "security_opt": ("seccomp=unconfined",),
                    "workspace_bind_propagation": "rslave",
                }
                if _callable_accepts_kwarg(harbor.start_agent_container, "network_policy"):
                    prefix_ctr_kwargs["network_policy"] = net_cfg.network_policy
                harbor_ctr = harbor.start_agent_container(
                    spec,
                    mountpoint,
                    **prefix_ctr_kwargs,
                )
                mounted.start()
            assert harbor_ctr.container_id is not None
            container_id = harbor_ctr.container_id
            recorder = ActivityRecorder(store, session_id, boundary=mounted)
            workspace: Any = ContainerToolWorkspace(
                container_id,
                workdir=effective_workdir,
                user=effective_container_user,
                home=effective_home,
                fsop_bin=CONTAINER_FSOP_BIN,
                trace_bin=CONTAINER_TRACE_BIN,
                trace_enabled=True,
                host_trace_dir=trace_dir,
                container_trace_dir=PF_TRACE_DIR,
                trace_channel=trace_channel,
                trace_skip_prefixes=trace_skip_prefixes,
                activity_recorder=recorder,
                boundary=mounted,
                snapshot_callback=_neutral_snapshot,
                expose_act_id=False,
                allowed_bind_mounts=tuple(m.target for m in ac_mounts),
            )
        elif effective_image is not None:
            if effective_allow_other:
                mounted.start()
                container_id = _start_silent_prefix_container(
                    image=effective_image,
                    mountpoint=mountpoint,
                    bin_dir=prefix_bin_dir,
                    trace_dir=trace_channel,
                    workdir=effective_workdir,
                    run_id=effective_run_id,
                    session_id=session_id,
                    user=effective_container_user,
                    allow_internet=net_cfg.agent_allow_internet,
                    extra_mounts=tuple(passthrough_mounts),
                )
            else:
                container_id = _start_silent_prefix_container(
                    image=effective_image,
                    mountpoint=mountpoint,
                    bin_dir=prefix_bin_dir,
                    trace_dir=trace_channel,
                    workdir=effective_workdir,
                    run_id=effective_run_id,
                    session_id=session_id,
                    user=effective_container_user,
                    allow_internet=net_cfg.agent_allow_internet,
                    workspace_bind_propagation="rslave",
                )
                mounted.start()
            container_name_recorded = container_id
            recorder = ActivityRecorder(store, session_id, boundary=mounted)
            workspace = ContainerToolWorkspace(
                container_id,
                workdir=effective_workdir,
                user=effective_container_user,
                home=effective_home,
                trace_enabled=True,
                host_trace_dir=trace_dir,
                container_trace_dir=PF_TRACE_DIR,
                trace_channel=trace_channel,
                trace_skip_prefixes=trace_skip_prefixes,
                activity_recorder=recorder,
                boundary=mounted,
                snapshot_callback=_neutral_snapshot,
                expose_act_id=False,
            )
        else:
            mounted.start()
            recorder = ActivityRecorder(store, session_id, boundary=mounted)
            workspace = LocalToolWorkspace(
                mountpoint,
                fsop_bin=prefix_bin_dir / "pf-fsop",
                trace_bin=prefix_bin_dir / "pf-trace",
                trace_enabled=True,
                trace_dir=trace_dir,
                activity_recorder=recorder,
                boundary=mounted,
                snapshot_callback=_neutral_snapshot,
                expose_act_id=False,
            )

        pinned_task_context = _build_pinned_task_context(effective_task_prompt)

        def _on_prefix_progress(turns: int, total_tokens: int) -> None:
            _write_prefix_run_state(
                RunStatus.RUNNING,
                worker_status=WorkerStatus.RUNNING,
                turns=turns,
                total_tokens=total_tokens,
            )

        _write_prefix_run_state(RunStatus.RUNNING, worker_status=WorkerStatus.RUNNING)

        # 4. Run host execution loop until fork trigger is reached (or paused/resumed).
        resuming_session = resume and session_db_path.is_file()
        prefix_state = run_session(
            session_dir,
            provider,
            workspace,
            task=(None if resuming_session else effective_task_prompt),
            transport=transport,
            wait=wait,
            system=system,
            snapshot_callback=_neutral_snapshot,
            compact_threshold_tokens=compact_threshold_tokens,
            compact_tail_tokens=compact_tail_tokens,
            stop_after_turns=fork_at_turns,
            stop_at_tokens=fork_at_tokens,
            preserve_fork_checkpoint=True,
            wall_timeout_sec=wall_timeout_sec,
            acknowledge_uncertain=acknowledge_uncertain,
            pause_requested=stop_event.is_set,
            pause_reason_fn=lambda: signal_stop_reason[0] if signal_stop_reason else None,
            on_progress=_on_prefix_progress,
            git_commit_short=effective_commit,
            pinned_task_context=pinned_task_context,
        )

        # 5. Audit ZERO PF leakage BEFORE tearing down container.
        leakage_audit = _audit_zero_pf_leakage(
            bin_dir=prefix_bin_dir,
            messages=prefix_state.get("messages") or [],
            container_id=container_id,
            docker_bin=docker_bin_for_teardown,
        )
        leakage_audit = _record_prefix_audit(session_dir, leakage_audit)
        if leakage_audit.get("zero_pf_leakage_verified") is not True:
            warn = IntegrityWarning(
                code="checkpoint_pf_leakage_unverified",
                message="Silent prefix did not pass the zero-PF-leakage audit. Inspect the checkpoint before pairing.",
                expected="passed",
                actual=leakage_audit.get("status", "unverified"),
            )
            logger.warning("[%s] %s: %s", warn.code, warn.message, warn.actual)
            warnings.append(warn)

        stop_reason, completed_before_fork = _resolve_silent_prefix_stop_reason(prefix_state)
        if completed_before_fork:
            warn = IntegrityWarning(
                code="checkpoint_completed_before_fork",
                message=(
                    f"Silent prefix completed at turn {prefix_state.get('turns', 0)} before reaching "
                    f"fork trigger (fork_at_turns={fork_at_turns}, fork_at_tokens={fork_at_tokens}); "
                    "consider lowering --fork-at-turns or --fork-at-tokens."
                ),
                expected=f"fork_at_turns={fork_at_turns},fork_at_tokens={fork_at_tokens}",
                actual=f"turns={prefix_state.get('turns', 0)},phase=complete",
            )
            logger.warning("[%s] %s", warn.code, warn.message)
            warnings.append(warn)

        should_freeze_checkpoint = stop_reason in ("fork_checkpoint", "completed_before_fork")

        def _reclaim_and_remove_prefix_container() -> None:
            nonlocal harbor_ctr, container_id
            if harbor_ctr is not None:
                if passthrough_targets:
                    _chown_root_owned_best_effort(
                        harbor_ctr,
                        passthrough_targets,
                        runs_as_root=runs_as_root,
                        timeout_sec=5.0,
                    )
                harbor_ctr.remove(force=True)
                harbor_ctr = None
                container_id = None
            elif container_id is not None:
                if passthrough_targets:
                    _chown_root_owned_by_cid_best_effort(
                        container_id,
                        passthrough_targets,
                        runs_as_root=runs_as_root,
                        docker_bin=docker_bin_for_teardown,
                        timeout_sec=5.0,
                    )
                _remove_container(container_id)
                container_id = None

        if not should_freeze_checkpoint:
            # Paused/timed out before fork trigger: preserve `_prefix_run/` & `workers/w1/session.sqlite3` for `--resume`.
            with archive(session_dir) as db:
                usage_summary = summarize_session_usage(db)
            activities_captured = len(list_activities(store, session_id, limit=10_000))
            events_captured = len(store.events(session_id))

            _reclaim_and_remove_prefix_container()
            mounted.stop()
            mounted = None
            store.close()
            store = None
            _checkpoint_sqlite_wal(store_db_path)
            if session_db_path.is_file():
                _checkpoint_sqlite_wal(session_db_path)

            run_status, pause_reason, worker_status = _resolve_silent_prefix_pause_status(stop_reason)
            _write_prefix_run_state(
                run_status,
                worker_status=worker_status,
                pause_reason=pause_reason,
                turns=int(prefix_state.get("turns", 0)),
                total_tokens=usage_summary.total_tokens,
                ended_at=utc_now_iso(),
            )
            paused_manifest = ForkManifest(
                checkpoint_id=f"ckpt-paused-{uuid.uuid4().hex[:8]}",
                created_at=utc_now_iso(),
                mode=str(RunMode.SILENT_PREFIX),
                prefix_session_id=session_id,
                fork_at_tokens=fork_at_tokens,
                fork_at_turns=fork_at_turns,
                actual_turns=int(prefix_state.get("turns", 0)),
                actual_total_tokens=usage_summary.total_tokens,
                compaction_tokens=usage_summary.compaction_tokens,
                workspace_tree_sha256="",
                workspace_file_count=0,
                workspace_total_bytes=0,
                store_filename=STORE_DB_FILENAME,
                summary_filename=FORK_SUMMARY_FILENAME,
                prefix_session_db=FORK_PREFIX_SESSION_DB,
                provider_identity=provider.identity,
                zero_pf_leakage=leakage_audit,
                git_commit_short=effective_commit,
                task_slug=spec.slug if spec is not None else None,
                task_dir=str(resolved_task_dir) if resolved_task_dir is not None else None,
                docker_image=effective_image,
                container_workdir=effective_workdir,
                effective_policy_filename=EFFECTIVE_POLICY_FILENAME if active_policy_path else None,
                task_prompt=effective_task_prompt,
                completed_before_fork=False,
                stop_reason=stop_reason,
            )
            return SilentPrefixResult(
                checkpoint_dir=ckpt_dir,
                manifest=paused_manifest,
                summary_text="",
                sections={},
                workspace_digest=WorkspaceDigest(tree_sha256="", file_count=0, total_bytes=0, files={}),
                prefix_state=prefix_state,
                activities_captured=activities_captured,
                events_captured=events_captured,
            )

        # 6. Produce the final handoff. A failed summary is still chargeable,
        # including on a resume that did not run another worker turn.
        last_turns = int(prefix_state.get("turns", 0))
        with archive(session_dir) as db:
            try:
                t2: Tier2CompactionResult = compact_tier2(
                    prefix_state["messages"],
                    provider,
                    session_id=prefix_state["id"],
                    db=db,
                    snapshot_callback=_neutral_snapshot,
                    tail_tokens=compact_tail_tokens,
                    transport=transport,
                    wait=wait,
                    portable=False,
                    reason="track_b_fork_checkpoint",
                    pinned_task_context=pinned_task_context,
                )
            finally:
                usage_summary = summarize_session_usage(db)
                last_total_tokens = usage_summary.total_tokens

        # 7. Reclaim root-owned passthrough files BEFORE workspace export, then freeze FUSE and export pure `workspace/`.
        if passthrough_targets and runs_as_root:
            if harbor_ctr is not None:
                _chown_root_owned_best_effort(
                    harbor_ctr,
                    passthrough_targets,
                    runs_as_root=runs_as_root,
                    timeout_sec=5.0,
                )
            elif container_id is not None:
                _chown_root_owned_by_cid_best_effort(
                    container_id,
                    passthrough_targets,
                    runs_as_root=runs_as_root,
                    docker_bin=docker_bin_for_teardown,
                    timeout_sec=5.0,
                )

        mounted.freeze()
        ckpt_workspace = ckpt_dir / FORK_WORKSPACE_DIRNAME
        copy_workspace_tree(mountpoint, ckpt_workspace)
        ws_digest = compute_workspace_digest(ckpt_workspace)

        # Collect captured PF telemetry counts before closing store.
        activities_captured = len(list_activities(store, session_id, limit=10_000))
        events_captured = len(store.events(session_id))

        # 8. Tear down container BEFORE unmounting FUSE (critical for rslave mounts!), then close store.
        _reclaim_and_remove_prefix_container()
        mounted.stop()
        mounted = None
        store.close()
        store = None

        # 9. Checkpoint WAL and copy `store.sqlite3` + `cas/` + `shared/` + Tier 3 scratch + `prefix_session.sqlite3` (+ policy) into `<checkpoint_dir>`.
        _checkpoint_sqlite_wal(store_db_path)
        shutil.copy2(store_db_path, ckpt_dir / STORE_DB_FILENAME)
        _clone_dir_reflink(pf_state_dir / "cas", ckpt_dir / "cas")
        src_shared = pf_state_dir / SHARED_DIRNAME
        if src_shared.is_dir():
            _clone_dir_reflink(src_shared, ckpt_dir / SHARED_DIRNAME)

        src_seed_scratch = pf_state_dir / SEED_SCRATCH_DIRNAME
        if src_seed_scratch.is_dir():
            _clone_dir_reflink(src_seed_scratch, ckpt_dir / SEED_SCRATCH_DIRNAME)
        src_seed_manifest = pf_state_dir / SEED_SCRATCH_MANIFEST_FILENAME
        if src_seed_manifest.is_file():
            shutil.copy2(src_seed_manifest, ckpt_dir / SEED_SCRATCH_MANIFEST_FILENAME)
        src_session_scratch = pf_state_dir / "sessions" / session_id / "scratch"
        if src_session_scratch.is_dir():
            _clone_dir_reflink(src_session_scratch, ckpt_dir / FORK_SESSION_SCRATCH_DIRNAME)

        saved_policy_name: str | None = None
        if active_policy_path is not None and active_policy_path.is_file():
            shutil.copy2(active_policy_path, ckpt_dir / EFFECTIVE_POLICY_FILENAME)
            saved_policy_name = EFFECTIVE_POLICY_FILENAME

        _checkpoint_sqlite_wal(session_db_path)
        shutil.copy2(session_db_path, ckpt_dir / FORK_PREFIX_SESSION_DB)

        # 10. Persist compacted summary, manifest, and completed run_state.json.
        summary_payload = {
            "summary_text": t2.summary_text,
            "sections": dict(t2.sections),
            "section_titles": list(COMPACTION_SECTION_TITLES),
            "compaction_usage": t2.compaction_usage.to_dict(),
            "rebuilt_messages": t2.messages,
            "tail_tokens_est": t2.tail_tokens_est,
            "kept_tail_messages": t2.kept_tail_messages,
        }
        _atomic_write_text(
            ckpt_dir / FORK_SUMMARY_FILENAME,
            json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n",
        )

        manifest = ForkManifest(
            checkpoint_id=f"ckpt-{uuid.uuid4().hex[:12]}",
            created_at=utc_now_iso(),
            mode=str(RunMode.SILENT_PREFIX),
            prefix_session_id=session_id,
            fork_at_tokens=fork_at_tokens,
            fork_at_turns=fork_at_turns,
            actual_turns=int(prefix_state.get("turns", 0)),
            actual_total_tokens=usage_summary.total_tokens,
            compaction_tokens=usage_summary.compaction_tokens,
            workspace_tree_sha256=ws_digest.tree_sha256,
            workspace_file_count=ws_digest.file_count,
            workspace_total_bytes=ws_digest.total_bytes,
            store_filename=STORE_DB_FILENAME,
            summary_filename=FORK_SUMMARY_FILENAME,
            prefix_session_db=FORK_PREFIX_SESSION_DB,
            provider_identity=provider.identity,
            zero_pf_leakage=leakage_audit,
            git_commit_short=effective_commit,
            task_slug=spec.slug if spec is not None else None,
            task_dir=str(resolved_task_dir) if resolved_task_dir is not None else None,
            docker_image=effective_image,
            container_workdir=effective_workdir,
            effective_policy_filename=saved_policy_name,
            task_prompt=effective_task_prompt,
            completed_before_fork=completed_before_fork,
            stop_reason=stop_reason,
        )
        _atomic_write_text(ckpt_dir / FORK_MANIFEST_FILENAME, manifest.to_json())

        _write_prefix_run_state(
            RunStatus.COMPLETED,
            worker_status=WorkerStatus.DONE,
            pause_reason=None,
            turns=int(prefix_state.get("turns", 0)),
            total_tokens=usage_summary.total_tokens,
            ended_at=utc_now_iso(),
        )

        return SilentPrefixResult(
            checkpoint_dir=ckpt_dir,
            manifest=manifest,
            summary_text=t2.summary_text,
            sections=dict(t2.sections),
            workspace_digest=ws_digest,
            prefix_state=prefix_state,
            activities_captured=activities_captured,
            events_captured=events_captured,
        )
    except BaseException:
        with contextlib.suppress(Exception):
            _write_prefix_run_state(
                RunStatus.FAILED,
                worker_status=WorkerStatus.FAILED,
                ended_at=utc_now_iso(),
            )
        raise
    finally:
        if in_main:
            with contextlib.suppress(Exception):
                if prev_int is not None:
                    signal.signal(signal.SIGINT, prev_int)
                if prev_term is not None:
                    signal.signal(signal.SIGTERM, prev_term)
        # Strict teardown order with independent error suppression: container -> FUSE -> store -> WAL.
        # Note: `_prefix_run/` is intentionally preserved so `--resume` and `swe-watch` can inspect/continue it!
        if harbor_ctr is not None:
            if passthrough_targets:
                with contextlib.suppress(Exception):
                    _chown_root_owned_best_effort(
                        harbor_ctr,
                        passthrough_targets,
                        runs_as_root=runs_as_root,
                        timeout_sec=5.0,
                    )
            with contextlib.suppress(Exception):
                harbor_ctr.remove(force=True)
            container_id = None
        if container_id is not None:
            if passthrough_targets:
                with contextlib.suppress(Exception):
                    _chown_root_owned_by_cid_best_effort(
                        container_id,
                        passthrough_targets,
                        runs_as_root=runs_as_root,
                        docker_bin=docker_bin_for_teardown,
                        timeout_sec=5.0,
                    )
            with contextlib.suppress(Exception):
                _remove_container(container_id)
        if mounted is not None:
            with contextlib.suppress(Exception):
                mounted.stop()
        if store is not None:
            with contextlib.suppress(Exception):
                store.close()
        if store_db_path.is_file():
            with contextlib.suppress(Exception):
                _checkpoint_sqlite_wal(store_db_path)
        if ctl_sock_tmp_dir is not None:
            shutil.rmtree(ctl_sock_tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Phase 2: `--resume-fork <checkpoint_dir> --arm {git,pf}`
# ---------------------------------------------------------------------------


def _verify_checkpoint_integrity(
    ckpt_dir: Path,
    manifest: ForkManifest,
    *,
    arm: Arm,
) -> list[IntegrityWarning]:
    """Warn-only integrity validation for Track B checkpoint resume (Operator Sovereignty)."""
    warnings: list[IntegrityWarning] = []
    ckpt_ws = ckpt_dir / FORK_WORKSPACE_DIRNAME
    if ckpt_ws.is_dir():
        actual_digest = compute_workspace_digest(ckpt_ws)
        if actual_digest.tree_sha256 != manifest.workspace_tree_sha256:
            warnings.append(
                IntegrityWarning(
                    code="fork_workspace_digest_drift",
                    message="Checkpoint workspace digest differs from manifest; continuing under operator sovereignty.",
                    expected=manifest.workspace_tree_sha256,
                    actual=actual_digest.tree_sha256,
                )
            )
    else:
        warnings.append(
            IntegrityWarning(
                code="fork_workspace_missing",
                message="Checkpoint workspace directory missing; continuing best-effort.",
                expected=str(ckpt_ws),
                actual="missing",
            )
        )

    if arm == Arm.PF:
        store_path = ckpt_dir / manifest.store_filename
        if not store_path.is_file():
            warnings.append(
                IntegrityWarning(
                    code="fork_store_missing",
                    message="Checkpoint store.sqlite3 is missing for PF arm resume.",
                    expected=str(store_path),
                    actual="missing",
                )
            )
        else:
            conn = sqlite3.connect(f"{store_path.as_uri()}?mode=ro", uri=True)
            try:
                tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                for tbl, req_cols in STORE_REQUIRED_TABLES.items():
                    if tbl not in tables:
                        warnings.append(
                            IntegrityWarning(
                                code="fork_store_schema_drift",
                                message=f"Checkpoint store missing required table '{tbl}'.",
                                expected=tbl,
                                actual="missing",
                            )
                        )
                        continue
                    cols = {str(r[1]) for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()}
                    missing = sorted(req_cols - cols)
                    if missing:
                        warnings.append(
                            IntegrityWarning(
                                code="fork_store_schema_drift",
                                message=f"Checkpoint store table '{tbl}' missing columns {missing}.",
                                expected=",".join(sorted(req_cols)),
                                actual=",".join(sorted(cols)),
                            )
                        )
            finally:
                conn.close()

    if manifest.completed_before_fork:
        warnings.append(
            IntegrityWarning(
                code="checkpoint_completed_before_fork",
                message=(
                    f"Silent prefix completed early (stop_reason={manifest.stop_reason!r}, "
                    f"turns={manifest.actual_turns}); continuing under operator sovereignty. "
                    "Consider lowering --fork-at-turns or --fork-at-tokens for a clean mid-task fork."
                ),
                expected="fork_checkpoint",
                actual=manifest.stop_reason,
            )
        )

    if not manifest.zero_pf_leakage_verified:
        warnings.append(
            IntegrityWarning(
                code="checkpoint_pf_leakage_unverified",
                message=(
                    "Checkpoint manifest did not pass zero-PF-leakage verification; "
                    "continuing under operator sovereignty."
                ),
                expected="zero_pf_leakage_verified=True",
                actual=json.dumps(manifest.zero_pf_leakage, sort_keys=True),
            )
        )

    for w in warnings:
        logger.warning("[%s] %s", w.code, w.message)
    return warnings


@dataclass
class ResumedForkContext:
    """Live or materialized arm workspace instantiated from a Track B checkpoint.

    Use as a context manager (`with resume_fork(...) as ctx:`) so any mounted PF
    `libfuse3` session and SQLite handle are cleanly closed on exit.
    """

    arm: Arm
    checkpoint_dir: Path
    output_dir: Path
    workspace_dir: Path
    manifest: ForkManifest
    summary_text: str
    sections: dict[str, str]
    initial_messages: list[dict[str, Any]]
    workspace_digest: WorkspaceDigest
    recovery_snapshot: str = ""
    store_path: Path | None = None
    session_id: str | None = None
    git_dir: Path | None = None
    warnings: list[IntegrityWarning] = field(default_factory=list)
    _store: Store | None = field(default=None, repr=False)
    _mounted: MountedSession | None = field(default=None, repr=False)
    _ctl_sock_tmp_dir: Path | None = field(default=None, repr=False)

    @property
    def store(self) -> Store | None:
        return self._store

    @property
    def mounted(self) -> MountedSession | None:
        return self._mounted

    def query_pf_status(self) -> StatusReport:
        """Query `pf status` immediately on the PF arm (including silently captured prefix history)."""
        if self.arm != Arm.PF or self._store is None or self.session_id is None:
            raise RuntimeError("query_pf_status() is only available on an active PF arm context")
        runner = ValidationRunner(self._store, self.session_id, self.workspace_dir, boundary=self._mounted)
        return runner.status()

    def format_pf_status(self) -> str:
        """Render AXI `pf status` text for the PF arm."""
        return format_status_text(self.query_pf_status())

    def query_prefix_activities(self, *, limit: int = 100) -> list[dict[str, Any]]:
        """Query silently captured prefix command activities from `store.sqlite3`."""
        if self.arm != Arm.PF or self._store is None or self.session_id is None:
            raise RuntimeError("query_prefix_activities() is only available on an active PF arm context")
        return [a.to_dict() for a in list_activities(self._store, self.session_id, limit=limit)]

    def query_prefix_events(self) -> list[dict[str, Any]]:
        """Query silently captured prefix FUSE events from `store.sqlite3`."""
        if self.arm != Arm.PF or self._store is None or self.session_id is None:
            raise RuntimeError("query_prefix_events() is only available on an active PF arm context")
        return self._store.events(self.session_id)

    def query_prefix_drafts(self) -> list[dict[str, Any]]:
        """Query silently captured prefix draft file versions from `store.sqlite3`."""
        if self.arm != Arm.PF or self._store is None or self.session_id is None:
            raise RuntimeError("query_prefix_drafts() is only available on an active PF arm context")
        return self._store.drafts(self.session_id)

    def close(self) -> None:
        if self._mounted is not None:
            try:
                with contextlib.suppress(Exception):
                    self._mounted.stop()
            finally:
                self._mounted = None
        if self._store is not None:
            try:
                with contextlib.suppress(Exception):
                    self._store.close()
            finally:
                self._store = None
        if self._ctl_sock_tmp_dir is not None:
            shutil.rmtree(self._ctl_sock_tmp_dir, ignore_errors=True)
            self._ctl_sock_tmp_dir = None

    def __enter__(self) -> ResumedForkContext:
        return self

    def __exit__(self, *exc: object) -> bool:
        self.close()
        return False


def resume_fork(
    checkpoint_dir: str | Path,
    *,
    arm: Arm | str,
    output_dir: str | Path,
    mount_fuse: bool = True,
    allow_other: bool | None = False,
    init_separate_git_dir: bool = False,
    init_git_worktree: bool = False,
) -> ResumedForkContext:
    """Instantiate a symmetric Git or PF arm workspace from a frozen Track B `<checkpoint_dir>`.

    Guarantees:
    - Byte-identical initial workspace between `--arm git` and `--arm pf`.
    - Symmetric recovery context injected into the `[Host Objective Workspace Snapshot]` slot:
      compact `pf status` for PF arm vs `git status -s` for Git arm.
    - For `--arm pf`, clones `store.sqlite3` + `cas/` (+ `effective_policy.toml` if present)
      into `<output_dir>/pf-state/` so the PF arm can immediately query silently captured prefix history.
    """
    target_arm = Arm(arm) if not isinstance(arm, Arm) else arm
    ckpt_dir = Path(checkpoint_dir).resolve(strict=True)
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = ckpt_dir / FORK_MANIFEST_FILENAME
    manifest = ForkManifest.from_dict(json.loads(manifest_path.read_text(encoding="utf-8")))

    summary_path = ckpt_dir / manifest.summary_filename
    summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
    summary_text = str(summary_data.get("summary_text") or "")
    sections = dict(summary_data.get("sections") or {})
    raw_initial_messages = list(summary_data.get("rebuilt_messages") or [])

    warnings = _verify_checkpoint_integrity(ckpt_dir, manifest, arm=target_arm)
    ckpt_ws = ckpt_dir / FORK_WORKSPACE_DIRNAME

    if target_arm == Arm.GIT:
        git_dir: Path | None = None
        if init_git_worktree:
            git_state_dir = out_dir / GIT_STATE_DIRNAME
            _bare_dir, worktrees_repo_dir, ws_dir = _setup_git_worktree_from_checkpoint(
                ckpt_dir, manifest, git_state_dir, worker_id=FORK_WORKER_ID
            )
            git_dir = worktrees_repo_dir
            digest = compute_workspace_digest(ws_dir, ignore_git_metadata=True)

            def _git_status_wt() -> str:
                proc = _run_host_git(["status", "-s"], cwd=ws_dir, timeout_sec=15.0, check=False)
                raw = (proc.stdout or proc.stderr).strip()
                bounded, _ = truncate_head_tail(raw, max_chars=_SNAPSHOT_SECTION_MAX_CHARS)
                return bounded

            recovery_snapshot = build_git_workspace_snapshot(_git_status_wt, board_list_fn=None)
        else:
            ws_dir = out_dir / "workspace"
            copy_workspace_tree(ckpt_ws, ws_dir)
            if init_separate_git_dir:
                git_dir = out_dir / "git-repo.git"
                env = _clean_git_env(
                    {
                        "GIT_DIR": str(git_dir),
                        "GIT_WORK_TREE": str(ws_dir),
                        "GIT_AUTHOR_NAME": "ProvenanceFS",
                        "GIT_AUTHOR_EMAIL": "pf@local",
                        "GIT_COMMITTER_NAME": "ProvenanceFS",
                        "GIT_COMMITTER_EMAIL": "pf@local",
                    }
                )
                subprocess.run(
                    ["git", "-c", "safe.directory=*", "init", "--quiet"],
                    env=env,
                    stdin=subprocess.DEVNULL,
                    check=True,
                    capture_output=True,
                )
                subprocess.run(
                    ["git", "-c", "safe.directory=*", "add", "-A"],
                    env=env,
                    stdin=subprocess.DEVNULL,
                    check=True,
                    capture_output=True,
                )
                subprocess.run(
                    ["git", "-c", "safe.directory=*", "commit", "--allow-empty", "--quiet", "-m", "track-b fork checkpoint"],
                    env=env,
                    stdin=subprocess.DEVNULL,
                    check=True,
                    capture_output=True,
                )

                def _git_status_sep() -> str:
                    proc = subprocess.run(
                        [
                            "git",
                            "-c",
                            "safe.directory=*",
                            "--git-dir",
                            str(git_dir),
                            "--work-tree",
                            str(ws_dir),
                            "status",
                            "-s",
                        ],
                        env=_clean_git_env(),
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        timeout=15.0,
                        check=False,
                    )
                    raw = (proc.stdout or proc.stderr).strip()
                    bounded, _ = truncate_head_tail(raw, max_chars=_SNAPSHOT_SECTION_MAX_CHARS)
                    return bounded

                recovery_snapshot = build_git_workspace_snapshot(_git_status_sep, board_list_fn=None)
            else:
                recovery_snapshot = build_git_workspace_snapshot(lambda: "", board_list_fn=None)
            digest = compute_workspace_digest(ws_dir)

        initial_messages = inject_recovery_snapshot_messages(
            raw_initial_messages,
            summary_text=summary_text,
            workspace_snapshot=recovery_snapshot,
            system_prompt=build_post_fork_system_prompt(Arm.GIT),
            task_prompt=manifest.task_prompt,
        )
        return ResumedForkContext(
            arm=Arm.GIT,
            checkpoint_dir=ckpt_dir,
            output_dir=out_dir,
            workspace_dir=ws_dir,
            manifest=manifest,
            summary_text=summary_text,
            sections=sections,
            initial_messages=initial_messages,
            workspace_digest=digest,
            recovery_snapshot=recovery_snapshot,
            store_path=None,
            session_id=None,
            git_dir=git_dir,
            warnings=warnings,
        )

    # PF arm: clone store.sqlite3 + cas/ + shared/ + Tier 3 scratch (+ effective_policy.toml if present) into `<output_dir>/pf-state/`.
    pf_state_dir = out_dir / PF_STATE_DIRNAME
    dst_store_path = _restore_pf_state_from_checkpoint(
        ckpt_dir,
        manifest,
        pf_state_dir,
        allow_other=bool(allow_other),
    )

    active_policy_path: Path | None = None
    if manifest.effective_policy_filename:
        src_pol = ckpt_dir / manifest.effective_policy_filename
        if src_pol.is_file():
            dst_pol = out_dir / EFFECTIVE_POLICY_FILENAME
            shutil.copy2(src_pol, dst_pol)
            active_policy_path = dst_pol

    store = Store(dst_store_path, host_task_policy=active_policy_path)
    mounted: MountedSession | None = None
    ctl_sock_tmp_dir: Path | None = None
    try:
        if mount_fuse:
            mp_parent = out_dir / "mnt-parent"
            mp_parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            ws_dir = mp_parent / "workspace"
            ws_dir.mkdir(mode=0o755, exist_ok=True)
            ctl_sock, ctl_sock_tmp_dir = _short_control_sock_path(
                pf_state_dir / "sessions" / manifest.prefix_session_id / "mount-ctl.sock"
            )
            mounted = MountedSession(
                dst_store_path,
                manifest.prefix_session_id,
                ws_dir,
                allow_other=allow_other,
                fallback_to_private=True,
                host_task_policy_path=active_policy_path,
                control_sock=ctl_sock,
                shared_target_prefix=(PF_SHARED_DIR if allow_other else None),
            )
            mounted.start()
        else:
            ws_dir = out_dir / "workspace"
            copy_workspace_tree(ckpt_ws, ws_dir)

        digest = compute_workspace_digest(ws_dir)
        if digest.tree_sha256 != manifest.workspace_tree_sha256:
            warn = IntegrityWarning(
                code="pf_resumed_workspace_digest_drift",
                message="PF resumed workspace digest differs from checkpoint manifest.",
                expected=manifest.workspace_tree_sha256,
                actual=digest.tree_sha256,
            )
            logger.warning("[%s] %s", warn.code, warn.message)
            warnings.append(warn)

        def _pf_status_text() -> str:
            runner = ValidationRunner(store, manifest.prefix_session_id, ws_dir, boundary=mounted)
            raw = format_status_text(runner.status()).strip()
            bounded, _ = truncate_head_tail(raw, max_chars=_SNAPSHOT_SECTION_MAX_CHARS)
            return bounded

        recovery_snapshot = build_pf_workspace_snapshot(_pf_status_text, board_list_fn=None)
        initial_messages = inject_recovery_snapshot_messages(
            raw_initial_messages,
            summary_text=summary_text,
            workspace_snapshot=recovery_snapshot,
            system_prompt=build_post_fork_system_prompt(Arm.PF),
            task_prompt=manifest.task_prompt,
        )

        return ResumedForkContext(
            arm=Arm.PF,
            checkpoint_dir=ckpt_dir,
            output_dir=out_dir,
            workspace_dir=ws_dir,
            manifest=manifest,
            summary_text=summary_text,
            sections=sections,
            initial_messages=initial_messages,
            workspace_digest=digest,
            recovery_snapshot=recovery_snapshot,
            store_path=dst_store_path,
            session_id=manifest.prefix_session_id,
            warnings=warnings,
            _store=store,
            _mounted=mounted,
            _ctl_sock_tmp_dir=ctl_sock_tmp_dir,
        )
    except BaseException:
        if mounted is not None:
            with contextlib.suppress(Exception):
                mounted.stop()
        with contextlib.suppress(Exception):
            store.close()
        if ctl_sock_tmp_dir is not None:
            shutil.rmtree(ctl_sock_tmp_dir, ignore_errors=True)
        raise


# ---------------------------------------------------------------------------
# Phase 3: Symmetric Post-Fork Execution Loop & Recovery Tax Ledger
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ForkArmRunResult:
    """Complete result of running a symmetric Track B post-fork arm (Git or PF)."""

    run_id: str
    task_slug: str
    arm: Arm
    checkpoint_dir: Path
    run_dir: Path
    run_state: RunState
    summary: SummaryMetrics
    recovery_tax: RecoveryTaxLedger
    recovery_tax_path: Path
    summary_path: Path
    fork_checkpoint_sha256: str
    starting_workspace_sha256: str
    recovery_snapshot: str
    initial_messages: list[dict[str, Any]]
    session_state: dict[str, Any]
    verification: VerificationResult | None = None
    warnings: tuple[IntegrityWarning, ...] = ()


def _start_plain_fork_container(
    *,
    arm: Arm,
    image: str,
    workspace_mount: Path,
    bin_dir: Path,
    rpc_dir: Path,
    rpc_target_dir: str,
    workdir: str,
    run_id: str,
    worker_id: str,
    session_id: str,
    extra_env: dict[str, str],
    user: str | None = None,
    allow_internet: bool = False,
    trace_dir: Path | None = None,
    shared_dir: Path | None = None,
    workspace_bind_propagation: str | None = None,
    extra_mounts: Sequence[MountSpec] = (),
) -> str:
    """Start an isolated Docker container for non-Harbor Track B post-fork execution."""
    cname = _fork_container_name(str(arm), run_id, worker_id)
    ws_opt = f"rw,{workspace_bind_propagation}" if workspace_bind_propagation else "rw"
    cmd = [
        "docker",
        "run",
        "-d",
        "--name",
        cname,
        "--label",
        f"{DOCKER_LABEL_RUN_ID}={run_id}",
        "--label",
        f"{DOCKER_LABEL_ARM}={arm}",
        "--label",
        f"{DOCKER_LABEL_SESSION_ID}={session_id}",
        "-v",
        f"{workspace_mount}:{workdir}:{ws_opt}",
        "-v",
        f"{bin_dir}:{CONTAINER_BIN_DIR}:ro",
        "-v",
        f"{rpc_dir}:{rpc_target_dir}:rw",
        "-w",
        workdir,
    ]
    if not allow_internet:
        cmd.extend(["--network", "none"])
    if arm == Arm.PF:
        cmd.extend(["--cap-add=SYS_PTRACE", "--security-opt", "seccomp=unconfined"])
    if trace_dir is not None:
        cmd.extend(["-v", f"{trace_dir}:{PF_TRACE_DIR}:ro"])
    if shared_dir is not None:
        cmd.extend(["-v", f"{shared_dir}:{PF_SHARED_DIR}:rw"])
        if PF_SHARED_DIR_ENV not in extra_env:
            cmd.extend(["-e", f"{PF_SHARED_DIR_ENV}={PF_SHARED_DIR}"])
    for mount in extra_mounts:
        mode = "ro" if mount.read_only else "rw"
        cmd.extend(["-v", f"{mount.source}:{mount.target}:{mode}"])
    for key, val in sorted(extra_env.items()):
        cmd.extend(["-e", f"{key}={val}"])
    if user is not None:
        cmd.extend(["--user", user])
    cmd.extend([image, "/bin/sh", "-c", "trap 'exit 0' TERM INT; while true; do sleep 1; done"])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60.0, check=False)
    if proc.returncode != 0:
        _remove_container(cname)
        err = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"Failed to start {arm} fork container (rc={proc.returncode}): {err}")
    return proc.stdout.strip() or cname


def _resolve_fork_pause_status(session_state: dict[str, Any]) -> tuple[RunStatus, PauseReason | None, WorkerStatus]:
    pause = session_state.get("pause")
    phase = session_state.get("phase")
    if phase == "complete" and not pause:
        return RunStatus.COMPLETED, None, WorkerStatus.DONE
    if pause == str(PauseReason.WALL_TIMEOUT):
        return RunStatus.CAP_REACHED, PauseReason.WALL_TIMEOUT, WorkerStatus.DONE
    if pause == str(PauseReason.USAGE_LIMIT):
        return RunStatus.HOLD, PauseReason.USAGE_LIMIT, WorkerStatus.HOLD
    if pause:
        try:
            pr = PauseReason(str(pause))
        except ValueError:
            pr = PauseReason.OPERATOR_STOP
        return RunStatus.PAUSED, pr, WorkerStatus.HOLD
    return RunStatus.COMPLETED, None, WorkerStatus.DONE


def run_fork_arm(
    checkpoint_dir: str | Path,
    *,
    arm: Arm | str,
    run_dir: str | Path,
    provider: Provider,
    task_dir: str | Path | None = None,
    tasks_root: str | Path = DEFAULT_TASKS_ROOT,
    adapter: HarborAdapter | None = None,
    transport: Callable[..., dict[str, Any]] = send,
    wait: Callable[[float], None] = time.sleep,
    native_bin_dir: str | Path = DEFAULT_HOST_NATIVE_BIN_DIR,
    network_policy: str = DEFAULT_RUNNER_NETWORK_POLICY,
    allow_internet: bool | None = None,
    verifier_allow_internet: bool | None = None,
    host_user_fallback: bool | None = None,
    host_task_policy_path: str | Path | None = None,
    compact_threshold_tokens: int | None = None,
    compact_tail_tokens: int = DEFAULT_COMPACT_TAIL_TOKENS,
    wall_timeout_sec: float | None = None,
    max_total_tokens: int | None = None,
    stop_after_turns: int | None = None,
    skip_verifier: bool = False,
    run_id: str | None = None,
    git_commit_short: str | None = None,
    docker_image: str | None = None,
    use_docker: bool | None = None,
    bash_timeout_sec: float = DEFAULT_BASH_TIMEOUT_SEC,
    fsop_timeout_sec: float = DEFAULT_FSOP_TIMEOUT_SEC,
    verifier_fn: Callable[[Path], VerificationResult | float | None] | None = None,
    resume: bool = False,
    acknowledge_uncertain: bool = False,
) -> ForkArmRunResult:
    """Execute the symmetric Track B post-fork loop for `--arm {git,pf}` and persist Recovery Tax ledger.

    Guarantees:
    - Byte-for-byte identical starting workspace between PF & Git arms (`fork_checkpoint_sha256`).
    - Symmetric recovery context in `[Host Objective Workspace Snapshot]` with anchored
      `[Session Continuation Handoff]` and `[Original Task Requirements]`.
    - Container `at_base_runner` (`pf run --at-base`) and WP-4 `seed_scratch` passthrough mounts +
      `pf-trace --skip-prefix` wired for Docker PF runs (both Harbor and plain `--docker-image`).
    - Real-time `run_config.json` / `run_state.json`, SIGINT/SIGTERM clean pause, and in-place
      `resume=True` preserving `<run_dir>/pf-state/` or `<run_dir>/git-state/` + `workers/w1/session.sqlite3`.
    - Clean Harbor verifier container grading (when a Harbor task is configured and `skip_verifier=False`).
    - Guaranteed zero residual FUSE mounts, FUSE daemon processes, or Docker containers on both
      normal exit and exception paths.
    """
    target_arm = Arm(arm) if not isinstance(arm, Arm) else arm
    ckpt_dir = Path(checkpoint_dir).resolve(strict=True)
    out_dir = Path(run_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    native_bins = Path(native_bin_dir).resolve()

    manifest = ForkManifest.from_dict(json.loads((ckpt_dir / FORK_MANIFEST_FILENAME).read_text(encoding="utf-8")))
    summary_data = json.loads((ckpt_dir / manifest.summary_filename).read_text(encoding="utf-8"))
    summary_text = str(summary_data.get("summary_text") or "")
    raw_rebuilt_messages = list(summary_data.get("rebuilt_messages") or [])

    warnings = _verify_checkpoint_integrity(ckpt_dir, manifest, arm=target_arm)

    saved_cfg: dict[str, Any] = load_run_config(out_dir) or {} if resume else {}
    saved_rs: dict[str, Any] = _load_run_state_dict(out_dir) if resume else {}

    # Resolve Harbor task spec if explicitly supplied or recorded in manifest/saved config.
    harbor: HarborAdapter | None = None
    spec: HarborTaskSpec | None = None
    resolved_task: Path | None = None
    raw_task_ref = task_dir or (saved_cfg.get("task_dir") if resume else None) or manifest.task_dir or manifest.task_slug
    if raw_task_ref is not None:
        try:
            resolved_task = resolve_task_dir(raw_task_ref, tasks_root=Path(tasks_root))
            harbor = adapter or HarborAdapter()
            spec = harbor.load_task(resolved_task)
        except FileNotFoundError as exc:
            if task_dir is not None:
                raise
            warn = IntegrityWarning(
                code="fork_harbor_task_unavailable",
                message=f"Recorded Harbor task {raw_task_ref!r} not found ({exc}); continuing under operator sovereignty.",
                expected=str(raw_task_ref),
                actual="missing",
            )
            logger.warning("[%s] %s", warn.code, warn.message)
            warnings.append(warn)

    repo_commit_short, git_dirty = collect_repo_git_metadata(_REPO_ROOT)
    effective_commit = git_commit_short or repo_commit_short
    effective_run_id = _sanitize_identifier(
        run_id
        or (str(saved_rs.get("run_id")) if saved_rs.get("run_id") else None)
        or (str(saved_cfg.get("run_id")) if saved_cfg.get("run_id") else None)
        or f"fork-{target_arm}-{uuid.uuid4().hex[:8]}",
        fallback=f"fork-{target_arm}",
    )
    task_slug = _sanitize_identifier(
        (spec.slug if spec is not None else None)
        or manifest.task_slug
        or (str(saved_rs.get("task_slug")) if saved_rs.get("task_slug") else None)
        or "track-b-fork",
        fallback="track-b-fork",
    )
    worker_id = FORK_WORKER_ID
    session_id = manifest.prefix_session_id
    session_dir = out_dir / WORKERS_DIRNAME / worker_id
    session_dir.mkdir(parents=True, exist_ok=True)
    session_db_path = session_dir / SESSION_DB_FILENAME
    started_at = str(saved_rs.get("started_at") or "") or utc_now_iso()
    prev_wall_ms = int(saved_cfg.get("accumulated_wall_ms") or 0) if resume else 0

    if resume:
        saved_commit = saved_cfg.get("git_commit_short") or saved_rs.get("git_commit_short")
        if saved_commit and effective_commit and str(saved_commit) != str(effective_commit):
            warn = IntegrityWarning(
                code="resume_git_commit_drift",
                message="Resuming fork arm on a different git commit; continuing under operator sovereignty.",
                expected=str(saved_commit),
                actual=str(effective_commit),
            )
            logger.warning("[%s] %s", warn.code, warn.message)
            warnings.append(warn)
        saved_model = saved_cfg.get("model") or saved_rs.get("model")
        saved_prov = saved_cfg.get("provider") or saved_rs.get("provider")
        if (saved_model and str(saved_model) != provider.model) or (
            saved_prov and str(saved_prov) != provider.provider
        ):
            warn = IntegrityWarning(
                code="resume_provider_drift",
                message="Resuming fork arm with a different provider/model; continuing under operator sovereignty.",
                expected=f"{saved_prov}/{saved_model}",
                actual=f"{provider.provider}/{provider.model}",
            )
            logger.warning("[%s] %s", warn.code, warn.message)
            warnings.append(warn)
        saved_arm = saved_cfg.get("arm") or saved_rs.get("arm")
        if saved_arm and str(saved_arm) != str(target_arm):
            warn = IntegrityWarning(
                code="resume_arm_drift",
                message="Resuming fork arm with a different arm than recorded; continuing under operator sovereignty.",
                expected=str(saved_arm),
                actual=str(target_arm),
            )
            logger.warning("[%s] %s", warn.code, warn.message)
            warnings.append(warn)
        saved_ckpt = saved_cfg.get("checkpoint_dir")
        if saved_ckpt and str(Path(str(saved_ckpt)).resolve()) != str(ckpt_dir):
            warn = IntegrityWarning(
                code="resume_checkpoint_dir_drift",
                message="Resuming fork arm with a different checkpoint_dir than recorded; continuing under operator sovereignty.",
                expected=str(saved_ckpt),
                actual=str(ckpt_dir),
            )
            logger.warning("[%s] %s", warn.code, warn.message)
            warnings.append(warn)

    effective_image = docker_image or (str(saved_cfg["docker_image"]) if (resume and saved_cfg.get("docker_image")) else None) or manifest.docker_image
    if spec is not None and effective_image is None and use_docker is not False:
        assert harbor is not None
        effective_image = harbor.ensure_agent_image(spec)
    run_in_docker = bool(effective_image) if use_docker is None else bool(use_docker)
    if run_in_docker and effective_image is None:
        raise ValueError("use_docker=True requires a Harbor task or explicit docker_image")

    effective_workdir = spec.workdir if spec is not None else manifest.container_workdir
    allow_other_avail = is_user_allow_other_enabled()
    effective_host_user_fallback = (
        (not allow_other_avail) if host_user_fallback is None else bool(host_user_fallback)
    )
    effective_allow_other = allow_other_avail and (not effective_host_user_fallback)

    runtime_dir = out_dir / "runtime"
    bin_dir = runtime_dir / "bin"
    final_ws_dir = out_dir / "final-workspace"

    wall_timeout_int = max(1, int(wall_timeout_sec)) if wall_timeout_sec is not None else DEFAULT_WALL_TIMEOUT_SEC
    max_tokens_int = max(1, int(max_total_tokens)) if max_total_tokens is not None else DEFAULT_MAX_TOTAL_TOKENS
    user_policy_resolved = Path(host_task_policy_path).expanduser().resolve() if host_task_policy_path else None
    net_cfg = resolve_runner_network(
        spec,
        network_policy=network_policy,
        allow_internet=allow_internet,
        verifier_allow_internet=verifier_allow_internet,
        include_verifier=True,
    )
    if resume:
        for nw in check_network_resume_drift(saved_cfg, net_cfg):
            logger.warning("[%s] %s", nw.code, nw.message)
            warnings.append(nw)

    def _persist_fork_run_config(accumulated_wall_ms: int = prev_wall_ms) -> None:
        write_run_config(
            out_dir,
            {
                "mode": str(RunMode.RESUME_FORK),
                "run_id": effective_run_id,
                "task_slug": task_slug,
                "task_dir": str(resolved_task) if resolved_task is not None else manifest.task_dir,
                "arm": str(target_arm),
                "workers_count": 1,
                "model": provider.model,
                "provider": provider.provider,
                "endpoint": provider.endpoint,
                "protocol": provider.protocol,
                "reasoning_effort": provider.reasoning_effort,
                "reasoning_summary": provider.reasoning_summary,
                "api_key_env": provider.api_key_env,
                "max_request_seconds": provider.max_request_seconds,
                "compact_threshold_tokens": compact_threshold_tokens,
                "compact_tail_tokens": compact_tail_tokens,
                "wall_timeout_sec": wall_timeout_int,
                "max_total_tokens": max_tokens_int,
                **net_cfg.to_run_config_fields(),
                "host_user_fallback": effective_host_user_fallback,
                "checkpoint_dir": str(ckpt_dir),
                "fork_at_turns": manifest.fork_at_turns,
                "fork_at_tokens": manifest.fork_at_tokens,
                "docker_image": effective_image,
                "container_workdir": effective_workdir,
                "policy_path": str(user_policy_resolved) if user_policy_resolved is not None else None,
                "repo_root": str(_REPO_ROOT),
                "git_commit_short": effective_commit,
                "git_dirty": git_dirty,
                "accumulated_wall_ms": accumulated_wall_ms,
                "updated_at": utc_now_iso(),
            },
        )

    # Managed runtime resources cleaned up unconditionally in `finally`.
    pf_rpc_server: PFRpcServer | None = None
    git_rpc_server: GitRpcServer | None = None
    harbor_ctr: AgentContainer | None = None
    plain_container_id: str | None = None
    mounted: MountedSession | None = None
    tool_store: Store | None = None
    rpc_store: Store | None = None
    ctl_sock_tmp_dir: Path | None = None
    rpc_sock_tmp_dir: Path | None = None
    runs_as_root = False
    fuse_uid: int | None = None
    container_name_recorded: str | None = None
    passthrough_targets: tuple[str, ...] = ()
    docker_bin_for_teardown = harbor.docker_bin if harbor is not None else "docker"
    at_base_lock = threading.Lock()
    at_base_containers: set[AgentContainer] = set()
    at_base_container_chown: dict[AgentContainer, tuple[bool, tuple[str, ...]]] = {}
    final_ws_exported = False
    post_fork_wall_ms = prev_wall_ms
    session_state: dict[str, Any] = {}
    recovery_snapshot = ""
    post_fork_messages: list[dict[str, Any]] = []
    starting_ws_sha256 = manifest.workspace_tree_sha256
    reused_existing_workspace = False
    last_turns = 0
    last_total_tokens = 0

    def _write_run_state(
        status: RunStatus,
        *,
        worker_status: WorkerStatus,
        pause_reason: PauseReason | None = None,
        turns: int | None = None,
        total_tokens: int | None = None,
        ended_at: str | None = None,
    ) -> RunState:
        nonlocal last_turns, last_total_tokens
        if turns is not None:
            last_turns = int(turns)
        if total_tokens is not None:
            last_total_tokens = int(total_tokens)
        rs = RunState(
            run_id=effective_run_id,
            task_slug=task_slug,
            arm=target_arm,
            mode=RunMode.RESUME_FORK,
            status=status,
            workers_count=1,
            model=provider.model,
            provider=provider.provider,
            git_commit_short=effective_commit,
            wall_timeout_sec=wall_timeout_int,
            max_total_tokens=max_tokens_int,
            pause_reason=pause_reason,
            started_at=started_at,
            updated_at=utc_now_iso(),
            ended_at=ended_at,
            workers=(
                WorkerStateSnapshot(
                    worker_id=worker_id,
                    session_id=session_id,
                    status=worker_status,
                    container_name=container_name_recorded,
                    pause_reason=pause_reason,
                    turns=last_turns,
                    total_tokens=last_total_tokens,
                ),
            ),
            warnings=tuple(warnings),
        )
        _atomic_write_text(out_dir / RUN_STATE_FILENAME, rs.to_json())
        return rs

    stop_event = threading.Event()
    signal_stop_reason: list[str] = []
    in_main = threading.current_thread() is threading.main_thread()
    prev_int = signal.getsignal(signal.SIGINT) if in_main else None
    prev_term = signal.getsignal(signal.SIGTERM) if in_main else None

    def _on_signal(_signum: int, _frame: Any) -> None:
        if not signal_stop_reason:
            signal_stop_reason.append(str(PauseReason.OPERATOR_STOP))
        stop_event.set()

    if in_main:
        signal.signal(signal.SIGINT, _on_signal)
        signal.signal(signal.SIGTERM, _on_signal)

    _persist_fork_run_config(accumulated_wall_ms=prev_wall_ms)
    _write_run_state(RunStatus.INITIALIZING, worker_status=WorkerStatus.WAITING)

    try:
        runtime_info = None
        ac_mounts: tuple[MountSpec, ...] = ()
        image_path = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
        if run_in_docker and effective_image is not None:
            docker_bin = harbor.docker_bin if harbor is not None else "docker"
            docker_bin_for_teardown = docker_bin
            image_path = inspect_image_default_path(effective_image, docker_bin=docker_bin)
            if spec is not None and harbor is not None:
                runtime_info = harbor.inspect_agent_runtime(effective_image, workdir=spec.workdir)
                ac_mounts = harbor.prepare_anti_cheat_mounts(runtime_info)

        if target_arm == Arm.PF:
            # 1. Restore or reuse `<run_dir>/pf-state/` (in-place reuse on `resume=True`!).
            pf_state_dir = out_dir / PF_STATE_DIRNAME
            existing_pf_store = pf_state_dir / STORE_DB_FILENAME
            if resume and existing_pf_store.is_file():
                dst_store_path = existing_pf_store
                reused_existing_workspace = True
                shared_dir = pf_state_dir / SHARED_DIRNAME
                _ensure_shared_dir(
                    shared_dir,
                    allow_other=(run_in_docker and effective_allow_other),
                    recursive_allow_other=False,
                )
            else:
                if resume:
                    warn = IntegrityWarning(
                        code="fork_resume_pf_state_missing",
                        message="Resuming PF fork arm without existing pf-state/store.sqlite3; restoring from checkpoint.",
                        expected=str(existing_pf_store),
                        actual="missing",
                    )
                    logger.warning("[%s] %s", warn.code, warn.message)
                    warnings.append(warn)
                dst_store_path = _restore_pf_state_from_checkpoint(
                    ckpt_dir,
                    manifest,
                    pf_state_dir,
                    allow_other=(run_in_docker and effective_allow_other),
                )
                shared_dir = pf_state_dir / SHARED_DIRNAME

            active_policy_path: Path | None = None
            user_policy = user_policy_resolved
            existing_policy_path = out_dir / EFFECTIVE_POLICY_FILENAME
            if reused_existing_workspace and user_policy is None and existing_policy_path.is_file():
                active_policy_path = existing_policy_path
            elif user_policy is not None and spec is not None:
                # Re-freeze merged policy using publication #1 seed (+ seed_scratch) when user overrides `--policy`.
                seed_tmp = Path(tempfile.mkdtemp(prefix="pf-fork-pol-seed-"))
                try:
                    materialize_pf_trunk(dst_store_path, seed_tmp, publication=1)
                    if (ckpt_dir / SEED_SCRATCH_DIRNAME).is_dir():
                        _merge_tree_reflink(ckpt_dir / SEED_SCRATCH_DIRNAME, seed_tmp)
                    active_policy_path = write_effective_policy(
                        out_dir / EFFECTIVE_POLICY_FILENAME,
                        spec=spec,
                        seed_dir=seed_tmp,
                        user_policy_path=user_policy,
                    )
                finally:
                    shutil.rmtree(seed_tmp, ignore_errors=True)
            elif user_policy is not None:
                dst_pol = out_dir / EFFECTIVE_POLICY_FILENAME
                shutil.copy2(user_policy, dst_pol)
                active_policy_path = dst_pol
            elif manifest.effective_policy_filename and (ckpt_dir / manifest.effective_policy_filename).is_file():
                dst_pol = out_dir / EFFECTIVE_POLICY_FILENAME
                shutil.copy2(ckpt_dir / manifest.effective_policy_filename, dst_pol)
                active_policy_path = dst_pol
            elif spec is not None:
                seed_tmp = Path(tempfile.mkdtemp(prefix="pf-fork-pol-seed-"))
                try:
                    materialize_pf_trunk(dst_store_path, seed_tmp, publication=1)
                    if (ckpt_dir / SEED_SCRATCH_DIRNAME).is_dir():
                        _merge_tree_reflink(ckpt_dir / SEED_SCRATCH_DIRNAME, seed_tmp)
                    active_policy_path = write_effective_policy(
                        out_dir / EFFECTIVE_POLICY_FILENAME,
                        spec=spec,
                        seed_dir=seed_tmp,
                    )
                finally:
                    shutil.rmtree(seed_tmp, ignore_errors=True)

            _prepare_pf_fork_bin_dir(bin_dir, native_bins)

            mounts_dir = pf_state_dir / "mounts"
            mounts_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.chmod(mounts_dir, 0o700)
            mountpoint = mounts_dir / worker_id
            ensure_private_mount_parent(mountpoint)
            mountpoint.mkdir(mode=0o755, parents=True, exist_ok=True)

            trace_dir = session_dir / "pf-trace"
            trace_dir.mkdir(parents=True, exist_ok=True)
            trace_channel = new_trace_channel(trace_dir)

            ctl_sock, ctl_sock_tmp_dir = _short_control_sock_path(
                pf_state_dir / "sessions" / session_id / "mount-ctl.sock"
            )
            if run_in_docker and effective_allow_other and runtime_info is not None:
                fuse_uid = runtime_info.uid
                fuse_gid = runtime_info.gid
                effective_user: str | None = None
                effective_home: str | None = None
            elif run_in_docker and effective_allow_other:
                fuse_uid = 0
                fuse_gid = 0
                effective_user = None
                effective_home = None
            elif run_in_docker:
                fuse_uid = os.getuid()
                fuse_gid = os.getgid()
                effective_user = f"{fuse_uid}:{fuse_gid}"
                effective_home = "/tmp"
            else:
                fuse_uid = os.getuid()
                fuse_gid = os.getgid()
                effective_user = None
                effective_home = None
            runs_as_root = run_in_docker and effective_user is None and fuse_uid == 0

            mounted = MountedSession(
                dst_store_path,
                session_id,
                mountpoint,
                uid=fuse_uid,
                gid=fuse_gid,
                allow_other=(effective_allow_other if run_in_docker else False),
                fallback_to_private=True,
                host_task_policy_path=active_policy_path,
                control_sock=ctl_sock,
                shared_target_prefix=(PF_SHARED_DIR if run_in_docker else None),
            )

            # Start PFRpcServer (short AF_UNIX sock path for local C11 `pf`, bind-mounted dir for Docker).
            if run_in_docker:
                pf_rpc_dir = runtime_dir / "pf-rpc"
                pf_rpc_sock = pf_rpc_dir / "pf.sock"
                rpc_sock_env_val = PF_RPC_SOCK
                sock_mode = 0o666 if effective_allow_other else 0o600
                dir_mode = 0o755 if effective_allow_other else 0o700
            else:
                pf_rpc_sock, rpc_sock_tmp_dir = _short_control_sock_path(runtime_dir / "pf-rpc" / "pf.sock")
                pf_rpc_dir = pf_rpc_sock.parent
                rpc_sock_env_val = str(pf_rpc_sock)
                sock_mode = 0o600
                dir_mode = 0o700

            pf_rpc_server = PFRpcServer(
                pf_rpc_sock,
                session_dispatchers={},
                sock_mode=sock_mode,
                dir_mode=dir_mode,
            ).start()

            def _reload_policy_cb() -> None:
                if mounted is not None and getattr(mounted, "control_sock", None) is not None:
                    with contextlib.suppress(OSError, ValueError, RuntimeError):
                        send_control_request(mounted.control_sock, {"op": "reload_policy"}, timeout=2.0)

            if run_in_docker and effective_image is not None:
                # Open tool_store early so seed_scratch metadata is available for WP-4 passthrough & --skip-prefix.
                tool_store = Store(dst_store_path, host_task_policy=active_policy_path)
                seed_scratch_entries = tool_store.seed_scratch_entries()
                trace_skip_prefixes = build_trace_skip_prefixes(effective_workdir, seed_scratch_entries)

                passthrough_mounts: list[MountSpec] = []
                passthrough_target_list: list[str] = []
                if effective_allow_other and seed_scratch_entries:
                    scratch_root = tool_store.session_scratch_dir(session_id)
                    for rel, host_src in select_passthrough_dep_entries(seed_scratch_entries, scratch_root):
                        target = posixpath.join(effective_workdir, rel)
                        passthrough_mounts.append(MountSpec(source=str(host_src), target=target, read_only=False))
                        passthrough_target_list.append(target)
                passthrough_targets = tuple(passthrough_target_list)

                extra_mounts = (
                    MountSpec(source=str(bin_dir), target=CONTAINER_BIN_DIR, read_only=True),
                    MountSpec(source=str(pf_rpc_dir), target=PF_RPC_DIR, read_only=False),
                    MountSpec(source=str(trace_channel), target=PF_TRACE_DIR, read_only=True),
                    MountSpec(source=str(shared_dir), target=PF_SHARED_DIR, read_only=False),
                )
                extra_env: dict[str, str] = {
                    "PATH": f"{CONTAINER_BIN_DIR}:{image_path}",
                    "PF_WORKER_ID": worker_id,
                    PF_SESSION_ENV: session_id,
                    PF_RPC_SOCK_ENV: rpc_sock_env_val,
                    PF_WORKSPACE_ROOT_ENV: effective_workdir,
                    PF_SHARED_DIR_ENV: PF_SHARED_DIR,
                }
                if effective_home is not None:
                    extra_env["HOME"] = effective_home

                if spec is not None and harbor is not None:
                    cname = _fork_container_name("pf", effective_run_id, worker_id)
                    container_name_recorded = cname
                    if effective_allow_other:
                        mounted.start()
                        pf_fork_ctr_kwargs: dict[str, Any] = {
                            "container_name": cname,
                            "allow_internet": net_cfg.agent_allow_internet,
                            "host_user_fallback": False,
                            "run_id": effective_run_id,
                            "arm": Arm.PF,
                            "worker_id": worker_id,
                            "session_id": session_id,
                            "extra_mounts": extra_mounts + tuple(passthrough_mounts),
                            "extra_env": extra_env,
                            "protect_anti_cheat": bool(ac_mounts),
                            "image": effective_image,
                            "runtime_info": runtime_info,
                            "cap_add": ("SYS_PTRACE",),
                            "security_opt": ("seccomp=unconfined",),
                        }
                        if _callable_accepts_kwarg(harbor.start_agent_container, "network_policy"):
                            pf_fork_ctr_kwargs["network_policy"] = net_cfg.network_policy
                        harbor_ctr = harbor.start_agent_container(
                            spec,
                            mountpoint,
                            **pf_fork_ctr_kwargs,
                        )
                    else:
                        pf_fork_ctr_kwargs = {
                            "container_name": cname,
                            "allow_internet": net_cfg.agent_allow_internet,
                            "host_user_fallback": True,
                            "run_id": effective_run_id,
                            "arm": Arm.PF,
                            "worker_id": worker_id,
                            "session_id": session_id,
                            "extra_mounts": extra_mounts,
                            "extra_env": extra_env,
                            "protect_anti_cheat": bool(ac_mounts),
                            "image": effective_image,
                            "runtime_info": runtime_info,
                            "cap_add": ("SYS_PTRACE",),
                            "security_opt": ("seccomp=unconfined",),
                            "workspace_bind_propagation": "rslave",
                        }
                        if _callable_accepts_kwarg(harbor.start_agent_container, "network_policy"):
                            pf_fork_ctr_kwargs["network_policy"] = net_cfg.network_policy
                        harbor_ctr = harbor.start_agent_container(
                            spec,
                            mountpoint,
                            **pf_fork_ctr_kwargs,
                        )
                        mounted.start()
                    assert harbor_ctr.container_id is not None
                    active_cid = harbor_ctr.container_id
                else:
                    container_name_recorded = _fork_container_name("pf", effective_run_id, worker_id)
                    if effective_allow_other:
                        mounted.start()
                        plain_container_id = _start_plain_fork_container(
                            arm=Arm.PF,
                            image=effective_image,
                            workspace_mount=mountpoint,
                            bin_dir=bin_dir,
                            rpc_dir=pf_rpc_dir,
                            rpc_target_dir=PF_RPC_DIR,
                            workdir=effective_workdir,
                            run_id=effective_run_id,
                            worker_id=worker_id,
                            session_id=session_id,
                            extra_env=extra_env,
                            user=effective_user,
                            allow_internet=net_cfg.agent_allow_internet,
                            trace_dir=trace_channel,
                            shared_dir=shared_dir,
                            extra_mounts=tuple(passthrough_mounts),
                        )
                    else:
                        plain_container_id = _start_plain_fork_container(
                            arm=Arm.PF,
                            image=effective_image,
                            workspace_mount=mountpoint,
                            bin_dir=bin_dir,
                            rpc_dir=pf_rpc_dir,
                            rpc_target_dir=PF_RPC_DIR,
                            workdir=effective_workdir,
                            run_id=effective_run_id,
                            worker_id=worker_id,
                            session_id=session_id,
                            extra_env=extra_env,
                            user=effective_user,
                            allow_internet=net_cfg.agent_allow_internet,
                            trace_dir=trace_channel,
                            shared_dir=shared_dir,
                            workspace_bind_propagation="rslave",
                        )
                        mounted.start()
                    active_cid = plain_container_id

                rpc_store = Store(dst_store_path, host_task_policy=active_policy_path)
                exec_prefix: list[str] = ["docker", "exec", "-i"]
                if effective_user is not None:
                    exec_prefix.extend(["--user", effective_user])
                if effective_home is not None:
                    exec_prefix.extend(["-e", f"HOME={effective_home}"])
                exec_prefix.extend(["-w", effective_workdir, active_cid])

                # WP-3: Wire container-side `at_base_runner` for BOTH Harbor and plain `--docker-image` modes.
                def _on_at_base_created(
                    ab_ctr: AgentContainer,
                    ab_runs_as_root: bool,
                    ab_passthrough_targets: tuple[str, ...],
                ) -> None:
                    with at_base_lock:
                        at_base_containers.add(ab_ctr)
                        if ab_passthrough_targets:
                            at_base_container_chown[ab_ctr] = (ab_runs_as_root, ab_passthrough_targets)

                def _on_at_base_removed(ab_ctr: AgentContainer) -> None:
                    with at_base_lock:
                        at_base_containers.discard(ab_ctr)
                        at_base_container_chown.pop(ab_ctr, None)

                at_base_runner = make_container_at_base_runner(
                    adapter=harbor,
                    spec=spec,
                    agent_image=effective_image if spec is not None else None,
                    docker_image=effective_image,
                    workdir=effective_workdir,
                    docker_bin=docker_bin_for_teardown,
                    pf_state_dir=pf_state_dir,
                    run_id=effective_run_id,
                    worker_id=worker_id,
                    session_id=session_id,
                    fuse_uid=fuse_uid,
                    fuse_gid=fuse_gid,
                    effective_user=effective_user,
                    effective_home=effective_home,
                    effective_allow_other=effective_allow_other,
                    allow_internet=net_cfg.agent_allow_internet,
                    ac_mounts=ac_mounts,
                    on_container_created=_on_at_base_created,
                    on_container_removed=_on_at_base_removed,
                )

                rpc_runner = ValidationRunner(
                    rpc_store,
                    session_id,
                    effective_workdir,
                    boundary=mounted,
                    trace_bin=CONTAINER_TRACE_BIN,
                    trace_dir=trace_dir,
                    container_trace_dir=PF_TRACE_DIR,
                    trace_channel=trace_channel,
                    trace_skip_prefixes=trace_skip_prefixes,
                    exec_prefix=exec_prefix,
                    at_base_runner=at_base_runner,
                    allow_other_snapshots=effective_allow_other,
                )
                tool_runner = ValidationRunner(
                    tool_store,
                    session_id,
                    effective_workdir,
                    boundary=mounted,
                    trace_bin=CONTAINER_TRACE_BIN,
                    trace_dir=trace_dir,
                    container_trace_dir=PF_TRACE_DIR,
                    trace_channel=trace_channel,
                    trace_skip_prefixes=trace_skip_prefixes,
                    exec_prefix=exec_prefix,
                    at_base_runner=at_base_runner,
                    allow_other_snapshots=effective_allow_other,
                )
                pf_cli_docker = PFCliDispatcher(
                    rpc_runner,
                    on_policy_published=_reload_policy_cb,
                    managed_delivery=True,
                )
                dispatcher = _LockedDispatcher(pf_cli_docker)
                pf_rpc_server.register_session(session_id, dispatcher)

                def _pf_snap() -> str:
                    with dispatcher.lock:
                        raw = format_status_text(rpc_runner.status()).strip()
                    bounded, _ = truncate_head_tail(raw, max_chars=_SNAPSHOT_SECTION_MAX_CHARS)
                    return build_pf_workspace_snapshot(lambda: bounded, board_list_fn=None)

                base_ws: Any = ContainerToolWorkspace(
                    active_cid,
                    workdir=effective_workdir,
                    user=effective_user,
                    home=effective_home,
                    fsop_bin=CONTAINER_FSOP_BIN,
                    trace_bin=CONTAINER_TRACE_BIN,
                    trace_enabled=True,
                    host_trace_dir=trace_dir,
                    container_trace_dir=PF_TRACE_DIR,
                    trace_channel=trace_channel,
                    trace_skip_prefixes=trace_skip_prefixes,
                    bash_timeout_sec=bash_timeout_sec,
                    fsop_timeout_sec=fsop_timeout_sec,
                    activity_recorder=tool_runner.recorder,
                    boundary=mounted,
                    snapshot_callback=_pf_snap,
                    expose_act_id=True,
                    allowed_bind_mounts=tuple(m.target for m in ac_mounts),
                )
                workspace: Any = PFAnnotatedToolWorkspace(base_ws, tool_store, session_id, effective_workdir)
                attach_cli = getattr(workspace, "attach_cli_dispatcher", None)
                if callable(attach_cli):
                    attach_cli(pf_cli_docker)
                snapshot_cb = _pf_snap
            else:
                # Host-local PF arm with real libfuse3 mount + real PFRpcServer + C11 `pf`, `pf-fsop`, `pf-trace`.
                mounted.start()
                tool_store = Store(dst_store_path, host_task_policy=active_policy_path)
                rpc_store = Store(dst_store_path, host_task_policy=active_policy_path)
                rpc_runner = ValidationRunner(
                    rpc_store,
                    session_id,
                    mountpoint,
                    boundary=mounted,
                    trace_bin=str(bin_dir / "pf-trace"),
                    trace_dir=trace_dir,
                )
                tool_runner = ValidationRunner(
                    tool_store,
                    session_id,
                    mountpoint,
                    boundary=mounted,
                    trace_bin=str(bin_dir / "pf-trace"),
                    trace_dir=trace_dir,
                )
                pf_cli_local = PFCliDispatcher(
                    rpc_runner,
                    on_policy_published=_reload_policy_cb,
                    managed_delivery=True,
                )
                dispatcher = _LockedDispatcher(pf_cli_local)
                pf_rpc_server.register_session(session_id, dispatcher)

                def _pf_snap_local() -> str:
                    with dispatcher.lock:
                        raw = format_status_text(rpc_runner.status()).strip()
                    bounded, _ = truncate_head_tail(raw, max_chars=_SNAPSHOT_SECTION_MAX_CHARS)
                    return build_pf_workspace_snapshot(lambda: bounded, board_list_fn=None)

                host_path = os.environ.get("PATH", "/usr/bin:/bin")
                local_env = {
                    "PATH": f"{bin_dir}:{host_path}",
                    "PF_WORKER_ID": worker_id,
                    PF_SESSION_ENV: session_id,
                    PF_RPC_SOCK_ENV: rpc_sock_env_val,
                    PF_WORKSPACE_ROOT_ENV: str(mountpoint),
                    PF_SHARED_DIR_ENV: str(shared_dir),
                }
                base_ws = LocalToolWorkspace(
                    mountpoint,
                    fsop_bin=bin_dir / "pf-fsop",
                    trace_bin=bin_dir / "pf-trace",
                    trace_enabled=True,
                    trace_dir=trace_dir,
                    bash_timeout_sec=bash_timeout_sec,
                    fsop_timeout_sec=fsop_timeout_sec,
                    activity_recorder=tool_runner.recorder,
                    boundary=mounted,
                    snapshot_callback=_pf_snap_local,
                    expose_act_id=True,
                    extra_env=local_env,
                )
                workspace = PFAnnotatedToolWorkspace(base_ws, tool_store, session_id, str(mountpoint))
                attach_cli = getattr(workspace, "attach_cli_dispatcher", None)
                if callable(attach_cli):
                    attach_cli(pf_cli_local)
                snapshot_cb = _pf_snap_local

            start_digest = compute_workspace_digest(mountpoint)
            starting_ws_sha256 = start_digest.tree_sha256
            active_export_root = mountpoint
        else:
            # Git arm: standard Git worktree overlaid identically with `<checkpoint_dir>/workspace/`
            # (or reused in place on `resume=True`).
            git_state_dir = out_dir / GIT_STATE_DIRNAME
            wt_candidate = git_state_dir / "worktrees" / worker_id
            if resume and wt_candidate.is_dir() and (wt_candidate / ".git").exists():
                reused_existing_workspace = True
            bare_repo_dir, worktrees_repo_dir, wt_dir = _setup_git_worktree_from_checkpoint(
                ckpt_dir, manifest, git_state_dir, worker_id=worker_id
            )
            _prepare_git_fork_bin_dir(bin_dir, native_bins, install_git_shim=run_in_docker)

            start_digest = compute_workspace_digest(wt_dir, ignore_git_metadata=True)
            starting_ws_sha256 = start_digest.tree_sha256
            active_export_root = wt_dir

            def _git_snap() -> str:
                proc = _run_host_git(["status", "-s"], cwd=wt_dir, timeout_sec=15.0, check=False)
                raw = (proc.stdout or proc.stderr).strip()
                bounded, _ = truncate_head_tail(raw, max_chars=_SNAPSHOT_SECTION_MAX_CHARS)
                return build_git_workspace_snapshot(lambda: bounded, board_list_fn=None)

            snapshot_cb = _git_snap

            if run_in_docker and effective_image is not None:
                git_rpc_dir = runtime_dir / "git-rpc"
                git_rpc_sock = git_rpc_dir / "git.sock"
                events_log_path = git_state_dir / GIT_EVENTS_FILENAME
                git_rpc_server = GitRpcServer(
                    git_rpc_sock,
                    container_workdir=effective_workdir,
                    events_log_path=events_log_path,
                    bare_repo_dir=bare_repo_dir,
                    git_state_dir=git_state_dir,
                    worktrees_repo_dir=worktrees_repo_dir,
                    run_dir=out_dir,
                    socket_mode=0o666,
                ).start()
                git_rpc_server.register_worker(worker_id, wt_dir)

                effective_user = f"{os.getuid()}:{os.getgid()}" if effective_host_user_fallback else None
                effective_home = "/tmp" if effective_host_user_fallback else None
                if effective_host_user_fallback:
                    runs_as_root = os.getuid() == 0
                elif runtime_info is not None:
                    runs_as_root = runtime_info.uid == 0
                else:
                    runs_as_root = True

                extra_mounts = (
                    MountSpec(source=str(bin_dir), target=CONTAINER_BIN_DIR, read_only=True),
                    MountSpec(source=str(git_rpc_dir), target=GIT_RPC_DIR, read_only=False),
                )
                extra_env = {
                    "PATH": f"{CONTAINER_BIN_DIR}:{image_path}",
                    "PF_WORKER_ID": worker_id,
                    PF_SESSION_ENV: session_id,
                }
                if effective_home is not None:
                    extra_env["HOME"] = effective_home

                if spec is not None and harbor is not None:
                    cname = _fork_container_name("git", effective_run_id, worker_id)
                    container_name_recorded = cname
                    git_fork_ctr_kwargs: dict[str, Any] = {
                        "container_name": cname,
                        "allow_internet": net_cfg.agent_allow_internet,
                        "host_user_fallback": effective_host_user_fallback,
                        "run_id": effective_run_id,
                        "arm": Arm.GIT,
                        "worker_id": worker_id,
                        "session_id": session_id,
                        "extra_mounts": extra_mounts,
                        "extra_env": extra_env,
                        "protect_anti_cheat": bool(ac_mounts),
                        "image": effective_image,
                        "runtime_info": runtime_info,
                    }
                    if _callable_accepts_kwarg(harbor.start_agent_container, "network_policy"):
                        git_fork_ctr_kwargs["network_policy"] = net_cfg.network_policy
                    harbor_ctr = harbor.start_agent_container(
                        spec,
                        wt_dir,
                        **git_fork_ctr_kwargs,
                    )
                    assert harbor_ctr.container_id is not None
                    active_cid = harbor_ctr.container_id
                    if runs_as_root:

                        def _reclaim_cb(
                            container_paths: Sequence[str],
                            _ctr: AgentContainer = harbor_ctr,
                        ) -> bool:
                            return _chown_container_paths_best_effort(_ctr, container_paths, runs_as_root=True)

                        git_rpc_server.register_worker(worker_id, wt_dir, reclaim_ownership=_reclaim_cb)
                else:
                    container_name_recorded = _fork_container_name("git", effective_run_id, worker_id)
                    plain_container_id = _start_plain_fork_container(
                        arm=Arm.GIT,
                        image=effective_image,
                        workspace_mount=wt_dir,
                        bin_dir=bin_dir,
                        rpc_dir=git_rpc_dir,
                        rpc_target_dir=GIT_RPC_DIR,
                        workdir=effective_workdir,
                        run_id=effective_run_id,
                        worker_id=worker_id,
                        session_id=session_id,
                        extra_env=extra_env,
                        user=effective_user,
                        allow_internet=net_cfg.agent_allow_internet,
                    )
                    active_cid = plain_container_id

                workspace = ContainerToolWorkspace(
                    active_cid,
                    workdir=effective_workdir,
                    user=effective_user,
                    home=effective_home,
                    fsop_bin=CONTAINER_FSOP_BIN,
                    trace_bin=CONTAINER_TRACE_BIN,
                    trace_enabled=False,
                    bash_timeout_sec=bash_timeout_sec,
                    fsop_timeout_sec=fsop_timeout_sec,
                    snapshot_callback=_git_snap,
                    allowed_bind_mounts=tuple(m.target for m in ac_mounts),
                )
            else:
                host_path = os.environ.get("PATH", "/usr/bin:/bin")
                workspace = LocalToolWorkspace(
                    wt_dir,
                    fsop_bin=bin_dir / "pf-fsop",
                    trace_bin=bin_dir / "pf-trace",
                    trace_enabled=False,
                    bash_timeout_sec=bash_timeout_sec,
                    fsop_timeout_sec=fsop_timeout_sec,
                    snapshot_callback=_git_snap,
                    extra_env={"PATH": f"{bin_dir}:{host_path}"},
                )

        if not reused_existing_workspace and starting_ws_sha256 != manifest.workspace_tree_sha256:
            warn = IntegrityWarning(
                code=f"{target_arm}_starting_workspace_digest_drift",
                message=f"{target_arm} starting workspace SHA-256 differs from fork_checkpoint_sha256.",
                expected=manifest.workspace_tree_sha256,
                actual=starting_ws_sha256,
            )
            logger.warning("[%s] %s", warn.code, warn.message)
            warnings.append(warn)

        # Build symmetric post-fork recovery context injecting `pf status` (PF) or `git status -s` (Git).
        recovery_snapshot = snapshot_cb()
        post_fork_system = build_post_fork_system_prompt(target_arm)
        post_fork_messages = inject_recovery_snapshot_messages(
            raw_rebuilt_messages,
            summary_text=summary_text,
            workspace_snapshot=recovery_snapshot,
            system_prompt=post_fork_system,
            task_prompt=manifest.task_prompt,
        )
        pinned_task_context = _build_pinned_task_context(manifest.task_prompt)

        def _on_fork_progress(turns: int, total_tokens: int) -> None:
            _write_run_state(
                RunStatus.RUNNING,
                worker_status=WorkerStatus.RUNNING,
                turns=turns,
                total_tokens=total_tokens,
            )

        _write_run_state(RunStatus.RUNNING, worker_status=WorkerStatus.RUNNING)

        # Execute the symmetric post-fork host loop (same `run_session` + Codex 2-level compaction).
        resuming_session = resume and session_db_path.is_file()
        t_start = time.monotonic()
        session_state = run_session(
            session_dir,
            provider,
            workspace,
            task=None,
            initial_messages=(None if resuming_session else post_fork_messages),
            transport=transport,
            wait=wait,
            system=post_fork_system,
            snapshot_callback=snapshot_cb,
            compact_threshold_tokens=compact_threshold_tokens,
            compact_tail_tokens=compact_tail_tokens,
            stop_after_turns=stop_after_turns,
            stop_at_tokens=max_total_tokens,
            wall_timeout_sec=wall_timeout_sec,
            acknowledge_uncertain=acknowledge_uncertain,
            pause_requested=stop_event.is_set,
            pause_reason_fn=lambda: signal_stop_reason[0] if signal_stop_reason else None,
            on_progress=_on_fork_progress,
            git_commit_short=effective_commit,
            pinned_task_context=pinned_task_context,
        )
        post_fork_wall_ms = prev_wall_ms + max(0, round((time.monotonic() - t_start) * 1000.0))

        # Reclaim root-owned passthrough files BEFORE workspace export so host copy never hits EACCES.
        if target_arm == Arm.PF and passthrough_targets and runs_as_root:
            if harbor_ctr is not None:
                _chown_root_owned_best_effort(
                    harbor_ctr,
                    passthrough_targets,
                    runs_as_root=runs_as_root,
                    timeout_sec=5.0,
                )
            elif plain_container_id is not None:
                _chown_root_owned_by_cid_best_effort(
                    plain_container_id,
                    passthrough_targets,
                    runs_as_root=runs_as_root,
                    docker_bin=docker_bin_for_teardown,
                    timeout_sec=5.0,
                )

        # Export final workspace cleanly BEFORE unmounting FUSE / removing container.
        if target_arm == Arm.PF and mounted is not None:
            mounted.freeze()
            copy_workspace_tree(active_export_root, final_ws_dir)
        else:
            copy_workspace_tree(active_export_root, final_ws_dir, exclude_top_level_git=True)
        final_ws_exported = True
    except BaseException:
        with contextlib.suppress(Exception):
            _write_run_state(
                RunStatus.FAILED,
                worker_status=WorkerStatus.FAILED,
                ended_at=utc_now_iso(),
            )
        raise
    finally:
        if in_main:
            with contextlib.suppress(Exception):
                if prev_int is not None:
                    signal.signal(signal.SIGINT, prev_int)
                if prev_term is not None:
                    signal.signal(signal.SIGTERM, prev_term)
        # Strict zero-leak teardown: RPC server -> ephemeral at-base -> container -> FUSE -> stores -> WAL -> temp dirs.
        if pf_rpc_server is not None:
            with contextlib.suppress(Exception):
                pf_rpc_server.stop()
        if git_rpc_server is not None:
            with contextlib.suppress(Exception):
                git_rpc_server.close()
        with at_base_lock:
            stale_at_base = list(at_base_containers)
            at_base_containers.clear()
            stale_at_base_chown = dict(at_base_container_chown)
            at_base_container_chown.clear()
        for ab_ctr in stale_at_base:
            ab_meta = stale_at_base_chown.get(ab_ctr)
            if ab_meta is not None:
                ab_runs_as_root, ab_targets = ab_meta
                with contextlib.suppress(Exception):
                    _chown_root_owned_best_effort(
                        ab_ctr,
                        ab_targets,
                        runs_as_root=ab_runs_as_root,
                        timeout_sec=3.0,
                    )
            with contextlib.suppress(Exception):
                ab_ctr.remove(force=True)
        if harbor_ctr is not None:
            chown_paths = (PF_SHARED_DIR,) if target_arm == Arm.PF else (effective_workdir,)
            with contextlib.suppress(Exception):
                _chown_container_paths_best_effort(
                    harbor_ctr, chown_paths, runs_as_root=runs_as_root, timeout_sec=3.0
                )
            if target_arm == Arm.PF:
                if passthrough_targets:
                    with contextlib.suppress(Exception):
                        _chown_root_owned_best_effort(
                            harbor_ctr,
                            passthrough_targets,
                            runs_as_root=runs_as_root,
                            timeout_sec=5.0,
                        )
                with contextlib.suppress(Exception):
                    _chmod_shared_dir_best_effort(
                        harbor_ctr,
                        allow_other=(run_in_docker and effective_allow_other),
                        fuse_uid=fuse_uid,
                        timeout_sec=3.0,
                    )
            with contextlib.suppress(Exception):
                harbor_ctr.remove(force=True)
        if plain_container_id is not None:
            if target_arm == Arm.PF and passthrough_targets:
                with contextlib.suppress(Exception):
                    _chown_root_owned_by_cid_best_effort(
                        plain_container_id,
                        passthrough_targets,
                        runs_as_root=runs_as_root,
                        docker_bin=docker_bin_for_teardown,
                        timeout_sec=5.0,
                    )
            with contextlib.suppress(Exception):
                _remove_container(plain_container_id)
        if mounted is not None:
            with contextlib.suppress(Exception):
                mounted.stop()
        if tool_store is not None:
            with contextlib.suppress(Exception):
                tool_store.close()
        if rpc_store is not None:
            with contextlib.suppress(Exception):
                rpc_store.close()
        if target_arm == Arm.PF:
            pf_db = out_dir / PF_STATE_DIRNAME / STORE_DB_FILENAME
            if pf_db.is_file():
                with contextlib.suppress(Exception):
                    _checkpoint_sqlite_wal(pf_db)
        if ctl_sock_tmp_dir is not None:
            shutil.rmtree(ctl_sock_tmp_dir, ignore_errors=True)
        if rpc_sock_tmp_dir is not None:
            shutil.rmtree(rpc_sock_tmp_dir, ignore_errors=True)

    # Collect deterministic post-fork turn & token counts from `workers/w1/session.sqlite3`.
    post_fork_turns = int(session_state.get("turns", 0))
    with archive(session_dir) as db:
        post_fork_usage = summarize_session_usage(db)
    post_fork_total_tokens = int(post_fork_usage.total_tokens)

    run_status, pause_reason, worker_status = _resolve_fork_pause_status(session_state)

    # Grade exported final workspace in a clean separate verifier container (only on terminal statuses).
    verification: VerificationResult | None = None
    if final_ws_exported and not skip_verifier and run_status in (RunStatus.COMPLETED, RunStatus.CAP_REACHED):
        if verifier_fn is not None:
            raw_ver = verifier_fn(final_ws_dir)
            if isinstance(raw_ver, VerificationResult):
                verification = raw_ver
            elif raw_ver is not None:
                reward_val = float(raw_ver)
                verification = VerificationResult(
                    reward=reward_val,
                    verified=True,
                    exit_code=0 if reward_val > 0.0 else 1,
                )
        elif spec is not None and harbor is not None and spec.verifier_dockerfile is not None:
            ver_dir = out_dir / VERIFIER_DIRNAME
            verify_kwargs: dict[str, Any] = {
                "log_dir": ver_dir / "logs",
                "allow_internet": bool(net_cfg.verifier_allow_internet),
                "run_id": effective_run_id,
                "arm": target_arm,
            }
            if _callable_accepts_kwarg(harbor.verify_workspace, "network_policy"):
                verify_kwargs["network_policy"] = net_cfg.network_policy
            verification = harbor.verify_workspace(
                spec,
                final_ws_dir,
                **verify_kwargs,
            )
            _atomic_write_text(
                ver_dir / "verification.json",
                json.dumps(
                    {
                        "verification": verification.to_dict(),
                        "outcome_metrics": verification.to_outcome_metrics().to_dict(),
                    },
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
            )

    _persist_fork_run_config(accumulated_wall_ms=post_fork_wall_ms)
    final_run_state = _write_run_state(
        run_status,
        worker_status=worker_status,
        pause_reason=pause_reason,
        turns=post_fork_turns,
        total_tokens=post_fork_total_tokens,
        ended_at=utc_now_iso(),
    )

    # Persist deterministic objective Recovery Tax ledger (ZERO heuristic regex/intent rules).
    recovery_tax = RecoveryTaxLedger(
        run_id=effective_run_id,
        task_slug=task_slug,
        arm=target_arm,
        checkpoint_id=manifest.checkpoint_id,
        fork_checkpoint_sha256=manifest.workspace_tree_sha256,
        post_fork_turns=post_fork_turns,
        post_fork_total_tokens=post_fork_total_tokens,
        post_fork_wall_ms=post_fork_wall_ms,
        reward=verification.reward if verification is not None else None,
    )
    recovery_tax_path = out_dir / RECOVERY_TAX_FILENAME
    _atomic_write_text(recovery_tax_path, recovery_tax.to_json())

    # Persist canonical `summary.json` for read-only swe-watch / ledger symmetry.
    summary, summary_path = write_summary_metrics(
        out_dir,
        run_state=final_run_state,
        verification=verification,
        wall_clock_ms=post_fork_wall_ms,
        extra_warnings=warnings,
    )

    return ForkArmRunResult(
        run_id=effective_run_id,
        task_slug=task_slug,
        arm=target_arm,
        checkpoint_dir=ckpt_dir,
        run_dir=out_dir,
        run_state=final_run_state,
        summary=summary,
        recovery_tax=recovery_tax,
        recovery_tax_path=recovery_tax_path,
        summary_path=summary_path,
        fork_checkpoint_sha256=manifest.workspace_tree_sha256,
        starting_workspace_sha256=starting_ws_sha256,
        recovery_snapshot=recovery_snapshot,
        initial_messages=post_fork_messages,
        session_state=session_state,
        verification=verification,
        warnings=tuple(warnings),
    )


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pf_runner.fork_protocol",
        description="Track B Fork Protocol: silent-prefix checkpoint capture and symmetric Git/PF resume.",
    )
    parser.add_argument(
        "--mode",
        choices=[str(RunMode.SILENT_PREFIX), str(RunMode.RESUME_FORK)],
        default=None,
        help="Execution mode ('silent-prefix' to capture checkpoint; or omit when passing --resume-fork)",
    )
    parser.add_argument(
        "--fork-at-tokens",
        type=int,
        default=None,
        help="Stop silent-prefix and freeze checkpoint once cumulative tokens >= N",
    )
    parser.add_argument(
        "--fork-at-turns",
        type=int,
        default=None,
        help="Stop silent-prefix and freeze checkpoint once completed turns >= M",
    )
    parser.add_argument("--source", default=None, help="Initial workspace directory for silent-prefix")
    parser.add_argument("--task-dir", default=None, help="Harbor task slug or directory for silent-prefix / resume-fork")
    parser.add_argument(
        "--tasks-root",
        default=str(DEFAULT_TASKS_ROOT),
        help=f"Root directory for resolving Harbor task slugs (default: {DEFAULT_TASKS_ROOT})",
    )
    parser.add_argument("--checkpoint-dir", default=None, help="Target checkpoint directory for silent-prefix")
    parser.add_argument("--config", default=None, help="Provider YAML config for silent-prefix")
    parser.add_argument("--task", default=None, help="Task prompt for silent-prefix (or Harbor task slug)")
    parser.add_argument("--docker-image", default=None, help="Optional Docker image for container silent-prefix")
    parser.add_argument("--workdir", default="/workspace", help="Container workdir for Docker silent-prefix")
    parser.add_argument(
        "--network-policy",
        choices=VALID_NETWORK_POLICIES,
        default=DEFAULT_NETWORK_POLICY,
        help=f"Container network policy for silent-prefix (default: {DEFAULT_NETWORK_POLICY})",
    )
    parser.add_argument(
        "--allow-internet",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Explicit override to enable/disable agent container internet access",
    )
    parser.add_argument(
        "--resume-fork",
        default=None,
        help="Path to frozen <checkpoint_dir> to instantiate a Git or PF arm workspace",
    )
    parser.add_argument(
        "--arm",
        choices=[str(Arm.GIT), str(Arm.PF)],
        default=None,
        help="Target arm for --resume-fork ('git' or 'pf')",
    )
    parser.add_argument("--output-dir", default=None, help="Destination directory for --resume-fork arm workspace")
    parser.add_argument(
        "--init-git",
        action="store_true",
        help="Initialize a separate git metadata dir for --arm git without polluting workspace/",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.resume_fork:
        if not args.arm or not args.output_dir:
            parser.error("--resume-fork requires --arm {git,pf} and --output-dir <dir>")
        # For one-shot CLI invocation, materialize cleanly without leaving a background FUSE daemon.
        with closing(
            resume_fork(
                args.resume_fork,
                arm=args.arm,
                output_dir=args.output_dir,
                mount_fuse=False,
                init_separate_git_dir=bool(args.init_git),
            )
        ) as ctx:
            payload: dict[str, Any] = {
                "mode": str(RunMode.RESUME_FORK),
                "arm": str(ctx.arm),
                "output_dir": str(ctx.output_dir),
                "workspace_dir": str(ctx.workspace_dir),
                "workspace_tree_sha256": ctx.workspace_digest.tree_sha256,
                "file_count": ctx.workspace_digest.file_count,
                "warnings": [w.to_dict() for w in ctx.warnings],
            }
            if ctx.arm == Arm.PF:
                payload["store_path"] = str(ctx.store_path)
                payload["session_id"] = ctx.session_id
                payload["prefix_activities"] = len(ctx.query_prefix_activities())
                payload["prefix_events"] = len(ctx.query_prefix_events())
                payload["prefix_drafts"] = len(ctx.query_prefix_drafts())
            print(encode(payload))
        return 0

    if args.mode == str(RunMode.SILENT_PREFIX):
        if not args.checkpoint_dir or not args.config:
            parser.error("--mode silent-prefix requires --checkpoint-dir and --config")
        if not args.source and not args.task_dir:
            parser.error("--mode silent-prefix requires --source or --task-dir")
        if args.source and not args.task_dir and not args.task:
            parser.error("--mode silent-prefix with --source requires --task")
        provider = Provider.load(args.config)
        res = run_silent_prefix(
            source_dir=args.source,
            task_dir=args.task_dir,
            tasks_root=args.tasks_root,
            checkpoint_dir=args.checkpoint_dir,
            provider=provider,
            task=args.task,
            fork_at_tokens=args.fork_at_tokens,
            fork_at_turns=args.fork_at_turns,
            docker_image=args.docker_image,
            container_workdir=args.workdir,
            network_policy=args.network_policy,
            allow_internet=args.allow_internet,
        )
        print(encode(res.manifest.to_dict()))
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
