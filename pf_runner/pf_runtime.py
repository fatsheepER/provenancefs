"""Symmetric ProvenanceFS v2 multi-worker runtime for TB 4.0 evaluation.

Implements the PF experimental arm with strict physical and protocol symmetry to
`pf_runner.git_runtime`:
- Host-managed `Store` (`pf-state/store.sqlite3`) + Btrfs `FICLONE` CAS
  (`pf-state/cas/sha256/...`) seeded from the Harbor task agent image's `WORKDIR`.
- Per-worker real `libfuse3` `MountedSession` bind-mounted at the task's native
  `WORKDIR` (e.g. `/app`) inside each worker's isolated Docker container:
  * When `/etc/fuse.conf` enables `user_allow_other` (and `host_user_fallback=False`),
    mounts with `allow_other=True` (strict `0700` parent dir) and runs containers
    under their image-native `USER`.
  * Otherwise, starts each container first with `--user <host_uid>:<host_gid>` and
    `bind-propagation=rslave`, then mounts `MountedSession(allow_other=False)` so
    the private FUSE view propagates cleanly into container `WORKDIR`.
- Dedicated per-worker `Store` connections for tool execution vs RPC dispatch to
  prevent cross-thread SQLite sharing or nested `bash("pf ...")` lock deadlocks.
- High-SNR passive `pf_context` reminder injection (`FileQueries.before_tool` /
  `after_tool`) on file tools (`read_file`, `edit_file`, `write_file`, `search_files`)
  and traced `bash` tool calls via persisted `pf_activity_reads`/`pf_activity_writes`.
- Clean trunk materialization (`export_trunk`) from the latest PF publication for
  separate Harbor verification and lossless `--resume` reattachment.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import posixpath
import shutil
import signal
import sqlite3
import stat
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Any

from pf_core.cas import try_ficlone
from pf_core.checkpoints import Features, Tree
from pf_core.cli import PFCliDispatcher
from pf_core.cli_format import (
    dedupe_multi_command_receipt_output,
    enforce_receipt_auto_reminder_budget,
    format_cli_error,
    format_status_text,
)
from pf_core.contracts import (
    BOARD_RPC_DIR,
    BOARD_RPC_SOCK,
    BOARD_RPC_SOCK_ENV,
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
    RpcRequestFrame,
    RpcResponseFrame,
)
from pf_core.mount import (
    MountedSession,
    ensure_private_mount_parent,
    is_user_allow_other_enabled,
    send_control_request,
)
from pf_core.observer import MAX_PF_TRACE_SKIP_PREFIXES
from pf_core.policy import PolicySource, load_pf_toml_file
from pf_core.publication import sync_session_overlay
from pf_core.queries import FileQueries
from pf_core.rpc import PFRpcServer
from pf_core.snapshot_view import MountedSnapshot
from pf_core.store import Store, _clone_entry_reflink
from pf_core.trace_stream import new_trace_channel
from pf_core.validation import ValidationRunner
from pf_plugins.harbor.adapter import HarborAdapter, SeedWorkspaceInfo
from pf_plugins.harbor.artifacts import (
    WorkspaceSnapshotResult,
    overlay_step_workdir,
)
from pf_plugins.harbor.artifacts import (
    compute_workspace_manifest_digest as compute_harbor_manifest_digest,
)
from pf_plugins.harbor.docker import AgentContainer, ContainerRunConfig, MountSpec
from pf_plugins.harbor.spec import (
    DEFAULT_NETWORK_POLICY,
    HarborTaskSpec,
    MultiStepSpec,
    resolve_spec_allow_internet,
)
from pf_runner.board import BoardService, FreeCollabBoardService, dispatch_board_cli
from pf_runner.compaction import build_pf_workspace_snapshot, truncate_head_tail
from pf_runner.contracts import (
    BOARD_PROTOCOL_ENV,
    CONTAINER_REVIEW_DIR,
    PF_STATE_DIRNAME,
    WORKERS_DIRNAME,
    Arm,
    BoardProtocol,
    CliExecFamily,
    CliExecResult,
    IntegrityWarning,
    container_prefix_for_run_id,
    utc_now_iso,
)
from pf_runner.delivery_checkpoints import DeliveryCheckpoints
from pf_runner.free_board import FinalizeGateResult, render_free_board_compaction_status
from pf_runner.git_runtime import (
    _DEFAULT_CONTAINER_PATH,
    _chown_container_paths_best_effort,
    inspect_image_default_path,
    is_container_running,
)
from pf_runner.host_archive import CliExecRecorderHub
from pf_runner.host_loop import (
    DEFAULT_BASH_TIMEOUT_SEC,
    DEFAULT_FSOP_TIMEOUT_SEC,
    DEFAULT_HOST_NATIVE_BIN_DIR,
    ContainerToolWorkspace,
)
from pf_runner.level1_prompts import build_level1_workspace_reference
from pf_runner.policy_gen import EFFECTIVE_POLICY_FILENAME, write_effective_policy
from pf_runner.trunk_gate import (
    InFlightWriteTracker,
    RuntimeStepOverlayResult,
    compute_workspace_manifest_digest,
    ensure_tree_readable,
)

logger = logging.getLogger(__name__)

_COMPACTION_SNAPSHOT_SECTION_MAX_CHARS = 8_000
_PF_WRITE_SUBCOMMANDS = frozenset({"publish", "sync", "discard", "note", "run"})
_PASSTHROUGH_DEP_DIRNAMES = frozenset({"node_modules", ".venv", "venv"})
_SHARED_TMP_PREFIX = ".pf-shared-tmp."


def _ensure_shared_dir(
    shared_dir: Path,
    *,
    allow_other: bool,
    recursive_allow_other: bool = False,
) -> Path:
    """Create `pf-state/shared/` with explicit permissions (0o777 for allow_other, 0o755 otherwise)."""
    shared_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(shared_dir, 0o777 if allow_other else 0o755)
    if allow_other and recursive_allow_other:
        for dirpath, dirnames, filenames in os.walk(shared_dir, followlinks=False):
            cur = Path(dirpath)
            for dname in dirnames:
                dp = cur / dname
                if not dp.is_symlink():
                    with contextlib.suppress(OSError):
                        os.chmod(dp, 0o777)
            for fname in filenames:
                fp = cur / fname
                if not fp.is_symlink():
                    with contextlib.suppress(OSError):
                        st_mode = stat.S_IMODE(os.lstat(fp).st_mode)
                        os.chmod(fp, st_mode | 0o666)
    return shared_dir


def _chmod_shared_dir_best_effort(
    container: AgentContainer,
    *,
    allow_other: bool,
    fuse_uid: int | None,
    timeout_sec: float = 3.0,
) -> bool:
    """Best-effort `chmod -R a+rwX PF_SHARED_DIR` inside non-root allow_other containers."""
    if not allow_other or fuse_uid is None:
        return False
    host_uid = os.getuid()
    if fuse_uid == 0 or fuse_uid == host_uid:
        return False
    with contextlib.suppress(Exception):
        res = container.exec(
            ["chmod", "-R", "a+rwX", PF_SHARED_DIR],
            timeout_sec=timeout_sec,
        )
        return not res.timed_out
    return False


def _overlay_shared_dir_to_target(shared_root: Path, target: Path) -> None:
    """Overlay all non-temp entries from `store.shared_dir` onto `target` preserving relative paths and modes."""
    if not shared_root.is_dir():
        return
    dir_modes: list[tuple[Path, int]] = []
    for dirpath, dirnames, filenames in os.walk(shared_root, followlinks=False):
        dirnames.sort()
        filenames.sort()
        cur = Path(dirpath)
        rel_dir = cur.relative_to(shared_root)
        dst_dir = target if rel_dir == Path(".") else (target / rel_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)

        kept_dirs: list[str] = []
        for dname in dirnames:
            if dname.startswith(_SHARED_TMP_PREFIX):
                continue
            sp = cur / dname
            dp = dst_dir / dname
            if sp.is_symlink():
                if dp.exists() or dp.is_symlink():
                    if dp.is_dir() and not dp.is_symlink():
                        shutil.rmtree(dp)
                    else:
                        dp.unlink()
                os.symlink(os.readlink(sp), dp)
            else:
                if dp.is_symlink() or (dp.exists() and not dp.is_dir()):
                    dp.unlink()
                dp.mkdir(parents=True, exist_ok=True)
                with contextlib.suppress(OSError):
                    dir_modes.append((dp, stat.S_IMODE(os.lstat(sp).st_mode)))
                kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in filenames:
            if fname.startswith(_SHARED_TMP_PREFIX):
                continue
            sp = cur / fname
            dp = dst_dir / fname
            dp.parent.mkdir(parents=True, exist_ok=True)
            if dp.exists() or dp.is_symlink():
                if dp.is_dir() and not dp.is_symlink():
                    shutil.rmtree(dp)
                else:
                    dp.unlink()
            if sp.is_symlink():
                os.symlink(os.readlink(sp), dp)
            else:
                st_mode = stat.S_IMODE(os.lstat(sp).st_mode)
                shutil.copy2(sp, dp)
                with contextlib.suppress(OSError):
                    os.chmod(dp, st_mode)

    for dpath, dmode in sorted(dir_modes, key=lambda item: len(item[0].parts), reverse=True):
        with contextlib.suppress(OSError):
            os.chmod(dpath, dmode | 0o700)


def _is_passthrough_dep_entry(rel: str) -> bool:
    """Return True if `rel` is a pre-installed dependency tree eligible for kernel bind-mount passthrough."""
    norm = str(rel).strip().strip("/")
    if not norm or norm == ".":
        return False
    p = PurePosixPath(norm)
    if p.is_absolute() or ".." in p.parts:
        return False
    return p.name in _PASSTHROUGH_DEP_DIRNAMES


def select_passthrough_dep_entries(
    seed_scratch_entries: Sequence[str],
    scratch_root: Path,
) -> tuple[tuple[str, Path], ...]:
    """Select real non-symlink dependency directories eligible for kernel bind-mount passthrough.

    Matches `PurePosixPath(rel).name in _PASSTHROUGH_DEP_DIRNAMES` at any depth (so nested
    `<subproject>/node_modules` is covered, while cleanable dirs like `dist/` are never
    bind-mounted and never hit `EBUSY` on `rm -rf`).
    """
    candidates: list[str] = []
    seen: set[str] = set()
    for raw in seed_scratch_entries:
        cleaned = str(raw).strip().lstrip("/")
        if not cleaned:
            continue
        norm = posixpath.normpath(cleaned)
        if norm in seen or not _is_passthrough_dep_entry(norm):
            continue
        seen.add(norm)
        candidates.append(norm)
    candidates.sort(key=lambda r: (len(PurePosixPath(r).parts), r))
    selected: list[tuple[str, Path]] = []
    selected_paths: list[PurePosixPath] = []
    for rel in candidates:
        p = PurePosixPath(rel)
        if any(p.is_relative_to(anc) for anc in selected_paths):
            continue
        host_src = scratch_root / rel
        if host_src.is_dir() and not host_src.is_symlink():
            selected.append((rel, host_src))
            selected_paths.append(p)
    return tuple(selected)


_select_passthrough_dep_entries = select_passthrough_dep_entries


def build_trace_skip_prefixes(
    workdir: str,
    seed_scratch_entries: Sequence[str],
) -> tuple[str, ...]:
    """Build normalized container absolute paths for `pf-trace --skip-prefix` from `seed_scratch_entries`."""
    norm_workdir = posixpath.normpath(workdir)
    ordered: list[tuple[str, bool]] = []
    seen: set[str] = set()
    for raw in seed_scratch_entries:
        cleaned = str(raw).strip().lstrip("/")
        if not cleaned:
            continue
        norm_rel = posixpath.normpath(cleaned)
        if norm_rel in (".", "..") or norm_rel.startswith("../") or norm_rel.startswith("/"):
            continue
        target = posixpath.normpath(posixpath.join(norm_workdir, norm_rel))
        if target in seen:
            continue
        seen.add(target)
        ordered.append((target, _is_passthrough_dep_entry(norm_rel)))
    if len(ordered) <= MAX_PF_TRACE_SKIP_PREFIXES:
        return tuple(target for target, _ in ordered)
    prioritized = [t for t, is_dep in ordered if is_dep] + [t for t, is_dep in ordered if not is_dep]
    logger.warning(
        "Truncating pf-trace --skip-prefix list from %d to %d entries",
        len(prioritized),
        MAX_PF_TRACE_SKIP_PREFIXES,
    )
    return tuple(prioritized[:MAX_PF_TRACE_SKIP_PREFIXES])


_build_trace_skip_prefixes = build_trace_skip_prefixes


def _chown_root_owned_best_effort(
    container: AgentContainer,
    targets: Sequence[str],
    uid: int | None = None,
    gid: int | None = None,
    *,
    runs_as_root: bool = True,
    timeout_sec: float = 5.0,
) -> bool:
    """Incrementally reclaim root-owned files under `targets` inside `container` before teardown.

    Uses `find <targets> -uid 0 -exec chown -h <uid>:<gid> {} +` so only root-written files
    (e.g. `node_modules/.vite`) are chowned without timing out on ~25k untouched files;
    falls back to `chown -Rh` if `find` fails or is unavailable.
    """
    if not runs_as_root or not targets:
        return False
    eff_uid = os.getuid() if uid is None else int(uid)
    eff_gid = os.getgid() if gid is None else int(gid)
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
    target_owner = f"{eff_uid}:{eff_gid}"
    find_cmd = ["find", *clean_targets, "-uid", "0", "-exec", "chown", "-h", target_owner, "{}", "+"]
    find_timed_out = False
    try:
        res = container.exec(find_cmd, user="0:0", timeout_sec=timeout_sec)
        if res.exit_code == 0 and not res.timed_out:
            return True
        find_timed_out = bool(res.timed_out)
    except Exception:
        pass
    if find_timed_out:
        return False
    with contextlib.suppress(Exception):
        fb = container.exec(
            ["chown", "-Rh", target_owner, *clean_targets],
            user="0:0",
            timeout_sec=timeout_sec,
        )
        return fb.exit_code == 0 and not fb.timed_out
    return False


def _detect_pf_subcommand(argv: Sequence[str]) -> tuple[str, bool, bool]:
    """Return `(subcommand, json_mode, is_help)` skipping global PF flags."""
    json_mode = False
    i = 0
    tokens = [str(t) for t in argv]
    while i < len(tokens) and tokens[i].startswith("-"):
        tok = tokens[i]
        if tok == "--":
            i += 1
            break
        if tok in ("-h", "--help", "-v", "-V", "--version"):
            return "", json_mode, True
        if tok == "--json":
            json_mode = True
            i += 1
        elif tok == "--cwd" and i + 1 < len(tokens):
            i += 2
        elif tok.startswith("--cwd="):
            i += 1
        else:
            return "", json_mode, False
    if i >= len(tokens):
        return "status", json_mode, False
    subcmd = tokens[i]
    is_help = False
    i += 1
    while i < len(tokens):
        tok = tokens[i]
        i += 1
        if tok == "--" or (subcmd == "run" and not tok.startswith("-")):
            break
        if subcmd == "run" and tok in ("--timeout", "--at", "--cwd"):
            i += 1
            continue
        if tok in ("-h", "--help"):
            is_help = True
        elif tok == "--json":
            json_mode = True
    return subcmd, json_mode, is_help


def build_pf_workspace_prompt(
    *,
    protocol: BoardProtocol | str = BoardProtocol.CLAIM_BOARD,
    workers_count: int = 3,
    checkpoint_features: Features | None = None,
) -> str:
    """Workspace reference for the PF arm (`free-collab` Level 1 or legacy `claim-board`)."""
    resolved_proto = (
        protocol
        if isinstance(protocol, BoardProtocol)
        else BoardProtocol(str(protocol).strip().lower())
    )
    if resolved_proto == BoardProtocol.FREE_COLLAB:
        return build_level1_workspace_reference(Arm.PF, workers_count=workers_count, checkpoint_features=checkpoint_features)
    return (
        "Workspace synchronization (PF):\n"
        "- Use `pf` before `[INTEGRATION]`; "
        "never paste file contents into `board note`.\n"
        "- `pf status` (trunk/noted; `--all`: full/silent discards), "
        "`pf publish [paths...] -m \"<msg>\"`, `pf sync`, "
        "`pf discard [paths...] [-m \"<lesson>\"]` (-m dead-end; `rm` scratch), "
        "`pf log [path[@vN]]`, `pf show <path@vN|dN|aN>`, `pf diff`/`pf impact`/`pf check`, "
        "`pf run --at-base -- <cmd>` (read-only; freshness), "
        "`pf run --check -- <cmd>` (track test).\n"
        "- Optional: `pf note <path> \"<caveat>\"` (per-file note, peer read/edit); "
        "`pf.toml` `[scratch] ignore`, `[tests] include`, "
        "`[shared] paths` (live-shared across workers on publish, no merge)."
    )


@dataclass(frozen=True, slots=True)
class _AtBaseExecResult:
    """Container execution result returned by `PFRuntime` `at_base_runner`."""

    returncode: int
    stdout: bytes
    stderr: bytes
    duration_ms: int
    timed_out: bool = False
    cancelled: bool = False


def _at_base_container_name(run_id: str, worker_id: str) -> str:
    """Build a Docker-safe ephemeral `--at-base` container name (`tb4-r<N>-pf-*`, <= 63 chars)."""
    prefix = f"{container_prefix_for_run_id(run_id)}pf-"
    uid8 = uuid.uuid4().hex[:8]
    wid_clean = "".join(ch if (ch.isalnum() or ch in "._-") else "-" for ch in worker_id.lower()).strip("-") or "w"
    suffix = f"-{wid_clean}-atbase-{uid8}"
    run_clean = "".join(ch if (ch.isalnum() or ch in "._-") else "-" for ch in run_id.lower()).strip("-")
    max_run_len = max(1, 63 - len(prefix) - len(suffix))
    run_part = run_clean[:max_run_len].rstrip("-")
    raw = f"{prefix}{run_part}{suffix}" if run_part else f"{prefix}run{suffix}"
    return raw[:63].strip("-")


def _drain_pipe_chunks(stream: Any, chunks: list[bytes]) -> None:
    try:
        while True:
            data = stream.read(65536)
            if not data:
                break
            chunks.append(data)
    finally:
        with contextlib.suppress(OSError):
            stream.close()


def _exec_in_ephemeral_container(
    ctr: AgentContainer,
    argv: Sequence[str],
    *,
    container_cwd: str,
    effective_user: str | None,
    effective_home: str | None,
    extra_env: Mapping[str, str] | None,
    stdin_bytes: bytes | None,
    timeout: float | None,
    cancel_event: threading.Event | None,
    docker_bin: str = "docker",
) -> _AtBaseExecResult:
    """Execute `argv` inside an ephemeral container with bounded stdin, timeout, and cancellation."""
    t0 = time.monotonic()
    if cancel_event is not None and cancel_event.is_set():
        return _AtBaseExecResult(143, b"", b"", 0, timed_out=False, cancelled=True)

    assert ctr.container_id is not None
    docker_cmd: list[str] = [docker_bin, "exec"]
    if stdin_bytes is not None:
        docker_cmd.append("-i")
    docker_cmd.extend(["-w", container_cwd])
    if effective_user is not None:
        docker_cmd.extend(["--user", effective_user])
    merged_exec_env: dict[str, str] = {}
    if effective_home is not None:
        merged_exec_env["HOME"] = effective_home
    if extra_env:
        merged_exec_env.update({str(k): str(v) for k, v in extra_env.items()})
    for key, value in sorted(merged_exec_env.items()):
        docker_cmd.extend(["-e", f"{key}={value}"])
    docker_cmd.append(ctr.container_id)
    docker_cmd.extend(str(part) for part in argv)

    proc = subprocess.Popen(
        docker_cmd,
        stdin=subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )

    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    t_out = threading.Thread(target=_drain_pipe_chunks, args=(proc.stdout, out_chunks), daemon=True)
    t_err = threading.Thread(target=_drain_pipe_chunks, args=(proc.stderr, err_chunks), daemon=True)
    t_out.start()
    t_err.start()

    t_in: threading.Thread | None = None
    if stdin_bytes is not None and proc.stdin is not None:
        def _feed_stdin(pipe: Any, payload: bytes) -> None:
            try:
                pipe.write(payload)
                pipe.flush()
            except (BrokenPipeError, OSError):
                pass
            finally:
                with contextlib.suppress(OSError):
                    pipe.close()

        t_in = threading.Thread(target=_feed_stdin, args=(proc.stdin, stdin_bytes), daemon=True)
        t_in.start()

    deadline = (t0 + float(timeout)) if timeout is not None else None
    timed_out = False
    cancelled = False

    def _abort_exec() -> None:
        # Remove the ephemeral container first so all in-container processes die immediately.
        with contextlib.suppress(Exception):
            ctr.remove(force=True)
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(proc.pid, signal.SIGKILL)
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=2.0)

    try:
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                _abort_exec()
                break
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                timed_out = True
                _abort_exec()
                break
            step = 0.05
            if deadline is not None:
                step = min(step, max(0.005, deadline - now))
            try:
                proc.wait(timeout=step)
            except subprocess.TimeoutExpired:
                continue
    except BaseException:
        if proc.poll() is None:
            _abort_exec()
        raise
    finally:
        if t_in is not None:
            t_in.join(timeout=1.0)
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)

    duration_ms = max(0, round((time.monotonic() - t0) * 1000.0))
    if cancelled:
        rc = 143
    elif timed_out:
        rc = 124
    else:
        rc = int(proc.returncode if proc.returncode is not None else -1)
    return _AtBaseExecResult(
        returncode=rc,
        stdout=b"".join(out_chunks),
        stderr=b"".join(err_chunks),
        duration_ms=duration_ms,
        timed_out=timed_out,
        cancelled=cancelled,
    )


def make_container_at_base_runner(
    *,
    adapter: HarborAdapter | None = None,
    spec: HarborTaskSpec | None = None,
    agent_image: str | None = None,
    pf_state_dir: Path,
    run_id: str,
    worker_id: str,
    session_id: str,
    fuse_uid: int,
    fuse_gid: int,
    effective_user: str | None = None,
    effective_home: str | None = None,
    effective_allow_other: bool = False,
    allow_internet: bool = False,
    ac_mounts: Sequence[MountSpec] = (),
    workdir: str | None = None,
    docker_image: str | None = None,
    docker_bin: str = "docker",
    on_container_created: Callable[[AgentContainer, bool, tuple[str, ...]], None] | None = None,
    on_container_before_remove: Callable[[AgentContainer], None] | None = None,
    on_container_removed: Callable[[AgentContainer], None] | None = None,
) -> Callable[..., _AtBaseExecResult]:
    """Create a standalone container-side `at_base_runner` for `ValidationRunner.run_at_base()`.

    Supports both full Harbor task runs (`spec` + `adapter`) and pure `--docker-image` runs
    (`spec is None`, falling back cleanly to `workdir` and `docker_image` via `ContainerRunConfig`).
    """
    resolved_image = agent_image or docker_image
    if not resolved_image:
        raise ValueError("make_container_at_base_runner requires agent_image or docker_image")

    resolved_workdir = workdir or (spec.workdir if spec is not None else "/workspace")
    resolved_docker_bin = adapter.docker_bin if adapter is not None else docker_bin
    resolved_pf_state_dir = Path(pf_state_dir)
    resolved_ac_mounts = tuple(ac_mounts)

    def _runner(
        *,
        store: Store,
        publication: int,
        argv: Sequence[str],
        command: str,
        cwd: str,
        extra_env: Mapping[str, str] | None = None,
        timeout: float | None = None,
        stdin_bytes: bytes | None = None,
        cancel_event: threading.Event | None = None,
    ) -> _AtBaseExecResult:
        del command  # `argv` is executed directly without extra shell wrapping.
        if cancel_event is not None and cancel_event.is_set():
            return _AtBaseExecResult(143, b"", b"", 0, timed_out=False, cancelled=True)

        runs_as_root = effective_user is None and fuse_uid == 0

        snap_parent = resolved_pf_state_dir / "snapshots-tmp"
        snap_parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(snap_parent, 0o700)
        snap_root = Path(tempfile.mkdtemp(prefix=f"atbase-p{publication}-", dir=snap_parent))
        os.chmod(snap_root, 0o700)
        snap_mp = snap_root / "mnt"
        snap_mp.mkdir(mode=0o755)

        ctr: AgentContainer | None = None
        snap: MountedSnapshot | None = None
        snap_started = False
        at_base_passthrough_rels: list[str] = []
        at_base_passthrough_targets: list[str] = []
        try:
            at_base_extra_mounts: list[MountSpec] = []
            if effective_allow_other and store.seed_scratch_dir.is_dir():
                seed_entries = select_passthrough_dep_entries(
                    store.seed_scratch_entries(),
                    store.seed_scratch_dir,
                )
                if seed_entries:
                    ephemeral_scratch_root = snap_root / "seed_scratch"
                    for rel, seed_src in seed_entries:
                        ephemeral_dst = ephemeral_scratch_root / rel
                        _clone_entry_reflink(seed_src, ephemeral_dst, prefer_reflink=True)
                        target = posixpath.join(resolved_workdir, rel)
                        at_base_extra_mounts.append(
                            MountSpec(source=str(ephemeral_dst), target=target, read_only=False)
                        )
                        at_base_passthrough_rels.append(rel)
                        at_base_passthrough_targets.append(target)

            snap = MountedSnapshot(
                store.path,
                publication,
                snap_mp,
                uid=fuse_uid,
                gid=fuse_gid,
                allow_other=effective_allow_other,
                fallback_to_private=True,
                upper_root=snap_root,
            )

            ctr_env: dict[str, str] = {
                PF_WORKSPACE_ROOT_ENV: resolved_workdir,
            }
            if effective_home is not None:
                ctr_env["HOME"] = effective_home

            at_base_labels = {
                "org.provenancefs.role": "at-base",
                "org.provenancefs.parent-worker-id": worker_id,
            }
            if spec is not None and adapter is not None:
                cfg_kwargs: dict[str, Any] = {
                    "image": resolved_image,
                    "container_name": _at_base_container_name(run_id, worker_id),
                    "allow_internet": allow_internet,
                    "host_user_fallback": not effective_allow_other,
                    "run_id": run_id,
                    "arm": Arm.PF,
                    "worker_id": None,
                    "session_id": session_id,
                    "extra_mounts": tuple(at_base_extra_mounts),
                    "extra_env": ctr_env,
                    "anti_cheat_mounts": resolved_ac_mounts,
                    "workspace_bind_propagation": None if effective_allow_other else "rslave",
                }
                if effective_user is not None:
                    cfg_kwargs["user_override"] = effective_user
                cfg = adapter.build_agent_container_config(spec, snap_mp, **cfg_kwargs)
                cfg = replace(cfg, workdir=resolved_workdir, extra_labels=at_base_labels)
            else:
                fallback_user = (
                    effective_user
                    if effective_user is not None
                    else (None if effective_allow_other else f"{os.getuid()}:{os.getgid()}")
                )
                cfg = ContainerRunConfig(
                    image=resolved_image,
                    container_name=_at_base_container_name(run_id, worker_id),
                    workdir=resolved_workdir,
                    workspace_mount=snap_mp.resolve(),
                    workspace_bind_propagation=None if effective_allow_other else "rslave",
                    allow_internet=allow_internet,
                    user=fallback_user,
                    env=ctr_env,
                    extra_mounts=resolved_ac_mounts + tuple(at_base_extra_mounts),
                    run_id=run_id,
                    arm=Arm.PF,
                    worker_id=None,
                    session_id=session_id,
                    extra_labels=at_base_labels,
                )

            if effective_allow_other:
                snap.start()
                snap_started = True
                if cancel_event is not None and cancel_event.is_set():
                    return _AtBaseExecResult(143, b"", b"", 0, timed_out=False, cancelled=True)
                for rel in at_base_passthrough_rels:
                    with contextlib.suppress(PermissionError):
                        (snap_mp / rel).mkdir(parents=True, exist_ok=True)
                exec_cwd_host = snap_mp if cwd == "." else (snap_mp / cwd)
                try:
                    if not exec_cwd_host.is_dir():
                        raise FileNotFoundError(
                            f"directory does not exist in publication #{publication}: {cwd}"
                        )
                except PermissionError:
                    # Container native UID (e.g. root) may traverse a 0700 dir unreadable by host UID.
                    pass
                ctr = AgentContainer(cfg, docker_bin=resolved_docker_bin)
                if on_container_created is not None:
                    on_container_created(ctr, runs_as_root, tuple(at_base_passthrough_targets))
                ctr.start()
            else:
                ctr = AgentContainer(cfg, docker_bin=resolved_docker_bin)
                if on_container_created is not None:
                    on_container_created(ctr, runs_as_root, tuple(at_base_passthrough_targets))
                ctr.start()
                if cancel_event is not None and cancel_event.is_set():
                    return _AtBaseExecResult(143, b"", b"", 0, timed_out=False, cancelled=True)
                snap.start()
                snap_started = True
                exec_cwd_host = snap_mp if cwd == "." else (snap_mp / cwd)
                try:
                    if not exec_cwd_host.is_dir():
                        raise FileNotFoundError(
                            f"directory does not exist in publication #{publication}: {cwd}"
                        )
                except PermissionError:
                    # Container native UID (e.g. root) may traverse a 0700 dir unreadable by host UID.
                    pass

            if cancel_event is not None and cancel_event.is_set():
                return _AtBaseExecResult(143, b"", b"", 0, timed_out=False, cancelled=True)

            container_cwd = (
                resolved_workdir if cwd == "." else posixpath.join(resolved_workdir, cwd)
            )
            return _exec_in_ephemeral_container(
                ctr,
                argv,
                container_cwd=container_cwd,
                effective_user=effective_user,
                effective_home=effective_home,
                extra_env=extra_env,
                stdin_bytes=stdin_bytes,
                timeout=timeout,
                cancel_event=cancel_event,
                docker_bin=resolved_docker_bin,
            )
        finally:
            # Always reclaim root-owned files on passthrough mounts and remove container
            # BEFORE unmounting FUSE (critical for rslave mounts!).
            if ctr is not None:
                if at_base_passthrough_targets:
                    _chown_root_owned_best_effort(
                        ctr,
                        at_base_passthrough_targets,
                        runs_as_root=runs_as_root,
                        timeout_sec=3.0,
                    )
                if on_container_before_remove is not None:
                    with contextlib.suppress(Exception):
                        on_container_before_remove(ctr)
                with contextlib.suppress(Exception):
                    ctr.remove(force=True)
                if on_container_removed is not None:
                    on_container_removed(ctr)
            if snap_started and snap is not None:
                with contextlib.suppress(Exception):
                    snap.stop()
            shutil.rmtree(snap_root, ignore_errors=True)

    return _runner


def _short_control_sock_path(preferred: Path) -> tuple[Path, Path | None]:
    """Ensure Linux AF_UNIX control socket paths stay under 96 bytes."""
    if len(os.fsencode(str(preferred))) < 96:
        preferred.parent.mkdir(parents=True, exist_ok=True)
        return preferred, None
    tmp_dir = Path(tempfile.mkdtemp(prefix="pf-ctl-"))
    os.chmod(tmp_dir, 0o700)
    return tmp_dir / "ctl.sock", tmp_dir


def _prepare_pf_bin_dir(target_dir: Path, native_bin_dir: Path) -> None:
    """Populate read-only container bin dir for PF arm (`pf`, `board`, `pf-fsop`, `pf-trace`)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    for name in ("pf", "board", "pf-fsop", "pf-trace"):
        src = native_bin_dir / name
        if not src.is_file():
            raise FileNotFoundError(f"Required C11 static binary missing: {src}. Run `make -C native all` first.")
        dst = target_dir / name
        shutil.copy2(src, dst)
        os.chmod(dst, 0o755)


def _pf_rpc_subcommand_label(argv: Sequence[str], subcmd: str, is_help: bool) -> str:
    """Return canonical subcommand label for host PF RPC execution evidence."""
    if subcmd and is_help:
        return f"{subcmd}:help"
    if subcmd:
        return subcmd
    if is_help:
        for tok in argv:
            if tok == "--":
                break
            if tok in ("-v", "-V", "--version"):
                return "version"
            if tok in ("-h", "--help"):
                return "help"
        return "help"
    return "bare"


class _LockedDispatcher:
    """Serialize RPC requests targeting a single worker's dedicated `Store` connection."""

    def __init__(
        self,
        dispatcher: PFCliDispatcher,
        *,
        lock: threading.RLock | None = None,
        frozen_event: threading.Event | None = None,
        freeze_reason_fn: Callable[[], str] | None = None,
        worker_id: str | None = None,
        on_trunk_publish: Callable[[str, str, str], None] | None = None,
        write_tracker: InFlightWriteTracker | None = None,
        publish_order_lock: threading.Lock | None = None,
        on_trunk_writes_drained: Callable[[str], None] | None = None,
        current_trunk_version_fn: Callable[[], str] | None = None,
        cli_recorder: CliExecRecorderHub | None = None,
    ) -> None:
        self._dispatcher = dispatcher
        self.lock = lock if lock is not None else threading.RLock()
        self._frozen_event = frozen_event
        self._freeze_reason_fn = freeze_reason_fn
        self._worker_id = worker_id
        self._on_trunk_publish = on_trunk_publish
        self._write_tracker = write_tracker
        self._publish_order_lock = publish_order_lock
        self._on_trunk_writes_drained = on_trunk_writes_drained
        self._current_trunk_version_fn = current_trunk_version_fn
        self._cli_recorder = cli_recorder

    def _latest_session_pub_id(self) -> int:
        row = self._dispatcher.store.db.execute(
            "SELECT COALESCE(MAX(id), 0) FROM publications WHERE session = ?",
            (self._dispatcher.session,),
        ).fetchone()
        return int(row[0] or 0) if row is not None else 0

    def dispatch_request(
        self,
        req: RpcRequestFrame,
        *,
        cancel_event: threading.Event | None = None,
    ) -> RpcResponseFrame:
        subcmd, json_mode, is_help = _detect_pf_subcommand(req.argv)
        subcmd_label = _pf_rpc_subcommand_label(req.argv, subcmd, is_help)
        is_publish = subcmd == "publish" and not is_help
        actor = self._worker_id or req.worker_id or req.session_id or self._dispatcher.session
        recorder = self._cli_recorder
        inv = (
            recorder.begin_invocation(
                family=str(CliExecFamily.PF),
                subcommand=subcmd_label,
                worker_id=actor,
                attempt_id=req.attempt_id,
            )
            if recorder is not None
            else None
        )
        rec_result: CliExecResult = CliExecResult.ERROR
        rec_exit_code: int | None = None

        write_op_id: str | None = None
        latest_published_ver: str | None = None
        try:
            if is_publish and self._write_tracker is not None:
                write_op_id, reject_reason = self._write_tracker.begin_write(actor, "publish")
                if write_op_id is None:
                    reason = (
                        reject_reason
                        or (self._freeze_reason_fn() if self._freeze_reason_fn is not None else "trunk_frozen")
                        or "trunk_frozen"
                    )
                    msg = f"pf {subcmd}: rejected because trunk is frozen ({reason})"
                    rec_result = CliExecResult.REJECTED
                    rec_exit_code = 1
                    if json_mode:
                        return RpcResponseFrame(
                            exit_code=1,
                            stdout=format_cli_error(msg, json_mode=True),
                        )
                    return RpcResponseFrame(
                        exit_code=1,
                        stderr=f"{msg}\n",
                    )

            pub_lock_ctx: Any = (
                self._publish_order_lock
                if (is_publish and self._publish_order_lock is not None)
                else contextlib.nullcontext()
            )
            with pub_lock_ctx, self.lock:
                if (
                    write_op_id is None
                    and self._frozen_event is not None
                    and self._frozen_event.is_set()
                    and subcmd in _PF_WRITE_SUBCOMMANDS
                    and not is_help
                ):
                    reason = (
                        self._freeze_reason_fn()
                        if self._freeze_reason_fn is not None
                        else "trunk_frozen"
                    ) or "trunk_frozen"
                    msg = f"pf {subcmd}: rejected because trunk is frozen ({reason})"
                    rec_result = CliExecResult.REJECTED
                    rec_exit_code = 1
                    if json_mode:
                        return RpcResponseFrame(
                            exit_code=1,
                            stdout=format_cli_error(msg, json_mode=True),
                        )
                    return RpcResponseFrame(
                        exit_code=1,
                        stderr=f"{msg}\n",
                    )
                track_publish = is_publish and self._on_trunk_publish is not None
                pub_before = 0
                if track_publish:
                    try:
                        pub_before = self._latest_session_pub_id()
                    except Exception:
                        logger.warning(
                            "PFRuntime failed to query pre-publish id for session %s",
                            self._dispatcher.session,
                            exc_info=True,
                        )
                resp = self._dispatcher.dispatch_request(req, cancel_event=cancel_event)
                rec_exit_code = int(resp.exit_code)
                if resp.cancelled or (
                    cancel_event is not None and cancel_event.is_set() and resp.exit_code in (130, 143)
                ):
                    rec_result = CliExecResult.CANCELLED
                elif resp.exit_code == 0:
                    rec_result = CliExecResult.OK
                else:
                    rec_result = CliExecResult.NONZERO
                if track_publish and resp.exit_code == 0 and self._on_trunk_publish is not None:
                    pub_row = None
                    try:
                        pub_row = self._dispatcher.store.db.execute(
                            "SELECT id, reason FROM publications WHERE session = ? AND id > ? ORDER BY id DESC LIMIT 1",
                            (self._dispatcher.session, pub_before),
                        ).fetchone()
                    except Exception:
                        logger.warning(
                            "PFRuntime failed to query post-publish id for session %s",
                            self._dispatcher.session,
                            exc_info=True,
                        )
                    if pub_row is not None:
                        pub_id = int(pub_row[0])
                        pub_reason = str(pub_row[1] or "")
                        latest_published_ver = f"pub:{pub_id}"
                        try:
                            # Recorded BEFORE removing write_op_id from tracker (global lock order).
                            self._on_trunk_publish(actor, latest_published_ver, pub_reason)
                        except Exception:
                            logger.warning(
                                "PFRuntime on_trunk_publish callback failed for %s (pub:%d)",
                                actor,
                                pub_id,
                                exc_info=True,
                            )
                return resp
        finally:
            if write_op_id is not None and self._write_tracker is not None:
                drained = self._write_tracker.end_write(write_op_id)
                if drained and self._on_trunk_writes_drained is not None:
                    latest = latest_published_ver
                    if not latest and self._current_trunk_version_fn is not None:
                        with contextlib.suppress(Exception):
                            latest = self._current_trunk_version_fn()
                    try:
                        self._on_trunk_writes_drained(latest or "")
                    except Exception:
                        logger.warning(
                            "PFRuntime on_trunk_writes_drained callback failed for %s",
                            actor,
                            exc_info=True,
                        )
            # Strictly OUTSIDE `pub_lock_ctx` and `self.lock` so recorder never waits inside trunk lock.
            if recorder is not None and inv is not None:
                recorder.finish_invocation(
                    inv,
                    result=rec_result,
                    exit_code=rec_exit_code,
                )


class _CallContextActivityRecorder:
    """Thin activity-recorder wrapper binding `scope.act_id` -> active `(logical_id, call_id)` for PF RPCs."""

    def __init__(
        self,
        inner: Any,
        *,
        worker_id: str,
        cli_recorder: CliExecRecorderHub,
        call_ctx: threading.local,
    ) -> None:
        self._inner = inner
        self._worker_id = str(worker_id)
        self._cli_recorder = cli_recorder
        self._call_ctx = call_ctx

    def begin_activity(self, *args: Any, **kwargs: Any) -> Any:
        scope = self._inner.begin_activity(*args, **kwargs)
        act_id = getattr(scope, "act_id", None)
        lid = getattr(self._call_ctx, "logical_id", None)
        cid = getattr(self._call_ctx, "call_id", None)
        if act_id and lid and cid:
            self._cli_recorder.bind_call_context(self._worker_id, str(act_id), str(lid), str(cid))
            active_ids = getattr(self._call_ctx, "active_attempt_ids", None)
            if isinstance(active_ids, list):
                active_ids.append(str(act_id))
        return scope

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class PFAnnotatedToolWorkspace:
    """Thin wrapper injecting gated `pf_context` passive reminders on PF file tools and traced `bash` calls."""

    def __init__(
        self,
        inner: ContainerToolWorkspace,
        store: Store,
        session_id: str,
        workdir: str,
        *,
        worker_id: str | None = None,
        cli_recorder: CliExecRecorderHub | None = None,
        call_ctx: threading.local | None = None,
        cli_dispatcher: PFCliDispatcher | None = None,
    ) -> None:
        self._inner = inner
        self._store = store
        self._session_id = session_id
        self._workdir = workdir
        self._worker_id = str(worker_id or session_id)
        self._cli_recorder = cli_recorder
        self._cli_dispatcher = cli_dispatcher
        self._queries = FileQueries(store, session_id)
        self._call_ctx = call_ctx if call_ctx is not None else threading.local()
        self.identity = {**inner.identity, "arm": "pf", "pf_session_id": session_id}

    def attach_cli_dispatcher(self, cli_dispatcher: PFCliDispatcher | None) -> None:
        self._cli_dispatcher = cli_dispatcher
        if cli_dispatcher is not None and self._queries.pending_notices is not None:
            cli_dispatcher.bind_pending_notices(self._queries.pending_notices)

    def bind_notice_delivery(self, pending: list[dict[str, Any]]) -> Callable:
        self._queries.pending_notices = pending
        if self._cli_dispatcher is not None:
            self._cli_dispatcher.bind_pending_notices(pending)
        return self._queries.confirm_notices

    def mark_notices_selected(
        self,
        pending: list[dict[str, Any]],
        *,
        logical_id: str | None = None,
        attempt_id: int | None = None,
    ) -> None:
        self._queries.mark_notices_selected(pending, logical_id=logical_id, attempt_id=attempt_id)

    def set_call_context(self, *, logical_id: str | None = None, call_id: str | None = None) -> None:
        """Bind deterministic `(logical_id, call_id)` for anchoring `pf_notice_deliveries` and RPC evidence."""
        self._call_ctx.logical_id = logical_id
        self._call_ctx.call_id = call_id

    def compaction_status(self) -> str:
        return self._inner.compaction_status()

    def configure_cancellation(
        self,
        *,
        cancel_event: threading.Event | None = None,
        wall_deadline: float | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        cfg = getattr(self._inner, "configure_cancellation", None)
        if callable(cfg):
            try:
                cfg(cancel_event=cancel_event, wall_deadline=wall_deadline, clock=clock)
            except TypeError:
                cfg(cancel_event=cancel_event, wall_deadline=wall_deadline)

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        touch = None
        try:
            touch = self._queries.before_tool(name, arguments, root=self._workdir)
        except Exception:
            logger.debug("PF before_tool hook failed for %s", name, exc_info=True)
        active_attempt_ids: list[str] = []
        self._call_ctx.active_attempt_ids = active_attempt_ids
        try:
            receipt = self._inner.call(name, arguments)
        finally:
            self._call_ctx.active_attempt_ids = None
            if self._cli_recorder is not None:
                for act_id in active_attempt_ids:
                    self._cli_recorder.unbind_call_context(self._worker_id, act_id)
        if isinstance(receipt, dict):
            lid = getattr(self._call_ctx, "logical_id", None)
            cid = getattr(self._call_ctx, "call_id", None)
            try:
                receipt = self._queries.after_tool(touch, receipt, logical_id=lid, call_id=cid)
            except Exception:
                logger.debug("PF after_tool hook failed for %s", name, exc_info=True)
            if name == "bash":
                if isinstance(receipt.get("output"), str) and (
                    "STALE TESTS" in receipt["output"] or "STALE ARTIFACTS" in receipt["output"]
                ):
                    deduped_out = dedupe_multi_command_receipt_output(receipt["output"])
                    bounded_out = enforce_receipt_auto_reminder_budget(
                        deduped_out,
                        pf_context=str(receipt.get("pf_context") or ""),
                    )
                    if bounded_out != receipt["output"]:
                        receipt = {**receipt, "output": bounded_out}
                act_id = receipt.get("act_id")
                if isinstance(act_id, str) and act_id.strip():
                    try:
                        stale_events = self._store.stale_notice_events_for_attempt(
                            self._session_id, act_id.strip()
                        )
                    except Exception:
                        stale_events = []
                    if stale_events and self._queries.pending_notices is not None:
                        eids = [str(ev["event_id"]) for ev in stale_events if ev.get("event_id")]
                        if eids:
                            self._queries.pending_notices.append(
                                {
                                    "channel": "stale_notice",
                                    "session": self._session_id,
                                    "logical_id": lid,
                                    "call_id": cid,
                                    "attempt_id": act_id.strip(),
                                    "event_ids": eids,
                                    "targets": [
                                        t for ev in stale_events for t in (ev.get("targets") or ())
                                    ],
                                    "text": "",
                                    "keys": [],
                                }
                            )
        return receipt


@dataclass
class PFWorkerHandle:
    """Live runtime handle for one PF-arm worker container, FUSE mount, and Store connections."""

    worker_id: str
    session_id: str
    mountpoint: Path
    mounted: MountedSession
    container: AgentContainer
    container_name: str
    workspace: PFAnnotatedToolWorkspace
    compaction_snapshot: Callable[[], str]
    tool_store: Store
    rpc_store: Store
    rpc_runner: ValidationRunner
    ctl_sock_tmp_dir: Path | None = None
    docker_bin: str = "docker"
    runs_as_root: bool = False
    allow_other: bool = False
    fuse_uid: int | None = None
    passthrough_targets: tuple[str, ...] = ()
    rpc_lock: threading.RLock = field(default_factory=threading.RLock)

    def is_container_alive(self) -> bool:
        return is_container_running(self.container.container_id or self.container_name, docker_bin=self.docker_bin)


def parse_pf_trunk_version(version: str) -> int:
    """Parse a PF trunk version string (`pub:<id>` or `<id>`) into an integer publication ID."""
    clean = str(version or "").strip()
    if clean.startswith("pub:"):
        clean = clean[4:].strip()
    if not clean.isdigit():
        raise ValueError(f"invalid PF trunk version {version!r} (expected 'pub:<int>')")
    pub_id = int(clean)
    if pub_id < 0:
        raise ValueError(f"invalid PF trunk version {version!r}")
    return pub_id


def materialize_pf_trunk(
    store_db_path: Path,
    dest_dir: Path,
    *,
    publication: int | None = None,
    include_shared_dir: bool | None = None,
) -> Path:
    """Materialize the authoritative PF trunk publication cleanly to a host directory.

    When `publication` is explicitly pinned, `include_shared_dir` defaults to `False`
    so mutable shared directory entries are never overlaid onto an immutable snapshot.
    """
    target = Path(dest_dir).resolve()
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)
    if not store_db_path.is_file():
        return target

    effective_include_shared = (publication is None) if include_shared_dir is None else bool(include_shared_dir)

    with Store(store_db_path) as store:
        if publication is None:
            row = store.db.execute("SELECT MAX(id) FROM publications").fetchone()
            if row is None or row[0] is None:
                return target
            pub_id = int(row[0])
        else:
            pub_id = int(publication)

        entries = store.publication_snapshot(pub_id)
        dir_modes: list[tuple[Path, int]] = []
        for entry in entries:
            rel = str(entry["path"]).lstrip("/")
            if not rel:
                continue
            dst = target / rel
            mode = int(entry["mode"])
            if stat.S_ISDIR(mode):
                dst.mkdir(parents=True, exist_ok=True)
                dir_modes.append((dst, stat.S_IMODE(mode)))
            elif stat.S_ISLNK(mode):
                dst.parent.mkdir(parents=True, exist_ok=True)
                link_target = store.read_version_bytes(int(entry["version_id"])).decode(
                    "utf-8", errors="surrogateescape"
                )
                if dst.exists() or dst.is_symlink():
                    dst.unlink()
                os.symlink(link_target, dst)
            elif stat.S_ISREG(mode):
                dst.parent.mkdir(parents=True, exist_ok=True)
                store.copy_version_to_file(entry, dst, writable=True)

        for dpath, dmode in sorted(dir_modes, key=lambda item: len(item[0].parts), reverse=True):
            with contextlib.suppress(OSError):
                os.chmod(dpath, dmode | 0o700)

        if effective_include_shared and store.shared_dir.is_dir():
            _overlay_shared_dir_to_target(store.shared_dir, target)

    return target


def _query_pf_trunk_version(store_db_path: Path) -> str | None:
    """Best-effort read-only lookup of latest `pub:<id>` from `store.sqlite3`."""
    if not store_db_path.is_file():
        return None
    with contextlib.suppress(sqlite3.Error):
        conn = sqlite3.connect(f"file:{store_db_path.resolve()}?mode=ro", uri=True, timeout=2.0)
        try:
            row = conn.execute("SELECT MAX(id) FROM publications").fetchone()
            if row is not None and row[0] is not None:
                return f"pub:{int(row[0])}"
        finally:
            conn.close()
    return None


def _validate_step_workdir_containment(step: MultiStepSpec) -> Path | None:
    """Validate `step.workdir_dir` exists and does not escape `step.step_dir`."""
    raw_workdir = step.workdir_dir
    if raw_workdir is None or not (raw_workdir.exists() or raw_workdir.is_symlink()):
        return None
    step_root = step.step_dir.resolve()
    source_root = raw_workdir.resolve()
    if source_root != step_root and step_root not in source_root.parents:
        raise ValueError(f"step workdir {raw_workdir!r} escapes step directory {step_root!r}")
    if not source_root.is_dir():
        raise ValueError(f"step workdir is not a directory: {raw_workdir!r}")
    return source_root


_REFLINK_MIN_BYTES = 4096
_SMALL_COPY_MAX_BYTES = 65536


def copy_regular_file_reflink(
    src: Path,
    dst: Path,
    *,
    mode: int | None = None,
    mtime_ns: int | None = None,
    size_bytes: int | None = None,
    prefer_reflink: bool = True,
) -> bool:
    """Copy a regular file using Btrfs `FICLONE` when beneficial (`>= 4 KiB`), else lossless copy.

    Skips `FICLONE` on `< 4 KiB` files (Btrfs inline metadata extents cannot share physical
    extents and incur ioctl overhead) and avoids 1 MiB buffer allocation for small files.
    Never hardlinks mutable files. Returns `True` when `FICLONE` succeeded, `False` on copy.
    """
    sz = int(os.lstat(src).st_size) if size_bytes is None else int(size_bytes)
    cloned = False
    if sz == 0:
        with dst.open("wb"):
            pass
    elif prefer_reflink and sz >= _REFLINK_MIN_BYTES:
        with src.open("rb") as f_src, dst.open("wb") as f_dst:
            if try_ficlone(f_src.fileno(), f_dst.fileno()):
                cloned = True
            elif sz <= _SMALL_COPY_MAX_BYTES:
                f_dst.write(f_src.read())
            else:
                shutil.copyfileobj(f_src, f_dst, length=min(sz, 1024 * 1024))
    else:
        with src.open("rb") as f_src, dst.open("wb") as f_dst:
            if sz <= _SMALL_COPY_MAX_BYTES:
                f_dst.write(f_src.read())
            else:
                shutil.copyfileobj(f_src, f_dst, length=min(sz, 1024 * 1024))
    if mode is not None:
        with contextlib.suppress(OSError):
            os.chmod(dst, mode)
    if mtime_ns is not None:
        with contextlib.suppress(OSError):
            os.utime(dst, ns=(mtime_ns, mtime_ns))
    return cloned


def materialize_pf_session(
    store_db_path: Path,
    session_id: str,
    dest_dir: Path,
    *,
    exclude_top_level_git: bool = True,
    frozen: Tree | None = None,
) -> WorkspaceSnapshotResult:
    """Materialize a live PF session snapshot (Tier 1/2 + Tier 3 scratch) without reading via FUSE.

    Reading directly from `Store` avoids host-side `EACCES` on container-owned `0600`/`0700`
    files under `allow_other=True` FUSE mounts while producing a deterministic
    `WorkspaceSnapshotResult` compatible with `snapshot_workspace_clean`.
    """
    target = Path(dest_dir).resolve()
    if target.exists() or target.is_symlink():
        if target.is_dir() and not target.is_symlink():
            shutil.rmtree(target)
        else:
            target.unlink()
    target.mkdir(parents=True, exist_ok=True)

    if not store_db_path.is_file():
        digest = compute_harbor_manifest_digest(target, exclude_top_level_git=exclude_top_level_git)
        return WorkspaceSnapshotResult(
            snapshot_dir=target,
            file_count=0,
            total_bytes=0,
            manifest_digest=digest,
            excluded_top_level_git=False,
        )

    excluded_git = False
    with Store(store_db_path) as store:
        entries = (
            store.snapshot(session_id)
            if frozen is None
            else [
                {
                    "path": e.path,
                    "mode": e.original_mode,
                    "sha256": e.sha256,
                    "size": e.size,
                    "tier": e.tier,
                    "target": e.target,
                    "version_id": e.version_id,
                }
                for e in frozen.entries.values()
            ]
        )
        dir_modes: list[tuple[Path, int]] = []
        tracked_non_dir_paths: set[str] = set()
        for entry in entries:
            rel = str(entry["path"]).lstrip("/")
            if not rel:
                continue
            if exclude_top_level_git and (rel == ".git" or rel.startswith(".git/")):
                excluded_git = True
                continue
            dst = target / rel
            mode = int(entry["mode"])
            if stat.S_ISDIR(mode):
                dst.mkdir(parents=True, exist_ok=True)
                dir_modes.append((dst, stat.S_IMODE(mode)))
            elif stat.S_ISLNK(mode):
                tracked_non_dir_paths.add(rel)
                dst.parent.mkdir(parents=True, exist_ok=True)
                link_target = os.fsdecode(entry["target"] if frozen else store.read_version_bytes(int(entry["version_id"])))
                if dst.exists() or dst.is_symlink():
                    dst.unlink()
                os.symlink(link_target, dst)
            elif stat.S_ISREG(mode):
                tracked_non_dir_paths.add(rel)
                dst.parent.mkdir(parents=True, exist_ok=True)
                store.copy_version_to_file(entry, dst, writable=True)
                with contextlib.suppress(OSError):
                    os.chmod(dst, stat.S_IMODE(mode) | 0o400)

        scratch_root = store.session_scratch_dir(session_id)
        if scratch_root.is_dir():
            for dirpath, dirnames, filenames in os.walk(scratch_root, followlinks=False):
                cur_dir = Path(dirpath)
                rel_dir = cur_dir.relative_to(scratch_root)
                rel_dir_posix = "" if str(rel_dir) == "." else rel_dir.as_posix()

                kept_dirs: list[str] = []
                for dname in sorted(dirnames):
                    sub_rel = f"{rel_dir_posix}/{dname}" if rel_dir_posix else dname
                    if exclude_top_level_git and not rel_dir_posix and dname == ".git":
                        excluded_git = True
                        continue
                    sub_path = cur_dir / dname
                    dst_sub = target / sub_rel
                    if sub_path.is_symlink():
                        if sub_rel in tracked_non_dir_paths:
                            continue
                        dst_sub.parent.mkdir(parents=True, exist_ok=True)
                        if dst_sub.exists() or dst_sub.is_symlink():
                            dst_sub.unlink()
                        os.symlink(os.readlink(sub_path), dst_sub)
                        continue
                    if sub_rel in tracked_non_dir_paths:
                        continue
                    dst_sub.mkdir(parents=True, exist_ok=True)
                    with contextlib.suppress(OSError):
                        os.chmod(dst_sub, (os.lstat(sub_path).st_mode & 0o7777) | 0o700)
                    kept_dirs.append(dname)
                dirnames[:] = kept_dirs

                for fname in sorted(filenames):
                    file_rel = f"{rel_dir_posix}/{fname}" if rel_dir_posix else fname
                    if exclude_top_level_git and not rel_dir_posix and fname == ".git":
                        excluded_git = True
                        continue
                    if file_rel in tracked_non_dir_paths:
                        continue
                    src_file = cur_dir / fname
                    dst_file = target / file_rel
                    st = os.lstat(src_file)
                    if stat.S_ISLNK(st.st_mode):
                        dst_file.parent.mkdir(parents=True, exist_ok=True)
                        if dst_file.exists() or dst_file.is_symlink():
                            dst_file.unlink()
                        os.symlink(os.readlink(src_file), dst_file)
                    elif stat.S_ISREG(st.st_mode):
                        try:
                            dst_file.parent.mkdir(parents=True, exist_ok=True)
                            if dst_file.is_symlink() or dst_file.is_file():
                                dst_file.unlink()
                            copy_regular_file_reflink(
                                src_file,
                                dst_file,
                                mode=stat.S_IMODE(st.st_mode) | 0o400,
                                mtime_ns=st.st_mtime_ns,
                                size_bytes=st.st_size,
                                prefer_reflink=True,
                            )
                        except PermissionError:
                            continue

        for dpath, dmode in sorted(dir_modes, key=lambda item: len(item[0].parts), reverse=True):
            with contextlib.suppress(OSError):
                os.chmod(dpath, dmode | 0o700)

    file_count = 0
    total_bytes = 0
    for dirpath, dirnames, filenames in os.walk(target, followlinks=False):
        cur_dir = Path(dirpath)
        kept_dirs = []
        for dname in sorted(dirnames):
            sub_path = cur_dir / dname
            if sub_path.is_symlink():
                file_count += 1
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs
        for fname in sorted(filenames):
            fpath = cur_dir / fname
            st = os.lstat(fpath)
            if stat.S_ISLNK(st.st_mode):
                file_count += 1
            elif stat.S_ISREG(st.st_mode):
                file_count += 1
                total_bytes += int(st.st_size)

    digest = compute_harbor_manifest_digest(target, exclude_top_level_git=exclude_top_level_git)
    return WorkspaceSnapshotResult(
        snapshot_dir=target,
        file_count=file_count,
        total_bytes=total_bytes,
        manifest_digest=digest,
        excluded_top_level_git=excluded_git,
    )


def _pf_publication_matches_manifest(store: Store, pub_id: int, manifest: Any) -> bool:
    """Return True iff tracked entries of `manifest` match `store.publication_snapshot(pub_id)`."""
    if not manifest.entries:
        return True
    policy = store.resolve_policy(session=None)
    snap_by_path: dict[str, dict[str, Any]] = {
        str(entry["path"]): entry for entry in store.publication_snapshot(int(pub_id))
    }
    for entry in manifest.entries:
        rel = entry.path
        if entry.kind == "symlink":
            sym_mode = stat.S_IFLNK | 0o777
            if policy.is_shared(rel, mode=sym_mode) or policy.is_scratch(rel, mode=sym_mode):
                continue
            live = snap_by_path.get(rel)
            if live is None or not stat.S_ISLNK(int(live["mode"])):
                return False
            want_sha = hashlib.sha256(os.fsencode(entry.target or "")).hexdigest()
            if live.get("sha256") != want_sha:
                return False
            continue
        mode_int = int(entry.mode, 8) if isinstance(entry.mode, str) and entry.mode else (0o755 if entry.executable else 0o644)
        reg_mode = stat.S_IFREG | mode_int
        if policy.is_shared(rel, mode=reg_mode) or policy.is_scratch(rel, mode=reg_mode):
            continue
        live = snap_by_path.get(rel)
        if live is None or not stat.S_ISREG(int(live["mode"])):
            return False
        if bool(stat.S_IMODE(int(live["mode"])) & 0o111) != bool(entry.executable):
            return False
        if live.get("sha256") != entry.sha256:
            return False
    return True


def _find_existing_pf_step_overlay_pub(
    store: Store,
    *,
    reason: str,
    manifest: Any,
) -> int | None:
    """Locate an already-landed system `step_workdir_overlay` publication matching `manifest`."""
    rows = store.db.execute(
        """
        SELECT id FROM publications
        WHERE session IS NULL
          AND origin = 'step_workdir_overlay'
          AND reason = ?
        ORDER BY id DESC
        LIMIT 8
        """,
        (reason,),
    ).fetchall()
    for row in rows:
        pub_id = int(row[0])
        if _pf_publication_matches_manifest(store, pub_id, manifest):
            return pub_id
    return None


def _extract_conflict_path(item: Any) -> str:
    if isinstance(item, Mapping):
        return str(item.get("path") or "")
    return str(item or "")


def _collect_pf_session_conflict_evidence(
    store: Store,
    session_id: str,
    manifest: Any,
    *,
    source_root: Path,
    conflict_paths: Sequence[Any] = (),
) -> list[dict[str, Any]]:
    """Build structured conflict evidence from a PF session's colliding private drafts."""
    from pf_runner.step_workspace import build_file_conflict_evidence

    entry_map = manifest.entry_map
    rows = store.db.execute(
        """
        SELECT c.path, c.version, c.base, v.mode, v.sha256
        FROM changes c
        JOIN versions v ON v.id = c.version
        WHERE c.session = ?
        ORDER BY c.path ASC
        """,
        (session_id,),
    ).fetchall()
    draft_by_path = {str(r[0]): r for r in rows}

    explicit_conflict_paths: set[str] = set()
    candidate_paths: list[str] = []
    seen: set[str] = set()
    for p in conflict_paths:
        sp = _extract_conflict_path(p)
        if sp and sp not in seen:
            seen.add(sp)
            explicit_conflict_paths.add(sp)
            candidate_paths.append(sp)
    for p in sorted(entry_map.keys()):
        if p in draft_by_path and p not in seen:
            seen.add(p)
            candidate_paths.append(p)

    evidence_list: list[dict[str, Any]] = []
    for rel in candidate_paths:
        entry = entry_map.get(rel)
        draft_row = draft_by_path.get(rel)
        local_bytes: bytes | None = None
        local_sym: str | None = None
        baseline_sha: str | None = None
        if draft_row is not None:
            ver_id = int(draft_row[1])
            base_id = draft_row[2]
            ver_mode = int(draft_row[3])
            if base_id is not None:
                brow = store.db.execute("SELECT sha256 FROM versions WHERE id = ?", (int(base_id),)).fetchone()
                if brow is not None and brow[0]:
                    baseline_sha = str(brow[0])
            raw_local: bytes | None = None
            with contextlib.suppress(Exception):
                raw_local = store.read_version_bytes(ver_id)
            if stat.S_ISLNK(ver_mode) and raw_local is not None:
                local_sym = os.fsdecode(raw_local)
            else:
                local_bytes = raw_local

        overlay_bytes: bytes | None = None
        overlay_sym: str | None = None
        if entry is not None:
            if entry.kind == "symlink":
                overlay_sym = entry.target
            else:
                with contextlib.suppress(OSError):
                    overlay_bytes = (source_root / rel).read_bytes()
        # Skip if local draft already equals overlay verbatim and wasn't explicitly flagged by reconcile
        if rel not in explicit_conflict_paths and entry is not None:
            if entry.kind == "symlink" and local_sym == overlay_sym:
                continue
            if (
                entry.kind == "file"
                and local_bytes is not None
                and hashlib.sha256(local_bytes).hexdigest() == entry.sha256
            ):
                continue

        evidence_list.append(
            build_file_conflict_evidence(
                rel_path=rel,
                reason="pf_draft_conflict",
                local_bytes=local_bytes,
                local_symlink_target=local_sym,
                overlay_bytes=overlay_bytes,
                overlay_symlink_target=overlay_sym,
                baseline_sha256=baseline_sha,
            )
        )
    return evidence_list


def _inspect_stub_mountpoint_collisions(
    mountpoint: Path,
    manifest: Any,
    *,
    source_root: Path,
    baseline_snap: Mapping[str, Mapping[str, Any]],
    known_baseline_entries: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Diff/check a non-mounted local PF stub directory for local edits before mirroring overlay entries."""
    from pf_runner.step_workspace import build_file_conflict_evidence, entry_matches_path_on_disk

    collisions: list[dict[str, Any]] = []
    for entry in manifest.entries:
        if entry_matches_path_on_disk(mountpoint, entry):
            continue
        dst = mountpoint / entry.path
        if not (dst.exists() or dst.is_symlink()):
            continue

        local_bytes: bytes | None = None
        local_sym: str | None = None
        local_exec: bool | None = None
        if dst.is_symlink():
            with contextlib.suppress(OSError):
                local_sym = os.readlink(dst)
        elif dst.is_file():
            with contextlib.suppress(OSError):
                local_bytes = dst.read_bytes()
                local_exec = bool(stat.S_IMODE(os.lstat(dst).st_mode) & 0o111)
        else:
            collisions.append(build_file_conflict_evidence(rel_path=entry.path, reason="type_mismatch"))
            continue

        base_entry = baseline_snap.get(entry.path)
        baseline_sha: str | None = str(base_entry["sha256"]) if (base_entry and base_entry.get("sha256")) else None
        if base_entry is not None:
            b_mode = int(base_entry["mode"])
            if stat.S_ISLNK(b_mode) and local_sym is not None:
                if hashlib.sha256(os.fsencode(local_sym)).hexdigest() == baseline_sha:
                    continue
            elif (
                stat.S_ISREG(b_mode)
                and local_bytes is not None
                and hashlib.sha256(local_bytes).hexdigest() == baseline_sha
                and local_exec == bool(stat.S_IMODE(b_mode) & 0o111)
            ):
                continue

        if known_baseline_entries is not None and entry.path in known_baseline_entries:
            prev = known_baseline_entries[entry.path]
            if prev.get("kind") == "symlink" and local_sym is not None and local_sym == prev.get("target"):
                continue
            if (
                prev.get("kind") == "file"
                and local_bytes is not None
                and hashlib.sha256(local_bytes).hexdigest() == prev.get("sha256")
                and local_exec == bool(prev.get("executable", False))
            ):
                continue

        overlay_bytes: bytes | None = None
        overlay_sym: str | None = None
        if entry.kind == "symlink":
            overlay_sym = entry.target
        else:
            with contextlib.suppress(OSError):
                overlay_bytes = (source_root / entry.path).read_bytes()

        collisions.append(
            build_file_conflict_evidence(
                rel_path=entry.path,
                reason="colliding_local_edit" if base_entry is not None else "untracked_collision",
                local_bytes=local_bytes,
                local_symlink_target=local_sym,
                overlay_bytes=overlay_bytes,
                overlay_symlink_target=overlay_sym,
                baseline_sha256=baseline_sha,
            )
        )
    return collisions


def apply_single_pf_step_workdir(
    step: MultiStepSpec,
    *,
    store_db_path: Path,
    session_id: str,
    mountpoint: Path | None = None,
    mounted: Any = None,
    rpc_lock: Any = None,
    reload_policy_cb: Callable[[], Any] | None = None,
    host_task_policy_path: Path | str | None = None,
    manifest: Any = None,
    target_baseline: str | None = None,
    worker_ids: Sequence[str] | None = None,
    isolated_workers: Collection[str] = (),
    preserve_local_edits: bool = False,
    known_baseline_entries: Mapping[str, Mapping[str, Any]] | None = None,
    run_dir: Path | None = None,
    on_trunk_landed: Callable[..., None] | None = None,
    on_member_synced: Callable[[str, Mapping[str, Any]], None] | None = None,
) -> RuntimeStepOverlayResult:
    """Apply a Multi-step-SWE step's `workdir/` onto an N=1 PF store and active session.

    - Inspects `publications` BEFORE committing: if this step's `origin="step_workdir_overlay"`
      publication already landed prior to a crash, adopts it with ZERO duplicate publication.
    - When `preserve_local_edits=True`, checks session drafts (and stub mountpoint when not
      FUSE-mounted) first, preserves colliding local edits untouched (never wiping the tree),
      and saves structured conflict evidence.
    - When `preserve_local_edits=False` (legacy direct unit calls), uses MT-01 `force_paths`
      overwrite semantics preserving all unrelated unpublished drafts and full PF history.
    """
    from pf_runner.step_workspace import (
        MemberSyncStatus,
        WorkspacePrepStatus,
        apply_single_manifest_entry,
        entry_matches_path_on_disk,
        scan_step_workdir_manifest,
        write_conflict_evidence_file,
    )

    _ = worker_ids, isolated_workers
    trunk_before = _query_pf_trunk_version(store_db_path)
    eff_baseline = target_baseline or trunk_before
    eff_manifest = manifest if manifest is not None else scan_step_workdir_manifest(step, skip_gitkeep=True, skip_git=True)
    source_root = _validate_step_workdir_containment(step)
    if source_root is None or not eff_manifest.has_overlay:
        return RuntimeStepOverlayResult(
            step_index=step.index,
            step_name=step.name,
            applied=False,
            skipped_files=eff_manifest.skipped_files,
            trunk_version_before=eff_baseline,
            trunk_version_after=trunk_before or eff_baseline,
            trunk_advanced=False,
            status=str(WorkspacePrepStatus.NOT_REQUIRED),
        )

    step_reason = f"step({step.index}): overlay workdir for {step.name}"
    lock_ctx: Any = rpc_lock if rpc_lock is not None else contextlib.nullcontext()
    with lock_ctx:
        if mounted is not None and callable(getattr(mounted, "freeze", None)):
            with contextlib.suppress(Exception):
                mounted.freeze()

        trunk_adopted = False
        trunk_advanced = False
        policy_changed = False
        applied_files: tuple[str, ...] = tuple(e.path for e in eff_manifest.entries)
        overwritten_files: tuple[str, ...] = ()
        skipped_files: tuple[str, ...] = eff_manifest.skipped_files
        tracked_paths: tuple[str, ...] = ()
        pub_before = eff_baseline
        pub_after = trunk_before or eff_baseline
        target_pub_int = 0
        member_rec: dict[str, Any] = {}
        conflict_ev_map: dict[str, str] = {}
        synced_out: tuple[str, ...] = ()
        unsynced_out: tuple[str, ...] = ()

        with Store(store_db_path, host_task_policy=host_task_policy_path) as store:
            old_basis = int(store.session(session_id)["basis"])
            baseline_snap: dict[str, dict[str, Any]] = {
                str(e["path"]): e for e in store.publication_snapshot(old_basis)
            }

            existing_pub_id = _find_existing_pf_step_overlay_pub(
                store,
                reason=step_reason,
                manifest=eff_manifest,
            )
            if existing_pub_id is not None:
                trunk_adopted = True
                trunk_advanced = False
                target_pub_int = existing_pub_id
                pub_after = f"pub:{existing_pub_id}"
                tracked_paths = tuple(e.path for e in eff_manifest.entries)
            else:
                overlay = store.commit_trunk_overlay(
                    source_root,
                    reason=step_reason,
                    origin="step_workdir_overlay",
                    skip_gitkeep=True,
                    skip_git=True,
                )
                pub_before = (
                    f"pub:{overlay.publication_before}"
                    if overlay.publication_before is not None
                    else eff_baseline
                )
                pub_after = (
                    f"pub:{overlay.publication_after}"
                    if overlay.publication_after is not None
                    else pub_before
                )
                target_pub_int = int(overlay.publication_after or overlay.publication_before or 0)
                trunk_advanced = bool(overlay.trunk_advanced)
                trunk_adopted = not trunk_advanced
                policy_changed = bool(overlay.policy_changed)
                applied_files = overlay.applied_files
                overwritten_files = overlay.overwritten_files
                skipped_files = overlay.skipped_files
                tracked_paths = overlay.tracked_paths
                if not overlay.applied:
                    return RuntimeStepOverlayResult(
                        step_index=step.index,
                        step_name=step.name,
                        applied=False,
                        applied_files=(),
                        overwritten_files=(),
                        skipped_files=overlay.skipped_files,
                        trunk_version_before=pub_before,
                        trunk_version_after=pub_after,
                        trunk_advanced=False,
                        status=str(WorkspacePrepStatus.NOT_REQUIRED),
                    )

            if on_trunk_landed is not None:
                on_trunk_landed(
                    trunk_before=eff_baseline,
                    trunk_after=pub_after,
                    trunk_advanced=trunk_advanced,
                    trunk_adopted=trunk_adopted,
                )

            cur_basis = int(store.session(session_id)["basis"])
            is_stub_dir = bool(mountpoint is not None and mountpoint.is_dir() and not os.path.ismount(mountpoint))
            already_synced_basis = bool(target_pub_int > 0 and cur_basis >= target_pub_int)

            if preserve_local_edits:
                collisions: list[dict[str, Any]] = []
                session_conflict = False
                if not already_synced_basis:
                    sync_res = sync_session_overlay(
                        store,
                        session_id,
                        force_paths=(),
                        boundary=None,
                    )
                    if sync_res.state not in ("synced", "up_to_date") or sync_res.conflicts:
                        session_conflict = True
                        collisions.extend(
                            _collect_pf_session_conflict_evidence(
                                store,
                                session_id,
                                eff_manifest,
                                source_root=source_root,
                                conflict_paths=sync_res.conflicts,
                            )
                        )

                if is_stub_dir and mountpoint is not None:
                    stub_collisions = _inspect_stub_mountpoint_collisions(
                        mountpoint,
                        eff_manifest,
                        source_root=source_root,
                        baseline_snap=baseline_snap,
                        known_baseline_entries=known_baseline_entries,
                    )
                    existing_c_paths = {str(c.get("path") or "") for c in collisions}
                    for sc in stub_collisions:
                        if str(sc.get("path") or "") not in existing_c_paths:
                            collisions.append(sc)
                            existing_c_paths.add(str(sc.get("path") or ""))
                    if not session_conflict:
                        colliding_set = {str(c.get("path") or "") for c in collisions}
                        for entry in eff_manifest.entries:
                            if entry.path in colliding_set:
                                continue
                            if not entry_matches_path_on_disk(mountpoint, entry):
                                apply_single_manifest_entry(source_root, mountpoint, entry)

                if collisions:
                    c_paths = sorted({str(c.get("path") or "") for c in collisions if c.get("path")})
                    ev_path: str | None = None
                    if run_dir is not None:
                        ev_path = write_conflict_evidence_file(
                            run_dir,
                            step_index=step.index,
                            step_name=step.name,
                            worker_id=session_id,
                            arm=str(Arm.PF),
                            target_trunk_version=pub_after,
                            conflicts=collisions,
                        )
                        conflict_ev_map[session_id] = ev_path
                    member_rec = {
                        "worker_id": session_id,
                        "status": str(MemberSyncStatus.CONFLICT_PRESERVED),
                        "target_trunk_version": pub_after,
                        "synced_at": utc_now_iso(),
                        "adopted": already_synced_basis,
                        "preserved_local_edits": c_paths,
                        "conflict_paths": c_paths,
                        "conflict_evidence_path": ev_path,
                        "conflict_summary": {"count": len(collisions), "paths": c_paths},
                    }
                    unsynced_out = (session_id,)
                    synced_out = ()
                else:
                    member_rec = {
                        "worker_id": session_id,
                        "status": str(MemberSyncStatus.SYNCED),
                        "target_trunk_version": pub_after,
                        "synced_at": utc_now_iso(),
                        "adopted": already_synced_basis,
                        "preserved_local_edits": [],
                        "conflict_paths": [],
                        "conflict_evidence_path": None,
                    }
                    synced_out = (session_id,)
                    unsynced_out = ()
            else:
                sync_session_overlay(
                    store,
                    session_id,
                    force_paths=tracked_paths,
                    boundary=None,
                )
                if is_stub_dir and mountpoint is not None:
                    overlay_step_workdir(step, mountpoint, skip_git=True)
                member_rec = {
                    "worker_id": session_id,
                    "status": str(MemberSyncStatus.SYNCED),
                    "target_trunk_version": pub_after,
                    "synced_at": utc_now_iso(),
                    "adopted": already_synced_basis,
                    "preserved_local_edits": [],
                    "conflict_paths": [],
                    "conflict_evidence_path": None,
                }
                synced_out = (session_id,)
                unsynced_out = ()

            if on_member_synced is not None:
                on_member_synced(session_id, member_rec)

        if policy_changed:
            if reload_policy_cb is not None:
                with contextlib.suppress(Exception):
                    reload_policy_cb()
            elif mounted is not None and getattr(mounted, "control_sock", None) is not None:
                with contextlib.suppress(OSError, ValueError, RuntimeError):
                    send_control_request(mounted.control_sock, {"op": "reload_policy"}, timeout=2.0)

    return RuntimeStepOverlayResult(
        step_index=step.index,
        step_name=step.name,
        applied=True,
        applied_files=applied_files,
        overwritten_files=overwritten_files,
        skipped_files=skipped_files,
        trunk_version_before=eff_baseline,
        trunk_version_after=pub_after,
        trunk_advanced=trunk_advanced,
        synced_workers=synced_out,
        unsynced_workers=unsynced_out,
        status=str(WorkspacePrepStatus.COMMITTED),
        trunk_adopted=trunk_adopted,
        member_sync={session_id: member_rec},
        conflict_evidence=conflict_ev_map,
    )


class PFRuntime:
    """Symmetric ProvenanceFS v2 arm runtime managing Store, FUSE views, containers, and PFRpcServer."""

    arm: Arm = Arm.PF

    def __init__(
        self,
        *,
        run_dir: Path,
        run_id: str,
        spec: HarborTaskSpec,
        adapter: HarborAdapter,
        board: BoardService | FreeCollabBoardService,
        board_rpc_dir: Path,
        allow_internet: bool | None = None,
        network_policy: str = DEFAULT_NETWORK_POLICY,
        host_user_fallback: bool | None = None,
        host_task_policy_path: Path | str | None = None,
        native_bin_dir: Path = DEFAULT_HOST_NATIVE_BIN_DIR,
        bash_timeout_sec: float = DEFAULT_BASH_TIMEOUT_SEC,
        fsop_timeout_sec: float = DEFAULT_FSOP_TIMEOUT_SEC,
        agent_image: str | None = None,
        enable_shared_dir: bool | None = None,
        cli_recorder: CliExecRecorderHub | None = None,
        checkpoint_features: Features | None = None,
    ) -> None:
        self.run_dir = Path(run_dir).resolve()
        self.run_id = run_id
        self.spec = spec
        self.adapter = adapter
        self.board = board
        self.board_rpc_dir = Path(board_rpc_dir).resolve()
        self.network_policy = network_policy
        self._cli_recorder = cli_recorder
        self.allow_internet = bool(
            resolve_spec_allow_internet(
                spec,
                "agent",
                network_policy=network_policy,
                allow_internet=allow_internet,
            )
        )
        allow_other_avail = is_user_allow_other_enabled()
        self.host_user_fallback = (not allow_other_avail) if host_user_fallback is None else bool(host_user_fallback)
        self.effective_allow_other = allow_other_avail and (not self.host_user_fallback)
        self.host_task_policy_path = Path(host_task_policy_path).resolve() if host_task_policy_path else None
        self.effective_policy_path = self.run_dir / EFFECTIVE_POLICY_FILENAME
        self._active_policy_path: Path | None = self.host_task_policy_path
        self.native_bin_dir = Path(native_bin_dir).resolve()
        self.bash_timeout_sec = float(bash_timeout_sec)
        self.fsop_timeout_sec = float(fsop_timeout_sec)
        is_free_board = getattr(self.board, "protocol_mode", None) == BoardProtocol.FREE_COLLAB
        self.shared_dir_enabled: bool = (not is_free_board) if enable_shared_dir is None else bool(enable_shared_dir)
        self.policy_warnings: list[IntegrityWarning] = []

        self.pf_state_dir = self.run_dir / PF_STATE_DIRNAME
        self.store_db_path = self.pf_state_dir / STORE_DB_FILENAME
        self.seed_dir = self.pf_state_dir / "seed"
        self.mounts_dir = self.pf_state_dir / "mounts"
        self.shared_dir = self.pf_state_dir / SHARED_DIRNAME

        self.runtime_dir = self.run_dir / "runtime"
        self.bin_dir = self.runtime_dir / "bin"
        self.delivery = DeliveryCheckpoints(self.store_db_path, self.run_id, self.spec.slug, features=checkpoint_features)
        self._private_rpc: dict[str, PFRpcServer] = {}
        self.pf_rpc_dir = self.runtime_dir / "pf-rpc"
        self.pf_rpc_sock = self.pf_rpc_dir / "pf.sock"
        self.review_root_dir = self.runtime_dir / "review"

        self._agent_image: str | None = agent_image
        self._image_path: str = _DEFAULT_CONTAINER_PATH
        self._seed_info: SeedWorkspaceInfo | None = None
        self._rpc_server: PFRpcServer | None = None
        self._lock = threading.RLock()
        self._write_tracker = InFlightWriteTracker()
        self._publish_order_lock = threading.Lock()
        self._freeze_lock = threading.Lock()
        self._trunk_frozen = threading.Event()
        self._freeze_reason: str = ""
        self._closed = False
        self._workers: dict[str, PFWorkerHandle] = {}
        self._at_base_containers: set[AgentContainer] = set()
        self._at_base_container_chown: dict[AgentContainer, tuple[bool, tuple[str, ...]]] = {}
        self._at_base_container_workers: dict[AgentContainer, str] = {}
        self._container_cpu_ms_by_worker: dict[str, int] = {}

    def _record_container_cpu(self, worker_id: str, container: AgentContainer, *, docker_bin: str) -> None:
        lock = getattr(self, "_lock", None)
        if lock is not None:
            with lock:
                if getattr(container, "_cpu_collected", False):
                    return
                container._cpu_collected = True  # type: ignore[attr-defined]
        else:
            if getattr(container, "_cpu_collected", False):
                return
            container._cpu_collected = True  # type: ignore[attr-defined]
        from pf_runner.ledger import collect_container_cpu_ms

        cid = getattr(container, "container_id", None) or getattr(container, "name", None)
        ms = collect_container_cpu_ms(cid, docker_bin=docker_bin)
        if ms is not None:
            if lock is not None:
                with lock:
                    cpu_map = getattr(self, "_container_cpu_ms_by_worker", None)
                    if not isinstance(cpu_map, dict):
                        cpu_map = {}
                        self._container_cpu_ms_by_worker = cpu_map
                    cpu_map[worker_id] = cpu_map.get(worker_id, 0) + ms
            else:
                cpu_map = getattr(self, "_container_cpu_ms_by_worker", None)
                if not isinstance(cpu_map, dict):
                    cpu_map = {}
                    self._container_cpu_ms_by_worker = cpu_map
                cpu_map[worker_id] = cpu_map.get(worker_id, 0) + ms

    def collected_container_cpu_ms(self) -> dict[str, int]:
        """Return cumulative collected container CPU ms per worker (including `--at-base` containers)."""
        lock = getattr(self, "_lock", None)
        if lock is not None:
            with lock:
                cpu_map = getattr(self, "_container_cpu_ms_by_worker", None)
                return dict(cpu_map) if isinstance(cpu_map, dict) else {}
        cpu_map = getattr(self, "_container_cpu_ms_by_worker", None)
        return dict(cpu_map) if isinstance(cpu_map, dict) else {}

    def freeze_trunk(self, reason: str = "frozen", *, pinned_version: str = "") -> None:
        """Immediately reject all further PF write RPCs (`publish`, `sync`, `discard`, `note`, `run`)."""
        tracker = getattr(self, "_write_tracker", None)
        if tracker is not None:
            tracker.freeze(reason, pinned_version=pinned_version)
        with self._freeze_lock:
            if not self._trunk_frozen.is_set():
                self._freeze_reason = str(reason or "frozen")
                self._trunk_frozen.set()

    def unfreeze_trunk(self) -> None:
        """Clear trunk freeze (used on B-line Multi-step-SWE step transitions)."""
        tracker = getattr(self, "_write_tracker", None)
        if tracker is not None:
            tracker.unfreeze()
        with self._freeze_lock:
            self._freeze_reason = ""
            self._trunk_frozen.clear()

    def in_flight_trunk_writes(self) -> tuple[dict[str, Any], ...]:
        """Return currently active trunk-mutating PF publish RPCs."""
        return self._write_tracker.active_writes()

    def wait_in_flight_writes_drained(self, timeout_sec: float = 5.0) -> bool:
        """Wait for all already-admitted in-flight PF trunk publishes to drain."""
        return self._write_tracker.wait_until_drained(timeout_sec)

    def acquire_finalize_gate(self) -> FinalizeGateResult:
        """Atomically block new PF publishes and read authoritative `pub:<id>` if 0 writes are in flight."""
        return self._write_tracker.acquire_finalize_gate(self.current_trunk_version)

    def release_finalize_gate(self) -> None:
        """Release a pending finalize gate if board finalize validation rejected."""
        self._write_tracker.release_finalize_gate()

    @property
    def is_trunk_frozen(self) -> bool:
        tracker = getattr(self, "_write_tracker", None)
        return self._trunk_frozen.is_set() or (tracker is not None and tracker.is_frozen)

    @property
    def freeze_reason(self) -> str:
        tracker = getattr(self, "_write_tracker", None)
        with self._freeze_lock:
            return self._freeze_reason or (tracker.freeze_reason if tracker is not None else "")

    def workspace_prompt(self) -> str:
        proto = getattr(self.board, "protocol_mode", BoardProtocol.CLAIM_BOARD)
        return build_pf_workspace_prompt(protocol=proto, checkpoint_features=self.delivery.features)

    def _audit_disabled_shared_policy(self) -> None:
        """Record a clear warning if `[shared]` is explicitly configured while disabled in free-collab mode."""
        if self.shared_dir_enabled:
            return
        configured_sources: list[str] = []
        candidates: list[tuple[str, Path | None, PolicySource]] = [
            ("host_task_policy", self.host_task_policy_path, PolicySource.HOST_TASK),
            ("repo_pf_toml", (self.seed_dir / "pf.toml") if self.seed_dir.is_dir() else None, PolicySource.REPO_PF_TOML),
        ]
        for label, path, source in candidates:
            if path is None or not path.is_file():
                continue
            with contextlib.suppress(Exception):
                layer = load_pf_toml_file(path, source=source)
                if layer.shared_paths or layer.replace_shared_paths:
                    configured_sources.append(f"{label}:{list(layer.shared_paths)}")
        if configured_sources:
            warn = IntegrityWarning(
                code="pf_shared_disabled_in_free_collab",
                message=(
                    "PF [shared] mount and export overlay are disabled in free-collab mode; "
                    f"explicit [shared] config ({'; '.join(configured_sources)}) was stripped from effective policy "
                    "and all deliverables must go through versioned trunk publications."
                ),
                expected="shared_disabled",
                actual="; ".join(configured_sources),
            )
            logger.warning("%s", warn.message)
            self.policy_warnings.append(warn)

    def _init_store(self, worker_ids: Sequence[str]) -> None:
        self.pf_state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.pf_state_dir, 0o700)
        self.mounts_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.mounts_dir, 0o700)

        if self._agent_image is None:
            self._agent_image = self.adapter.ensure_agent_image(self.spec)
        self._image_path = inspect_image_default_path(self._agent_image, docker_bin=self.adapter.docker_bin)

        if not self.store_db_path.is_file():
            if not self.seed_dir.exists():
                self._seed_info = self.adapter.extract_seed_workspace(
                    self.spec, self.seed_dir, image=self._agent_image
                )
            else:
                runtime_info = self.adapter.inspect_agent_runtime(self._agent_image, workdir=self.spec.workdir)
                ac_mounts = self.adapter.prepare_anti_cheat_mounts(runtime_info)
                self._seed_info = SeedWorkspaceInfo(
                    dest_dir=self.seed_dir,
                    image=self._agent_image,
                    workdir=self.spec.workdir,
                    runtime_info=runtime_info,
                    extracted_entries=0,
                    skipped_protected_relpaths=(),
                    anti_cheat_mounts=ac_mounts,
                )
            self._audit_disabled_shared_policy()
            self._active_policy_path = write_effective_policy(
                self.effective_policy_path,
                spec=self.spec,
                seed_dir=self.seed_dir,
                user_policy_path=self.host_task_policy_path,
                strip_shared=not self.shared_dir_enabled,
            )
            store = Store.initialize(
                self.store_db_path,
                self.seed_dir,
                origin=f"tb4:{self.spec.slug}",
                host_task_policy=self._active_policy_path,
            )
            try:
                for wid in worker_ids:
                    store.dispatch(wid, worker_id=wid)
            finally:
                store.close()
        else:
            runtime_info = self.adapter.inspect_agent_runtime(self._agent_image, workdir=self.spec.workdir)
            ac_mounts = self.adapter.prepare_anti_cheat_mounts(runtime_info)
            self._seed_info = SeedWorkspaceInfo(
                dest_dir=self.seed_dir,
                image=self._agent_image,
                workdir=self.spec.workdir,
                runtime_info=runtime_info,
                extracted_entries=0,
                skipped_protected_relpaths=(),
                anti_cheat_mounts=ac_mounts,
            )
            self._audit_disabled_shared_policy()
            if self.effective_policy_path.is_file():
                self._active_policy_path = self.effective_policy_path
            elif self.seed_dir.is_dir():
                self._active_policy_path = write_effective_policy(
                    self.effective_policy_path,
                    spec=self.spec,
                    seed_dir=self.seed_dir,
                    user_policy_path=self.host_task_policy_path,
                    strip_shared=not self.shared_dir_enabled,
                )
            else:
                self._active_policy_path = self.host_task_policy_path
            # Re-open existing Store on `--resume`; ensure all requested worker sessions exist.
            with Store(self.store_db_path, host_task_policy=self._active_policy_path) as store:
                for wid in worker_ids:
                    exists = store.db.execute("SELECT 1 FROM sessions WHERE id = ?", (wid,)).fetchone()
                    if exists is None:
                        store.dispatch(wid, worker_id=wid)

        if self.shared_dir_enabled:
            _ensure_shared_dir(
                self.shared_dir,
                allow_other=self.effective_allow_other,
                recursive_allow_other=True,
            )

    def _broadcast_reload_policy(self) -> None:
        """Broadcast `reload_policy` over UDS to every active worker's FUSE control socket."""
        with self._lock:
            socks = [
                handle.mounted.control_sock
                for handle in self._workers.values()
                if getattr(handle, "mounted", None) is not None
                and getattr(handle.mounted, "control_sock", None) is not None
            ]
        for sock_path in socks:
            try:
                send_control_request(sock_path, {"op": "reload_policy"}, timeout=2.0)
            except (OSError, ValueError, RuntimeError):
                logger.debug("Ignored reload_policy broadcast error for %s", sock_path, exc_info=True)

    def current_trunk_version(self) -> str:
        """Return authoritative latest PF publication version (`pub:<id>`, or empty string if absent)."""
        if not self.store_db_path.is_file():
            return ""
        with contextlib.suppress(sqlite3.Error):
            conn = sqlite3.connect(f"file:{self.store_db_path.resolve()}?mode=ro", uri=True, timeout=2.0)
            try:
                row = conn.execute("SELECT COALESCE(MAX(id), 0) FROM publications").fetchone()
                if row is not None:
                    return f"pub:{int(row[0] or 0)}"
            finally:
                conn.close()
        return ""

    def apply_step_workdir(
        self,
        step: MultiStepSpec,
        *,
        manifest: Any = None,
        target_baseline: str | None = None,
        worker_ids: Sequence[str] | None = None,
        isolated_workers: Collection[str] = (),
        on_trunk_landed: Callable[..., None] | None = None,
        on_member_synced: Callable[[str, Mapping[str, Any]], None] | None = None,
    ) -> RuntimeStepOverlayResult:
        """Overlay a Multi-step-SWE step's `workdir/` onto PF trunk and cleanly sync worker sessions.

        Symmetric mirror of `GitRuntime.apply_step_workdir()`:
        - No-op when `step.workdir_dir` is absent or yields 0 applicable files.
        - Inspects `publications` BEFORE committing: if this step's `origin="step_workdir_overlay"`
          publication already landed prior to a crash, adopts it with ZERO duplicate publication.
        - Freezes active worker FUSE views, commits tracked entries as a system (`session=NULL`)
          publication via `Store.commit_trunk_overlay()`, and tracks each session's sync individually:
          adopts if already at/past target basis, otherwise calls `sync_session_overlay()` (rolling
          back cleanly on colliding private drafts, saving structured conflict evidence, never wiping
          the tree, and never writing to `pf_sync_events`).
        - Broadcasts `reload_policy` to live FUSE views if `pf.toml` changed.
        """
        from pf_runner.step_workspace import (
            MemberSyncStatus,
            WorkspacePrepStatus,
            scan_step_workdir_manifest,
            write_conflict_evidence_file,
        )

        trunk_before_fast = self.current_trunk_version() or None
        eff_manifest = manifest if manifest is not None else scan_step_workdir_manifest(step, skip_gitkeep=True, skip_git=True)
        source_root = _validate_step_workdir_containment(step)
        if source_root is None or not eff_manifest.has_overlay:
            return RuntimeStepOverlayResult(
                step_index=step.index,
                step_name=step.name,
                applied=False,
                skipped_files=eff_manifest.skipped_files,
                trunk_version_before=target_baseline or trunk_before_fast,
                trunk_version_after=trunk_before_fast,
                trunk_advanced=False,
                status=str(WorkspacePrepStatus.NOT_REQUIRED),
            )

        isolated_set = {str(w) for w in isolated_workers}
        step_reason = f"step({step.index}): overlay workdir for {step.name}"

        with self._lock, self._publish_order_lock:
            trunk_before = self.current_trunk_version() or None
            eff_baseline = target_baseline or trunk_before
            if not self.store_db_path.is_file():
                raise RuntimeError(f"PF store not initialized at {self.store_db_path}")

            for handle in self._workers.values():
                with handle.rpc_lock:
                    mounted = getattr(handle, "mounted", None)
                    if mounted is not None and callable(getattr(mounted, "freeze", None)):
                        with contextlib.suppress(Exception):
                            mounted.freeze()

            synced: list[str] = []
            unsynced: list[str] = []
            member_sync: dict[str, dict[str, Any]] = {}
            conflict_ev_map: dict[str, str] = {}
            trunk_adopted = False
            trunk_advanced = False
            policy_changed = False
            applied_files: tuple[str, ...] = tuple(e.path for e in eff_manifest.entries)
            overwritten_files: tuple[str, ...] = ()
            skipped_files: tuple[str, ...] = eff_manifest.skipped_files
            pub_before = eff_baseline
            pub_after = trunk_before or eff_baseline
            target_pub_int = 0

            with Store(self.store_db_path, host_task_policy=self._active_policy_path) as store:
                existing_pub_id = _find_existing_pf_step_overlay_pub(
                    store,
                    reason=step_reason,
                    manifest=eff_manifest,
                )
                if existing_pub_id is not None:
                    trunk_adopted = True
                    trunk_advanced = False
                    target_pub_int = existing_pub_id
                    pub_after = f"pub:{existing_pub_id}"
                else:
                    overlay = store.commit_trunk_overlay(
                        source_root,
                        reason=step_reason,
                        origin="step_workdir_overlay",
                        skip_gitkeep=True,
                        skip_git=True,
                    )
                    pub_before = (
                        f"pub:{overlay.publication_before}"
                        if overlay.publication_before is not None
                        else eff_baseline
                    )
                    pub_after = (
                        f"pub:{overlay.publication_after}"
                        if overlay.publication_after is not None
                        else pub_before
                    )
                    target_pub_int = int(overlay.publication_after or overlay.publication_before or 0)
                    trunk_advanced = bool(overlay.trunk_advanced)
                    trunk_adopted = not trunk_advanced
                    policy_changed = bool(overlay.policy_changed)
                    applied_files = overlay.applied_files
                    overwritten_files = overlay.overwritten_files
                    skipped_files = overlay.skipped_files
                    if not overlay.applied:
                        return RuntimeStepOverlayResult(
                            step_index=step.index,
                            step_name=step.name,
                            applied=False,
                            applied_files=(),
                            overwritten_files=(),
                            skipped_files=overlay.skipped_files,
                            trunk_version_before=pub_before,
                            trunk_version_after=pub_after,
                            trunk_advanced=False,
                            status=str(WorkspacePrepStatus.NOT_REQUIRED),
                        )

                if on_trunk_landed is not None:
                    on_trunk_landed(
                        trunk_before=eff_baseline,
                        trunk_after=pub_after,
                        trunk_advanced=trunk_advanced,
                        trunk_adopted=trunk_adopted,
                    )

                active_sessions_map = {
                    str(r[0]): int(r[1])
                    for r in store.db.execute(
                        "SELECT id, basis FROM sessions WHERE status = 'active' ORDER BY id ASC"
                    ).fetchall()
                }
                ordered_sessions = sorted(
                    set(active_sessions_map.keys()) | (set(str(w) for w in worker_ids) if worker_ids else set())
                )
                for sid in ordered_sessions:
                    if sid in isolated_set:
                        m_rec = {
                            "worker_id": sid,
                            "status": str(MemberSyncStatus.ISOLATED),
                            "target_trunk_version": pub_after,
                            "synced_at": utc_now_iso(),
                            "adopted": False,
                            "preserved_local_edits": [],
                            "conflict_paths": [],
                            "conflict_evidence_path": None,
                        }
                        member_sync[sid] = m_rec
                        if on_member_synced is not None:
                            on_member_synced(sid, m_rec)
                        continue
                    if sid not in active_sessions_map:
                        continue

                    cur_basis = active_sessions_map[sid]
                    if target_pub_int > 0 and cur_basis >= target_pub_int:
                        m_rec = {
                            "worker_id": sid,
                            "status": str(MemberSyncStatus.SYNCED),
                            "target_trunk_version": pub_after,
                            "synced_at": utc_now_iso(),
                            "adopted": True,
                            "preserved_local_edits": [],
                            "conflict_paths": [],
                            "conflict_evidence_path": None,
                        }
                        member_sync[sid] = m_rec
                        synced.append(sid)
                        if on_member_synced is not None:
                            on_member_synced(sid, m_rec)
                        continue

                    handle = self._workers.get(sid)
                    lock_ctx: Any = handle.rpc_lock if handle is not None else contextlib.nullcontext()
                    with lock_ctx:
                        sync_res = sync_session_overlay(
                            store,
                            sid,
                            force_paths=(),
                            boundary=None,
                        )
                    if sync_res.state in ("synced", "up_to_date") and not sync_res.conflicts:
                        m_rec = {
                            "worker_id": sid,
                            "status": str(MemberSyncStatus.SYNCED),
                            "target_trunk_version": pub_after,
                            "synced_at": utc_now_iso(),
                            "adopted": False,
                            "preserved_local_edits": [],
                            "conflict_paths": [],
                            "conflict_evidence_path": None,
                        }
                        member_sync[sid] = m_rec
                        synced.append(sid)
                    else:
                        collisions = _collect_pf_session_conflict_evidence(
                            store,
                            sid,
                            eff_manifest,
                            source_root=source_root,
                            conflict_paths=sync_res.conflicts,
                        )
                        if not collisions:
                            collisions = [
                                {
                                    "path": _extract_conflict_path(p),
                                    "reason": "pf_draft_conflict",
                                    "recorded_at": utc_now_iso(),
                                }
                                for p in sync_res.conflicts
                            ]
                        c_paths = sorted({str(c.get("path") or "") for c in collisions if c.get("path")})
                        ev_rel = write_conflict_evidence_file(
                            self.run_dir,
                            step_index=step.index,
                            step_name=step.name,
                            worker_id=sid,
                            arm=str(Arm.PF),
                            target_trunk_version=pub_after,
                            conflicts=collisions,
                        )
                        conflict_ev_map[sid] = ev_rel
                        m_rec = {
                            "worker_id": sid,
                            "status": str(MemberSyncStatus.CONFLICT_PRESERVED),
                            "target_trunk_version": pub_after,
                            "synced_at": utc_now_iso(),
                            "adopted": False,
                            "preserved_local_edits": c_paths,
                            "conflict_paths": c_paths,
                            "conflict_evidence_path": ev_rel,
                            "conflict_summary": {"count": len(collisions), "paths": c_paths},
                        }
                        member_sync[sid] = m_rec
                        unsynced.append(sid)
                    if on_member_synced is not None:
                        on_member_synced(sid, m_rec)

            if policy_changed:
                self._broadcast_reload_policy()

            return RuntimeStepOverlayResult(
                step_index=step.index,
                step_name=step.name,
                applied=True,
                applied_files=applied_files,
                overwritten_files=overwritten_files,
                skipped_files=skipped_files,
                trunk_version_before=eff_baseline,
                trunk_version_after=pub_after,
                trunk_advanced=trunk_advanced,
                synced_workers=tuple(synced),
                unsynced_workers=tuple(unsynced),
                status=str(WorkspacePrepStatus.COMMITTED),
                trunk_adopted=trunk_adopted,
                member_sync=member_sync,
                conflict_evidence=conflict_ev_map,
            )

    def _on_trunk_publish(self, worker_id: str, trunk_version: str, summary: str) -> None:
        if isinstance(self.board, FreeCollabBoardService):
            self.board.record_trunk_publish(worker_id, trunk_version, summary=summary)

    def _on_trunk_writes_drained(self, latest_trunk_version: str) -> None:
        if isinstance(self.board, FreeCollabBoardService):
            self.board.on_trunk_writes_drained(latest_trunk_version or self.current_trunk_version())

    def prepare(self, worker_ids: Sequence[str]) -> None:
        """Initialize or reattach PF Store, bin dir, and `PFRpcServer`."""
        with self._lock:
            self._closed = False
            self._init_store(worker_ids)
            _prepare_pf_bin_dir(self.bin_dir, self.native_bin_dir)
            self.review_root_dir.mkdir(parents=True, exist_ok=True)
            with contextlib.suppress(OSError):
                os.chmod(self.review_root_dir, 0o755)
            if self.delivery.features.manual or self.delivery.features.read:
                # Only the worker's own socket directory is bind-mounted. Client-supplied
                # session IDs cannot select a peer dispatcher on this connection.
                for wid in worker_ids:
                    if wid not in self._private_rpc:
                        self._private_rpc[wid] = PFRpcServer(
                            self.pf_rpc_dir / wid / "pf.sock",
                            session_dispatchers={},
                            sock_mode=0o666 if self.effective_allow_other else 0o600,
                            dir_mode=0o755 if self.effective_allow_other else 0o700,
                        ).start()
            elif self._rpc_server is None:
                # Allow non-root container UIDs to reach pf.sock when needed.
                sock_mode = 0o666 if self.effective_allow_other else 0o600
                dir_mode = 0o755 if self.effective_allow_other else 0o700
                self._rpc_server = PFRpcServer(
                    self.pf_rpc_sock,
                    session_dispatchers={},
                    sock_mode=sock_mode,
                    dir_mode=dir_mode,
                ).start()

    def compaction_snapshot(self, worker_id: str) -> str:
        """Return symmetric PF arm compaction snapshot (`pf status` recovery panel + board status/list)."""
        with self._lock:
            handle = self._workers.get(worker_id)
        is_free = getattr(self.board, "protocol_mode", None) == BoardProtocol.FREE_COLLAB

        def _pf_status() -> str:
            if handle is None:
                return ""
            with handle.rpc_lock:
                raw = format_status_text(handle.rpc_runner.status()).strip()
            bounded, _ = truncate_head_tail(raw, max_chars=_COMPACTION_SNAPSHOT_SECTION_MAX_CHARS)
            return bounded

        def _board_list() -> str:
            if is_free and isinstance(self.board, FreeCollabBoardService):
                raw = render_free_board_compaction_status(self.board, worker_id=worker_id).strip()
            else:
                argv = ["status"] if is_free else ["list"]
                board_resp = dispatch_board_cli(self.board, argv, worker_id=worker_id)
                raw = board_resp.stdout.strip()
            bounded, _ = truncate_head_tail(raw, max_chars=_COMPACTION_SNAPSHOT_SECTION_MAX_CHARS)
            return bounded

        return build_pf_workspace_snapshot(
            _pf_status,
            board_list_fn=_board_list,
            board_section_title="board status" if is_free else "board list",
            board_empty_text="(empty board status)" if is_free else "(no board tasks)",
        )

    def _make_at_base_runner(
        self,
        *,
        worker_id: str,
        session_id: str,
        fuse_uid: int,
        fuse_gid: int,
        effective_user: str | None,
        effective_home: str | None,
        ac_mounts: tuple[MountSpec, ...],
    ) -> Callable[..., _AtBaseExecResult]:
        """Return a container-side `at_base_runner` for `ValidationRunner.run_at_base()`."""
        assert self._agent_image is not None

        def _on_created(
            ctr: AgentContainer,
            runs_as_root: bool,
            passthrough_targets: tuple[str, ...],
        ) -> None:
            with self._lock:
                self._at_base_containers.add(ctr)
                ab_worker_map = getattr(self, "_at_base_container_workers", None)
                if isinstance(ab_worker_map, dict):
                    ab_worker_map[ctr] = worker_id
                if passthrough_targets:
                    ab_chown_map = getattr(self, "_at_base_container_chown", None)
                    if isinstance(ab_chown_map, dict):
                        ab_chown_map[ctr] = (runs_as_root, passthrough_targets)

        def _on_before_remove(ctr: AgentContainer) -> None:
            self._record_container_cpu(
                worker_id,
                ctr,
                docker_bin=getattr(getattr(self, "adapter", None), "docker_bin", "docker"),
            )

        def _on_removed(ctr: AgentContainer) -> None:
            with self._lock:
                self._at_base_containers.discard(ctr)
                ab_worker_map = getattr(self, "_at_base_container_workers", None)
                if isinstance(ab_worker_map, dict):
                    ab_worker_map.pop(ctr, None)
                ab_chown_map = getattr(self, "_at_base_container_chown", None)
                if isinstance(ab_chown_map, dict):
                    ab_chown_map.pop(ctr, None)

        return make_container_at_base_runner(
            adapter=self.adapter,
            spec=self.spec,
            agent_image=self._agent_image,
            pf_state_dir=self.pf_state_dir,
            run_id=self.run_id,
            worker_id=worker_id,
            session_id=session_id,
            fuse_uid=fuse_uid,
            fuse_gid=fuse_gid,
            effective_user=effective_user,
            effective_home=effective_home,
            effective_allow_other=self.effective_allow_other,
            allow_internet=self.allow_internet,
            ac_mounts=ac_mounts,
            on_container_created=_on_created,
            on_container_before_remove=_on_before_remove,
            on_container_removed=_on_removed,
        )

    def start_worker(self, worker_id: str) -> PFWorkerHandle:
        """Start real `libfuse3` FUSE view + isolated Docker container for `worker_id`."""
        with self._lock:
            if worker_id in self._workers:
                return self._workers[worker_id]
            assert self._agent_image is not None
            rpc_server = self._private_rpc.get(worker_id, self._rpc_server)
            assert rpc_server is not None

            session_id = worker_id
            self.pf_state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            if self.shared_dir_enabled:
                _ensure_shared_dir(
                    self.shared_dir,
                    allow_other=self.effective_allow_other,
                    recursive_allow_other=False,
                )
            mountpoint = self.mounts_dir / worker_id
            ensure_private_mount_parent(mountpoint)
            mountpoint.mkdir(mode=0o755, parents=True, exist_ok=True)

            worker_dir = self.run_dir / WORKERS_DIRNAME / worker_id
            trace_dir = worker_dir / "pf-trace"
            trace_dir.mkdir(parents=True, exist_ok=True)
            trace_channel = new_trace_channel(trace_dir)

            ctl_sock, ctl_tmp_dir = _short_control_sock_path(
                self.pf_state_dir / "sessions" / session_id / "mount-ctl.sock"
            )

            # Determine UID/GID reported by FUSE and container runtime user.
            if self.effective_allow_other and self._seed_info is not None:
                fuse_uid = self._seed_info.runtime_info.uid
                fuse_gid = self._seed_info.runtime_info.gid
                effective_user = None
                effective_home = None
            else:
                fuse_uid = os.getuid()
                fuse_gid = os.getgid()
                effective_user = f"{fuse_uid}:{fuse_gid}"
                effective_home = "/tmp"
            runs_as_root = effective_user is None and fuse_uid == 0

            mounted = MountedSession(
                self.store_db_path,
                session_id,
                mountpoint,
                uid=fuse_uid,
                gid=fuse_gid,
                allow_other=self.effective_allow_other,
                fallback_to_private=True,
                host_task_policy_path=self._active_policy_path,
                control_sock=ctl_sock,
                shared_target_prefix=(PF_SHARED_DIR if self.shared_dir_enabled else None),
            )

            is_free_board = getattr(self.board, "protocol_mode", None) == BoardProtocol.FREE_COLLAB
            worker_board_rpc_dir = self.board_rpc_dir / worker_id
            effective_board_rpc_dir = (
                worker_board_rpc_dir if (is_free_board and worker_board_rpc_dir.is_dir()) else self.board_rpc_dir
            )
            extra_mount_list = [
                MountSpec(source=str(self.bin_dir), target=CONTAINER_BIN_DIR, read_only=True),
                MountSpec(source=str(rpc_server.sock_path.parent), target=PF_RPC_DIR, read_only=bool(self._private_rpc)),
                MountSpec(source=str(effective_board_rpc_dir), target=BOARD_RPC_DIR, read_only=False),
                MountSpec(source=str(trace_channel), target=PF_TRACE_DIR, read_only=True),
            ]
            if self.shared_dir_enabled:
                extra_mount_list.append(
                    MountSpec(source=str(self.shared_dir), target=PF_SHARED_DIR, read_only=False)
                )
            if is_free_board:
                self.review_root_dir.mkdir(parents=True, exist_ok=True)
                with contextlib.suppress(OSError):
                    os.chmod(self.review_root_dir, 0o755)
                extra_mount_list.append(
                    MountSpec(source=str(self.review_root_dir), target=CONTAINER_REVIEW_DIR, read_only=True)
                )
            extra_mounts = tuple(extra_mount_list)
            extra_env: dict[str, str] = {
                "PATH": f"{CONTAINER_BIN_DIR}:{self._image_path}",
                "PF_WORKER_ID": worker_id,
                PF_SESSION_ENV: session_id,
                PF_RPC_SOCK_ENV: PF_RPC_SOCK,
                BOARD_RPC_SOCK_ENV: BOARD_RPC_SOCK,
                BOARD_PROTOCOL_ENV: "free" if is_free_board else "legacy",
                PF_WORKSPACE_ROOT_ENV: self.spec.workdir,
            }
            if self.shared_dir_enabled:
                extra_env[PF_SHARED_DIR_ENV] = PF_SHARED_DIR
            if effective_home is not None:
                extra_env["HOME"] = effective_home

            ac_mounts = self._seed_info.anti_cheat_mounts if self._seed_info is not None else ()
            cname = f"{container_prefix_for_run_id(self.run_id)}pf-{self.run_id.lower()}-{worker_id}-{os.getpid()}"
            cname = "".join(ch if (ch.isalnum() or ch in "._-") else "-" for ch in cname)[:63].strip("-")

            ctr: AgentContainer | None = None
            tool_store: Store | None = None
            rpc_store: Store | None = None
            passthrough_targets: tuple[str, ...] = ()
            try:
                # Open dedicated worker Store connection first so seed_scratch metadata is available
                # for kernel bind-mount passthrough and pf-trace --skip-prefix wiring.
                tool_store = Store(self.store_db_path, host_task_policy=self._active_policy_path)
                seed_scratch_entries = tool_store.seed_scratch_entries()
                trace_skip_prefixes = build_trace_skip_prefixes(self.spec.workdir, seed_scratch_entries)

                passthrough_mounts: list[MountSpec] = []
                passthrough_target_list: list[str] = []
                if self.effective_allow_other and seed_scratch_entries:
                    scratch_root = tool_store.session_scratch_dir(session_id)
                    for rel, host_src in select_passthrough_dep_entries(seed_scratch_entries, scratch_root):
                        target = posixpath.join(self.spec.workdir, rel)
                        passthrough_mounts.append(
                            MountSpec(source=str(host_src), target=target, read_only=False)
                        )
                        passthrough_target_list.append(target)
                passthrough_targets = tuple(passthrough_target_list)

                all_extra_mounts = extra_mounts + tuple(passthrough_mounts)

                if self.effective_allow_other:
                    # Mount FUSE first (allow_other=True), then start container with native USER.
                    mounted.start()
                    ctr = self.adapter.start_agent_container(
                        self.spec,
                        mountpoint,
                        container_name=cname,
                        allow_internet=self.allow_internet,
                        host_user_fallback=False,
                        run_id=self.run_id,
                        arm=Arm.PF,
                        worker_id=worker_id,
                        session_id=session_id,
                        extra_mounts=all_extra_mounts,
                        extra_env=extra_env,
                        protect_anti_cheat=bool(ac_mounts),
                        image=self._agent_image,
                        runtime_info=self._seed_info.runtime_info if self._seed_info is not None else None,
                        cap_add=("SYS_PTRACE",),
                        security_opt=("seccomp=unconfined",),
                    )
                else:
                    # Start container FIRST over empty mountpoint with rslave propagation, then mount FUSE!
                    # Safely skip bind-mount passthrough in rslave mode.
                    ctr = self.adapter.start_agent_container(
                        self.spec,
                        mountpoint,
                        container_name=cname,
                        allow_internet=self.allow_internet,
                        host_user_fallback=True,
                        run_id=self.run_id,
                        arm=Arm.PF,
                        worker_id=worker_id,
                        session_id=session_id,
                        extra_mounts=extra_mounts,
                        extra_env=extra_env,
                        protect_anti_cheat=bool(ac_mounts),
                        image=self._agent_image,
                        runtime_info=self._seed_info.runtime_info if self._seed_info is not None else None,
                        cap_add=("SYS_PTRACE",),
                        security_opt=("seccomp=unconfined",),
                        workspace_bind_propagation="rslave",
                    )
                    mounted.start()

                assert ctr.container_id is not None

                # Dedicated Store connection for RPC server thread (tool_store is already open).
                rpc_store = Store(self.store_db_path, host_task_policy=self._active_policy_path)

                exec_prefix: list[str] = ["docker", "exec", "-i"]
                if effective_user is not None:
                    exec_prefix.extend(["--user", effective_user])
                if effective_home is not None:
                    exec_prefix.extend(["-e", f"HOME={effective_home}"])
                exec_prefix.extend(["-w", self.spec.workdir, ctr.container_id])

                at_base_runner = self._make_at_base_runner(
                    worker_id=worker_id,
                    session_id=session_id,
                    fuse_uid=fuse_uid,
                    fuse_gid=fuse_gid,
                    effective_user=effective_user,
                    effective_home=effective_home,
                    ac_mounts=ac_mounts,
                )

                rpc_runner = ValidationRunner(
                    rpc_store,
                    session_id,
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
                    session_id,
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

                pf_cli = PFCliDispatcher(
                    rpc_runner,
                    on_policy_published=self._broadcast_reload_policy,
                    checkpoints=self.delivery.features,
                    checkpoint_context=self.delivery.context,
                    managed_delivery=True,
                )
                dispatcher = _LockedDispatcher(
                    pf_cli,
                    frozen_event=self._trunk_frozen,
                    freeze_reason_fn=lambda: self.freeze_reason,
                    worker_id=worker_id,
                    on_trunk_publish=self._on_trunk_publish,
                    write_tracker=self._write_tracker,
                    publish_order_lock=self._publish_order_lock,
                    on_trunk_writes_drained=self._on_trunk_writes_drained,
                    current_trunk_version_fn=self.current_trunk_version,
                    cli_recorder=self._cli_recorder,
                )
                rpc_server.register_session(session_id, dispatcher)

                def _snap_cb(wid: str = worker_id) -> str:
                    return self.compaction_snapshot(wid)

                call_ctx = threading.local()
                effective_recorder: Any = (
                    _CallContextActivityRecorder(
                        tool_runner.recorder,
                        worker_id=worker_id,
                        cli_recorder=self._cli_recorder,
                        call_ctx=call_ctx,
                    )
                    if self._cli_recorder is not None
                    else tool_runner.recorder
                )
                base_ws = ContainerToolWorkspace(
                    ctr.container_id,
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
                    bash_timeout_sec=self.bash_timeout_sec,
                    fsop_timeout_sec=self.fsop_timeout_sec,
                    activity_recorder=effective_recorder,
                    boundary=mounted,
                    snapshot_callback=_snap_cb,
                    expose_act_id=True,
                    allowed_bind_mounts=tuple(m.target for m in ac_mounts),
                )
                annotated_ws = PFAnnotatedToolWorkspace(
                    base_ws,
                    tool_store,
                    session_id,
                    self.spec.workdir,
                    worker_id=worker_id,
                    cli_recorder=self._cli_recorder,
                    call_ctx=call_ctx,
                    cli_dispatcher=pf_cli,
                )

                handle = PFWorkerHandle(
                    worker_id=worker_id,
                    session_id=session_id,
                    mountpoint=mountpoint,
                    mounted=mounted,
                    container=ctr,
                    container_name=cname,
                    workspace=annotated_ws,
                    compaction_snapshot=_snap_cb,
                    tool_store=tool_store,
                    rpc_store=rpc_store,
                    rpc_runner=rpc_runner,
                    ctl_sock_tmp_dir=ctl_tmp_dir,
                    docker_bin=self.adapter.docker_bin,
                    runs_as_root=runs_as_root,
                    allow_other=self.effective_allow_other,
                    fuse_uid=fuse_uid,
                    passthrough_targets=passthrough_targets,
                    rpc_lock=dispatcher.lock,
                )
                self._workers[worker_id] = handle
                with contextlib.suppress(Exception):
                    handle.tool_store.set_session_idle(handle.session_id, False)
                return handle
            except Exception:
                rpc_server.unregister_session(session_id)
                if ctr is not None:
                    no_active_peers = len(self._workers) == 0
                    cleanup_paths = (
                        (PF_SHARED_DIR,)
                        if (self.shared_dir_enabled and no_active_peers)
                        else ()
                    )
                    _chown_container_paths_best_effort(
                        ctr,
                        cleanup_paths,
                        runs_as_root=runs_as_root,
                    )
                    if self.shared_dir_enabled and no_active_peers:
                        _chmod_shared_dir_best_effort(
                            ctr,
                            allow_other=self.effective_allow_other,
                            fuse_uid=fuse_uid,
                            timeout_sec=3.0,
                        )
                    if passthrough_targets:
                        _chown_root_owned_best_effort(
                            ctr,
                            passthrough_targets,
                            runs_as_root=runs_as_root,
                            timeout_sec=3.0,
                        )
                    with contextlib.suppress(Exception):
                        ctr.remove(force=True)
                with contextlib.suppress(Exception):
                    mounted.stop()
                if tool_store is not None:
                    with contextlib.suppress(Exception):
                        tool_store.close()
                if rpc_store is not None:
                    with contextlib.suppress(Exception):
                        rpc_store.close()
                if ctl_tmp_dir is not None:
                    shutil.rmtree(ctl_tmp_dir, ignore_errors=True)
                raise

    def set_worker_idle(self, worker_id: str, idle: bool) -> None:
        """Mark/clear a worker's idle-parked state so parked peers do not clutter `IN-FLIGHT`."""
        with self._lock:
            handle = self._workers.get(worker_id)
        if handle is None:
            return
        with handle.rpc_lock, contextlib.suppress(Exception):
            handle.rpc_store.set_session_idle(handle.session_id, idle)

    def stop_worker_containers(self, worker_ids: Sequence[str]) -> None:
        """Force-stop only live containers for `worker_ids` while keeping FUSE mounts & Stores alive.

        CRITICAL: Never unmount PF FUSE mounts or close `tool_store`/`rpc_store`/`board` here so
        exiting worker threads can cleanly complete `finish_activity()` and SQLite writes.
        """
        for wid in worker_ids:
            with self._lock:
                handle = self._workers.get(wid)
            if handle is None or getattr(handle, "_container_stopped", False):
                continue
            if handle.is_container_alive():
                shared_enabled = getattr(self, "shared_dir_enabled", True)
                stop_cleanup = (PF_SHARED_DIR,) if shared_enabled else ()
                _chown_container_paths_best_effort(
                    handle.container,
                    stop_cleanup,
                    runs_as_root=handle.runs_as_root,
                    timeout_sec=3.0,
                )
                if shared_enabled:
                    _chmod_shared_dir_best_effort(
                        handle.container,
                        allow_other=handle.allow_other,
                        fuse_uid=handle.fuse_uid,
                        timeout_sec=3.0,
                    )
                if handle.passthrough_targets:
                    _chown_root_owned_best_effort(
                        handle.container,
                        handle.passthrough_targets,
                        runs_as_root=handle.runs_as_root,
                        timeout_sec=3.0,
                    )
                self._record_container_cpu(handle.worker_id, handle.container, docker_bin=handle.docker_bin)
                with contextlib.suppress(Exception):
                    handle.container.remove(force=True)
                handle._container_stopped = True  # type: ignore[attr-defined]

    def stop_worker(self, worker_id: str, *, isolated: bool = False) -> None:
        """Stop a single worker's container FIRST, then unmount FUSE and close its Store handles."""
        with self._lock:
            handle = self._workers.pop(worker_id, None)
            rpc_srv = getattr(self, "_private_rpc", {}).get(worker_id, self._rpc_server)
            is_last_worker = len(self._workers) == 0

        if handle is None:
            return

        if rpc_srv is not None:
            rpc_srv.unregister_session(handle.session_id)

        if not getattr(handle, "_container_stopped", False):
            # Best-effort reclaim ownership of root-created shared and passthrough cache files before removing container.
            # NEVER touch PF_SHARED_DIR while peer workers are still active (avoids permission race on shared DB/WAL).
            shared_enabled = getattr(self, "shared_dir_enabled", True)
            cleanup_paths = (
                (PF_SHARED_DIR,)
                if (shared_enabled and is_last_worker)
                else ()
            )
            _chown_container_paths_best_effort(
                handle.container,
                cleanup_paths,
                runs_as_root=handle.runs_as_root,
                timeout_sec=3.0,
            )
            if shared_enabled and is_last_worker:
                _chmod_shared_dir_best_effort(
                    handle.container,
                    allow_other=handle.allow_other,
                    fuse_uid=handle.fuse_uid,
                    timeout_sec=3.0,
                )
            if handle.passthrough_targets:
                _chown_root_owned_best_effort(
                    handle.container,
                    handle.passthrough_targets,
                    runs_as_root=handle.runs_as_root,
                    timeout_sec=3.0,
                )

            # Always stop/remove container BEFORE unmounting FUSE (critical for rslave mounts!).
            self._record_container_cpu(handle.worker_id, handle.container, docker_bin=handle.docker_bin)
            with contextlib.suppress(Exception):
                handle.container.remove(force=True)
            handle._container_stopped = True  # type: ignore[attr-defined]
        with contextlib.suppress(Exception):
            handle.mounted.stop()

        if isolated:
            with contextlib.suppress(Exception):
                handle.tool_store.set_session_status(
                    handle.session_id,
                    "superseded",
                    run_gc=True,
                    gc_blocking=False,
                )

        with contextlib.suppress(Exception):
            handle.tool_store.close()
        with handle.rpc_lock, contextlib.suppress(Exception):
            handle.rpc_store.close()
        if handle.ctl_sock_tmp_dir is not None:
            shutil.rmtree(handle.ctl_sock_tmp_dir, ignore_errors=True)

    def materialize_version(self, version: str, dest_dir: Path) -> Path:
        """Materialize an exact PF publication (`pub:<id>`) without mutable `[shared]` overlay."""
        pub_id = parse_pf_trunk_version(version)
        return materialize_pf_trunk(
            self.store_db_path,
            dest_dir,
            publication=pub_id,
            include_shared_dir=False,
        )

    def host_review_dir_for_epoch(self, epoch: int) -> Path:
        return self.review_root_dir / f"epoch-{int(epoch)}"

    def prepare_review_view(self, epoch: int, trunk_version: str) -> tuple[str, str]:
        """Atomically materialize read-only PF review snapshot for `(epoch, trunk_version)`."""
        self.review_root_dir.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(self.review_root_dir, 0o755)
        staging = self.review_root_dir / f".staging-epoch-{int(epoch)}-{uuid.uuid4().hex[:8]}"
        final_dir = self.host_review_dir_for_epoch(epoch)
        try:
            self.materialize_version(trunk_version, staging)
            ensure_tree_readable(staging)
            digest = compute_workspace_manifest_digest(staging) or ""
            old_dir: Path | None = None
            if final_dir.exists():
                old_dir = self.review_root_dir / f".stale-epoch-{int(epoch)}-{uuid.uuid4().hex[:8]}"
                final_dir.rename(old_dir)
            staging.rename(final_dir)
            if old_dir is not None:
                shutil.rmtree(old_dir, ignore_errors=True)
            return f"{CONTAINER_REVIEW_DIR}/epoch-{int(epoch)}", digest
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise

    def verify_review_view(self, epoch: int, expected_digest: str) -> tuple[bool, str]:
        """Verify that host review snapshot for `epoch` exists and matches `expected_digest`."""
        host_dir = self.host_review_dir_for_epoch(epoch)
        if not host_dir.is_dir():
            return False, f"review directory missing for epoch {epoch}"
        actual = compute_workspace_manifest_digest(host_dir)
        if not actual:
            return False, f"failed to compute manifest digest for epoch {epoch}"
        if expected_digest and actual != expected_digest:
            return False, f"review directory digest mismatch (expected {expected_digest}, actual {actual})"
        return True, "ok"

    def discard_review_view(self, epoch: int) -> None:
        """Remove a stale review snapshot directory if its epoch was revoked during preparation."""
        shutil.rmtree(self.host_review_dir_for_epoch(epoch), ignore_errors=True)

    def export_trunk(
        self,
        dest_dir: Path,
        *,
        expected_version: str | None = None,
        include_shared_dir: bool | None = None,
    ) -> Path:
        """Materialize the pinned (or latest) PF trunk publication into `dest_dir`."""
        pub_id: int | None = None
        if expected_version is not None and str(expected_version).strip():
            exp = str(expected_version).strip()
            pub_id = parse_pf_trunk_version(exp)
            actual = self.current_trunk_version()
            if actual and actual != f"pub:{pub_id}":
                raise RuntimeError(
                    f"PF trunk publication mismatch during export: expected pub:{pub_id}, actual {actual}"
                )
            eff_shared = False
        else:
            eff_shared = self.shared_dir_enabled if include_shared_dir is None else bool(include_shared_dir)
        return materialize_pf_trunk(
            self.store_db_path,
            dest_dir,
            publication=pub_id,
            include_shared_dir=eff_shared,
        )

    def checkpoint_state(self) -> None:
        """Flush WAL frames on `store.sqlite3` cleanly for durable freeze / `--resume`."""
        if not self.store_db_path.is_file():
            return
        with contextlib.suppress(sqlite3.Error):
            conn = sqlite3.connect(str(self.store_db_path), timeout=15.0)
            try:
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            finally:
                conn.close()

    def close(self) -> None:
        """Idempotently tear down RPC server first, then all containers, then FUSE mounts, stores, and WAL."""
        # Phase 1: Freeze trunk writes and stop PFRpcServer (close socket + drain in-flight threads).
        self.freeze_trunk("runtime_closing")
        with self._lock:
            servers = list(getattr(self, "_private_rpc", {}).values())
            self._private_rpc = {}
            if self._rpc_server is not None:
                servers.append(self._rpc_server)
            self._rpc_server = None
            handles = list(self._workers.values())
            self._workers.clear()
            already_closed = self._closed

        for srv in servers:
            with contextlib.suppress(Exception):
                srv.stop()

        with self._lock:
            at_base_ctrs = list(self._at_base_containers)
            self._at_base_containers.clear()
            ab_chown_map = getattr(self, "_at_base_container_chown", None)
            ab_chown_info = (
                {c: ab_chown_map.pop(c, (False, ())) for c in at_base_ctrs}
                if isinstance(ab_chown_map, dict)
                else {}
            )
            ab_worker_map = getattr(self, "_at_base_container_workers", None)
            ab_worker_info = (
                {c: ab_worker_map.pop(c, "") for c in at_base_ctrs}
                if isinstance(ab_worker_map, dict)
                else {}
            )
        docker_bin_close = getattr(getattr(self, "adapter", None), "docker_bin", "docker")
        for ab_ctr in at_base_ctrs:
            ab_root, ab_targets = ab_chown_info.get(ab_ctr, (False, ()))
            if ab_targets:
                _chown_root_owned_best_effort(
                    ab_ctr,
                    ab_targets,
                    runs_as_root=ab_root,
                    timeout_sec=3.0,
                )
            ab_wid = ab_worker_info.get(ab_ctr) or ""
            if ab_wid:
                self._record_container_cpu(ab_wid, ab_ctr, docker_bin=docker_bin_close)
            with contextlib.suppress(Exception):
                ab_ctr.remove(force=True)

        # Phase 2: Short-timeout chown + unconditional docker rm -f for all worker containers.
        shared_enabled_close = getattr(self, "shared_dir_enabled", True)
        for handle in handles:
            if not getattr(handle, "_container_stopped", False):
                close_cleanup = (PF_SHARED_DIR,) if shared_enabled_close else ()
                _chown_container_paths_best_effort(
                    handle.container,
                    close_cleanup,
                    runs_as_root=handle.runs_as_root,
                    timeout_sec=3.0,
                )
                if shared_enabled_close:
                    _chmod_shared_dir_best_effort(
                        handle.container,
                        allow_other=handle.allow_other,
                        fuse_uid=handle.fuse_uid,
                        timeout_sec=3.0,
                    )
                if handle.passthrough_targets:
                    _chown_root_owned_best_effort(
                        handle.container,
                        handle.passthrough_targets,
                        runs_as_root=handle.runs_as_root,
                        timeout_sec=3.0,
                    )
                self._record_container_cpu(handle.worker_id, handle.container, docker_bin=handle.docker_bin)
            with contextlib.suppress(Exception):
                handle.container.remove(force=True)
            handle._container_stopped = True  # type: ignore[attr-defined]

        # Phase 3: Unmount all FUSE mounts, close tool/rpc stores, clean temp dirs, WAL checkpoint.
        for handle in handles:
            with contextlib.suppress(Exception):
                handle.mounted.stop()
            with contextlib.suppress(Exception):
                handle.tool_store.close()
            with handle.rpc_lock, contextlib.suppress(Exception):
                handle.rpc_store.close()
            if handle.ctl_sock_tmp_dir is not None:
                shutil.rmtree(handle.ctl_sock_tmp_dir, ignore_errors=True)

        if servers or handles or not already_closed:
            self.checkpoint_state()
        with self._lock:
            self._closed = True
