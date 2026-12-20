"""Symmetric Git worktree multi-worker runtime for ProvenanceFS v2 evaluation.

Implements the Git control arm with strict physical and protocol symmetry to
`pf_runner.pf_runtime`:
- Host-managed center bare repository (`git-state/bare.git`, trunk branch `main`)
  seeded from the Harbor task agent image's `WORKDIR`.
- Shared host worktree repository (`git-state/worktrees.git`) holding one private
  `git worktree` per worker (`git-state/worktrees/<worker_id>` on branch
  `worker/<worker_id>` tracking `origin/main`), bind-mounted at the task's native
  `WORKDIR` (e.g. `/app`) inside each worker's isolated Docker container.
- Host AF_UNIX `GitRpcServer` backed by the static C11 RPC client so `git` works
  identically even in slim / zero-git Docker images (`biped-contact-dynamics`,
  `wal-recovery-ordering`, `busybox`, etc.) with zero `.git` absolute-path issues,
  and logs every `pull`/`merge`/`push`/conflict event to `git-state/events.jsonl`.
- Clean trunk export (`export_trunk`) from `bare.git:main` for separate Harbor
  verification and lossless `--resume` reattachment.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import logging
import os
import posixpath
import re
import shutil
import socket
import stat
import subprocess
import tarfile
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from pf_core.contracts import (
    BOARD_RPC_DIR,
    BOARD_RPC_SOCK,
    BOARD_RPC_SOCK_ENV,
    CONTAINER_BIN_DIR,
    CONTAINER_FSOP_BIN,
    CONTAINER_TRACE_BIN,
    MAX_RPC_REQUEST_BYTES,
    PF_ATTEMPT_ENV,
    PF_SESSION_ENV,
    RpcCancelFrame,
    RpcRequestFrame,
    RpcResponseFrame,
    parse_rpc_client_frame,
)
from pf_core.mount import is_user_allow_other_enabled
from pf_plugins.harbor.adapter import HarborAdapter, SeedWorkspaceInfo
from pf_plugins.harbor.artifacts import overlay_step_workdir
from pf_plugins.harbor.docker import AgentContainer, MountSpec, is_dir_writable_by
from pf_plugins.harbor.spec import (
    DEFAULT_NETWORK_POLICY,
    HarborTaskSpec,
    MultiStepSpec,
    resolve_spec_allow_internet,
)
from pf_runner.board import BoardService, FreeCollabBoardService, dispatch_board_cli
from pf_runner.compaction import build_git_workspace_snapshot, truncate_head_tail
from pf_runner.contracts import (
    BOARD_PROTOCOL_ENV,
    CONTAINER_REVIEW_DIR,
    Arm,
    BoardProtocol,
    CliExecFamily,
    CliExecResult,
    container_prefix_for_run_id,
    utc_now_iso,
)
from pf_runner.free_board import FinalizeGateResult, render_free_board_compaction_status
from pf_runner.host_archive import CliExecRecorderHub
from pf_runner.host_loop import (
    DEFAULT_BASH_TIMEOUT_SEC,
    DEFAULT_FSOP_TIMEOUT_SEC,
    DEFAULT_HOST_NATIVE_BIN_DIR,
    ContainerToolWorkspace,
)
from pf_runner.level1_prompts import build_level1_workspace_reference
from pf_runner.trunk_gate import (
    InFlightWriteTracker,
    RuntimeStepOverlayResult,
    compute_workspace_manifest_digest,
    ensure_tree_readable,
)

logger = logging.getLogger(__name__)

GIT_STATE_DIRNAME = "git-state"
GIT_EVENTS_FILENAME = "events.jsonl"
GIT_RPC_DIR = "/e2e_workspace/git-rpc"
GIT_RPC_SOCK = f"{GIT_RPC_DIR}/git.sock"
GIT_SHIM_MARKER = "__pf_git__"
GIT_RPC_REMOTE_URI = "git-rpc://origin/main.git"
GIT_CONTAINER_STATE_DIR = "/git"
GIT_CONTAINER_WORKTREES_REPO_DIR = "/git/worktrees.git"
_DEFAULT_CONTAINER_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
_COMPACTION_SNAPSHOT_SECTION_MAX_CHARS = 8_000
_BINARY_STDOUT_GIT_SUBCOMMANDS = frozenset(
    {
        "archive",
        "bundle",
        "pack-objects",
        "fast-export",
        "cat-file",
        "hash-object",
    }
)
_LOGICAL_URI_SKIP_REWRITE_SUBCOMMANDS = frozenset({"commit", "tag", "notes"})
_HOST_GIT_VERSION_CACHE: tuple[int, int] | None = None
_HOST_GIT_CONFIG_STRIP_KEYS = frozenset(
    {
        "GIT_CONFIG",
        "GIT_CONFIG_SYSTEM",
        "GIT_CONFIG_PARAMETERS",
        "GIT_CONFIG_COUNT",
    }
)
_MUTATING_GIT_SUBCOMMANDS = frozenset(
    {
        "fetch",
        "pull",
        "push",
        "merge",
        "rebase",
        "cherry-pick",
        "checkout",
        "checkout-index",
        "switch",
        "branch",
        "reset",
        "stash",
        "worktree",
        "tag",
        "send-pack",
        "receive-pack",
        "update-ref",
        "symbolic-ref",
    }
)
_FROZEN_REJECTED_GIT_SUBCOMMANDS = frozenset(
    {
        "push",
        "send-pack",
        "receive-pack",
        "update-ref",
        "symbolic-ref",
        "commit",
        "merge",
        "rebase",
        "cherry-pick",
        "pull",
        "fetch",
        "reset",
        "revert",
        "checkout",
        "checkout-index",
        "switch",
        "branch",
        "tag",
        "worktree",
        "am",
        "notes",
        "replace",
    }
)
_WORKTREE_RECLAIM_GIT_SUBCOMMANDS = frozenset(
    {
        "pull",
        "merge",
        "rebase",
        "cherry-pick",
        "checkout",
        "checkout-index",
        "switch",
        "reset",
        "restore",
        "stash",
        "clean",
        "revert",
        "am",
        "apply",
        "add",
        "rm",
        "mv",
    }
)
_CONFLICT_GIT_SUBCOMMANDS = frozenset({"pull", "merge", "rebase", "cherry-pick"})
_SYNC_FACT_GIT_SUBCOMMANDS = frozenset({"pull", "merge", "rebase", "cherry-pick", "fetch"})
_TRUNK_WRITE_GIT_SUBCOMMANDS = frozenset({"push", "send-pack", "receive-pack", "update-ref", "symbolic-ref"})


def _rev_parse_ref(cwd: Path, ref: str, *, env: dict[str, str]) -> str | None:
    """Resolve a Git ref via `git rev-parse --verify` (returns None when unborn/missing)."""
    proc = _run_host_git(
        ["rev-parse", "--verify", ref],
        cwd=cwd,
        env=env,
        timeout_sec=15.0,
        check=False,
    )
    if proc.returncode != 0:
        return None
    val = proc.stdout.strip()
    return val or None


def _rev_parse_bare_ref(bare_repo_dir: Path, ref: str, *, env: dict[str, str] | None = None) -> str | None:
    """Resolve a Git ref inside a bare repo via `--git-dir` (returns None when unborn/missing)."""
    eff_env = env if env is not None else _worker_git_env("host")
    proc = _run_host_git(
        ["--git-dir", str(bare_repo_dir), "rev-parse", "--verify", ref],
        cwd=bare_repo_dir,
        env=eff_env,
        timeout_sec=15.0,
        check=False,
    )
    if proc.returncode != 0:
        return None
    val = proc.stdout.strip()
    return val or None


def _git_argv_has_flag(git_argv: Sequence[str], flags: frozenset[str]) -> bool:
    for tok in git_argv:
        if tok == "--":
            break
        if tok in flags:
            return True
    return False


def inspect_image_default_path(image: str, *, docker_bin: str = "docker") -> str:
    """Read the default `PATH` environment variable declared in a Docker image."""
    proc = subprocess.run(
        [docker_bin, "image", "inspect", image],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15.0,
        check=False,
    )
    if proc.returncode == 0:
        try:
            data = json.loads(proc.stdout)
            if isinstance(data, list) and data:
                for entry in (data[0].get("Config") or {}).get("Env") or []:
                    if isinstance(entry, str) and entry.startswith("PATH="):
                        val = entry.split("=", 1)[1].strip()
                        if val:
                            return val
        except ValueError:
            pass
    return _DEFAULT_CONTAINER_PATH


def is_container_running(container_ref: str | None, *, docker_bin: str = "docker") -> bool:
    """Return True iff the given Docker container exists and is currently running."""
    if not container_ref:
        return False
    proc = subprocess.run(
        [docker_bin, "inspect", "-f", "{{.State.Running}}", container_ref],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=10.0,
        check=False,
    )
    return proc.returncode == 0 and proc.stdout.strip().lower() == "true"


def build_git_workspace_prompt(
    *,
    protocol: BoardProtocol | str = BoardProtocol.CLAIM_BOARD,
    workers_count: int = 3,
) -> str:
    """Workspace reference for the Git arm (`free-collab` Level 1 or legacy `claim-board`)."""
    resolved_proto = (
        protocol
        if isinstance(protocol, BoardProtocol)
        else BoardProtocol(str(protocol).strip().lower())
    )
    if resolved_proto == BoardProtocol.FREE_COLLAB:
        return build_level1_workspace_reference(Arm.GIT, workers_count=workers_count)
    return (
        "Workspace synchronization (Git):\n"
        "- Share all source edits and generated artifacts through Git on trunk `main`; "
        "never paste file contents into `board note`.\n"
        "- Commands: `git status`, `git add <paths> && git commit -m \"<msg>\"`, "
        "`git pull`, `git push`, `git diff`, `git log`, `git show <ref>:<path>`, "
        "`git checkout --theirs/--ours <paths>` (conflicts), "
        "`git restore <paths>` (discard local edits).\n"
        "- Pull before resolving conflicts or running `[INTEGRATION]` checks, and push "
        "verified work so isolated worktrees and final verification stay in sync on `main` "
        "(use root `.gitignore` to ignore local scratch)."
    )


def _bind_unix_socket(sock: socket.socket, path: Path) -> None:
    raw = os.fsencode(str(path))
    if len(raw) <= 104:
        sock.bind(str(path))
        return
    dfd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        sock.bind(f"/proc/self/fd/{dfd}/{path.name}")
    finally:
        os.close(dfd)


def _read_jsonl_line(conn: socket.socket, *, max_bytes: int = MAX_RPC_REQUEST_BYTES) -> bytes:
    buf = bytearray()
    while True:
        chunk = conn.recv(65536)
        if not chunk:
            return bytes(buf)
        buf.extend(chunk)
        nl = buf.find(b"\n")
        if nl >= 0:
            if nl + 1 > max_bytes:
                raise ValueError(f"RPC request frame exceeds {max_bytes} bytes")
            return bytes(buf[: nl + 1])
        if len(buf) > max_bytes:
            raise ValueError(f"RPC request frame exceeds {max_bytes} bytes")


def _clean_git_env(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a host `git` subprocess environment sealed against global/system host config."""
    merged = dict(os.environ)
    for key in list(merged):
        if key in _HOST_GIT_CONFIG_STRIP_KEYS or key.startswith(("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")):
            merged.pop(key, None)
    merged.update(
        {
            "LC_ALL": "C",
            "LANG": "C",
            "LANGUAGE": "C",
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_EDITOR": "true",
        }
    )
    if extra:
        merged.update(extra)
    merged["GIT_CONFIG_GLOBAL"] = "/dev/null"
    merged["GIT_CONFIG_NOSYSTEM"] = "1"
    merged["GIT_ATTR_NOSYSTEM"] = "1"
    merged["XDG_CONFIG_HOME"] = "/dev/null"
    return merged


def _parse_git_version_output(raw: str) -> tuple[int, int]:
    """Parse `(major, minor)` from `git --version` output, or `(0, 0)` if unparseable."""
    match = re.search(r"\b(\d+)\.(\d+)(?:\.\d+)?\b", raw or "")
    if not match:
        return (0, 0)
    return (int(match.group(1)), int(match.group(2)))


def _detect_host_git_version() -> tuple[int, int]:
    """Return cached `(major, minor)` of host `git`, or `(0, 0)` if unavailable."""
    global _HOST_GIT_VERSION_CACHE
    if _HOST_GIT_VERSION_CACHE is not None:
        return _HOST_GIT_VERSION_CACHE
    try:
        proc = subprocess.run(
            ["git", "--version"],
            env=_clean_git_env(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10.0,
            check=False,
        )
        ver = _parse_git_version_output(proc.stdout or proc.stderr) if proc.returncode == 0 else (0, 0)
    except (OSError, subprocess.SubprocessError):
        ver = (0, 0)
    _HOST_GIT_VERSION_CACHE = ver
    return ver


def _configure_relative_worktrees(worktrees_repo_dir: Path) -> bool:
    """Enable `worktree.useRelativePaths true` when host Git >= 2.48; degrade gracefully otherwise."""
    ver = _detect_host_git_version()
    if ver < (2, 48):
        logger.warning(
            "Host git %d.%d < 2.48 does not support worktree.useRelativePaths; "
            "continuing with default absolute worktree metadata.",
            ver[0],
            ver[1],
        )
        return False
    proc = _run_host_git(
        ["config", "worktree.useRelativePaths", "true"],
        cwd=worktrees_repo_dir,
        check=False,
    )
    if proc.returncode != 0:
        logger.warning(
            "Failed to enable worktree.useRelativePaths in %s (rc=%d): %s",
            worktrees_repo_dir,
            proc.returncode,
            (proc.stderr or proc.stdout).strip(),
        )
        return False
    return True


def _run_host_git(
    argv: Sequence[str],
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
    timeout_sec: float = 120.0,
    check: bool = True,
    raw_bytes: bool = False,
) -> subprocess.CompletedProcess[Any]:
    merged_env = _clean_git_env(env)
    raw_proc = subprocess.run(
        ["git", "-c", "safe.directory=*", *argv],
        cwd=str(cwd),
        env=merged_env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=timeout_sec,
        check=False,
    )
    if raw_bytes:
        if check and raw_proc.returncode != 0:
            err_msg = ((raw_proc.stderr or raw_proc.stdout) or b"").decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"git {' '.join(argv)} failed in {cwd} (rc={raw_proc.returncode}): {err_msg}")
        return raw_proc
    proc = subprocess.CompletedProcess(
        args=raw_proc.args,
        returncode=raw_proc.returncode,
        stdout=(raw_proc.stdout or b"").decode("utf-8", errors="replace"),
        stderr=(raw_proc.stderr or b"").decode("utf-8", errors="replace"),
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(argv)} failed in {cwd} (rc={proc.returncode}): "
            f"{(proc.stderr or proc.stdout).strip()}"
        )
    return proc


def _worker_git_env(worker_id: str) -> dict[str, str]:
    name = f"worker-{worker_id}"
    email = f"{worker_id}@provenancefs.local"
    return {
        "GIT_AUTHOR_NAME": name,
        "GIT_AUTHOR_EMAIL": email,
        "GIT_COMMITTER_NAME": name,
        "GIT_COMMITTER_EMAIL": email,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_EDITOR": "true",
    }


def _copy_seed_without_git(src: Path, dst: Path) -> None:
    """Copy a seed directory tree into `dst` excluding any nested `.git` metadata."""
    src_root = src.resolve()
    dst_root = dst.resolve()
    for dirpath, dirnames, filenames in os.walk(src_root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d != ".git")
        filenames.sort()
        cur = Path(dirpath)
        rel_dir = cur.relative_to(src_root)
        target_dir = dst_root if rel_dir == Path(".") else (dst_root / rel_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        for dname in list(dirnames):
            sp = cur / dname
            dp = target_dir / dname
            if sp.is_symlink():
                if dp.exists() or dp.is_symlink():
                    dp.unlink()
                os.symlink(os.readlink(sp), dp)
                dirnames.remove(dname)
            else:
                dp.mkdir(parents=True, exist_ok=True)
        for fname in filenames:
            if fname == ".git":
                continue
            sp = cur / fname
            dp = target_dir / fname
            st = os.lstat(sp)
            if stat.S_ISLNK(st.st_mode):
                if dp.exists() or dp.is_symlink():
                    dp.unlink()
                os.symlink(os.readlink(sp), dp)
            elif stat.S_ISREG(st.st_mode):
                shutil.copyfile(sp, dp)
                with contextlib.suppress(OSError):
                    os.chmod(dp, stat.S_IMODE(st.st_mode) | 0o600)


_GIT_GLOBAL_OPTS_WITH_ARG = frozenset(
    {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--super-prefix", "--config-env"}
)
_GIT_PUSH_OPTS_WITH_ARG = frozenset(
    {"-o", "--push-option", "--repo", "--receive-pack", "--exec", "--recurse-submodules"}
)
_GIT_PUSH_SKIP_REWRITE_FLAGS = frozenset(
    {"-d", "--delete", "--tags", "--all", "--branches", "--mirror", "-h", "--help"}
)
_TRUNK_MAIN_REFS = frozenset({"main", "refs/heads/main"})


def _find_git_subcommand(git_argv: Sequence[str]) -> tuple[int, str]:
    """Return `(index, subcommand)` skipping leading Git global options, or `(-1, "")`."""
    i = 0
    n = len(git_argv)
    while i < n:
        tok = git_argv[i]
        if tok in _GIT_GLOBAL_OPTS_WITH_ARG:
            i += 2
            continue
        if tok == "--":
            break
        if tok.startswith("-"):
            i += 1
            continue
        return i, tok
    return -1, ""


def _rewrite_push_main_refspec(git_argv: Sequence[str], *, worker_id: str | None = None) -> list[str]:
    """Normalize trunk-intended `git push` refspecs to `HEAD:main` for single-trunk worktrees.

    Each worker's private worktree sits on local isolation branch `worker/<id>`, while
    `bare.git` `refs/heads/main` is the sole shared trunk. Explicit single-ref pushes to
    `origin` naming `main`, `HEAD`, `@`, or that worker's own `worker/<id>` branch are
    rewritten to `HEAD:main` (preserving optional leading `+`), while explicit non-main
    `src:dst` refspecs, `-d`/`--delete`, `--tags`, `--all`/`--branches`/`--mirror`, and
    non-`origin` remotes are left untouched.
    """
    out = list(git_argv)
    subcmd_idx, subcmd = _find_git_subcommand(out)
    if subcmd != "push":
        return out

    positional_indices: list[int] = []
    after_double_dash = False
    i = subcmd_idx + 1
    n = len(out)
    while i < n:
        tok = out[i]
        if not after_double_dash:
            if tok == "--":
                after_double_dash = True
                i += 1
                continue
            if tok in _GIT_PUSH_OPTS_WITH_ARG:
                i += 2
                continue
            if tok in _GIT_PUSH_SKIP_REWRITE_FLAGS:
                return out
            if tok.startswith("--"):
                i += 1
                continue
            if tok.startswith("-") and len(tok) > 1:
                short_flags = tok[1:]
                for j, ch in enumerate(short_flags):
                    if ch in ("d", "h"):
                        return out
                    if ch == "o":
                        # `-o` consumes the rest of this token or the next argv token.
                        if j == len(short_flags) - 1:
                            i += 1
                        break
                i += 1
                continue
        positional_indices.append(i)
        i += 1

    if len(positional_indices) < 2:
        return out
    if out[positional_indices[0]] != "origin":
        return out

    trunk_sources = {"main", "refs/heads/main", "HEAD", "@"}
    if worker_id:
        trunk_sources.add(f"worker/{worker_id}")
        trunk_sources.add(f"refs/heads/worker/{worker_id}")

    for idx in positional_indices[1:]:
        spec = out[idx]
        force_prefix = "+" if spec.startswith("+") else ""
        bare_spec = spec[1:] if force_prefix else spec
        if ":" in bare_spec:
            src, dst = bare_spec.split(":", 1)
            if src in _TRUNK_MAIN_REFS and dst in _TRUNK_MAIN_REFS:
                out[idx] = f"{force_prefix}HEAD:{dst}"
            continue
        if bare_spec in trunk_sources:
            out[idx] = f"{force_prefix}HEAD:main"
    return out


def _detect_git_subcommand(git_argv: Sequence[str]) -> str:
    return _find_git_subcommand(git_argv)[1]


def _detect_git_rpc_subcommand(raw_argv: Sequence[str]) -> str:
    """Return canonical subcommand label for host RPC execution evidence."""
    argv = list(raw_argv)
    if argv and argv[0] == GIT_SHIM_MARKER:
        argv = argv[1:]
    subcmd = _detect_git_subcommand(argv)
    if subcmd:
        return subcmd
    for tok in argv:
        if tok == "--":
            break
        if tok in ("-h", "--help"):
            return "help"
        if tok in ("-v", "-V", "--version"):
            return "version"
    return "bare"


def _rewrite_container_dash_c(
    git_argv: Sequence[str],
    *,
    container_workdir: str,
    worktree_dir: Path,
) -> list[str]:
    """Translate leading `-C <container_workdir[/sub]>` global options to host `worktree_dir` paths.

    Paths outside `container_workdir` (such as `/tmp/...`) or relative paths are left untouched
    so host filesystem paths outside the worker worktree are never silently aliased.
    """
    out = list(git_argv)
    root_p = PurePosixPath(posixpath.normpath(container_workdir))
    resolved_wt = worktree_dir.resolve()

    def _map_path(raw_path: str) -> str:
        if not raw_path or not raw_path.startswith("/"):
            return raw_path
        norm = posixpath.normpath(raw_path)
        target_p = PurePosixPath(norm)
        if target_p == root_p:
            return str(resolved_wt)
        if target_p.is_relative_to(root_p):
            rel = target_p.relative_to(root_p).as_posix()
            candidate = (resolved_wt / rel).resolve()
            if candidate.is_relative_to(resolved_wt):
                return str(candidate)
        return raw_path

    i = 0
    n = len(out)
    while i < n:
        tok = out[i]
        if tok == "--":
            break
        if tok == "-C" and i + 1 < n:
            out[i + 1] = _map_path(out[i + 1])
            i += 2
            continue
        if tok.startswith("-C") and len(tok) > 2:
            out[i] = "-C" + _map_path(tok[2:])
            i += 1
            continue
        if tok in _GIT_GLOBAL_OPTS_WITH_ARG:
            i += 2
            continue
        if tok.startswith("-"):
            i += 1
            continue
        break
    return out


def _path_variants(value: Path | str | None) -> tuple[Path | None, tuple[str, ...]]:
    """Return `(resolved_path, (resolved_str, raw_str_if_different))` with trailing slashes stripped."""
    if value is None:
        return None, ()
    raw = Path(value)
    resolved = raw.resolve()
    variants: list[str] = []
    for candidate in (str(resolved), str(raw)):
        cleaned = candidate.rstrip("/")
        if cleaned and cleaned not in variants:
            variants.append(cleaned)
    return resolved, tuple(variants)


def _rewrite_logical_remote_uri(
    git_argv: Sequence[str],
    *,
    bare_repo_dir: Path | None,
) -> list[str]:
    """Reverse-map logical `git-rpc://origin/main.git` remote URIs back to host `bare.git`."""
    out = list(git_argv)
    if bare_repo_dir is None:
        return out
    subcmd = _detect_git_subcommand(out)
    if subcmd in _LOGICAL_URI_SKIP_REWRITE_SUBCOMMANDS:
        return out
    bare_str = str(bare_repo_dir)
    prefix = f"{GIT_RPC_REMOTE_URI}/"

    def _map_uri(val: str) -> str:
        if val in (GIT_RPC_REMOTE_URI, prefix):
            return bare_str
        if val.startswith(prefix):
            return bare_str + "/" + val[len(prefix) :]
        return val

    for idx, tok in enumerate(out):
        if GIT_RPC_REMOTE_URI not in tok:
            continue
        mapped = _map_uri(tok)
        if mapped != tok:
            out[idx] = mapped
            continue
        if "=" in tok:
            lhs, sep, rhs = tok.partition("=")
            mapped_rhs = _map_uri(rhs)
            if mapped_rhs != rhs:
                out[idx] = lhs + sep + mapped_rhs
    return out


def _apply_git_path_projections(
    raw_stream: bytes,
    mappings: Sequence[tuple[str, str]],
    *,
    subcommand: str,
    is_stdout: bool,
) -> bytes:
    """Deterministically project host absolute paths in Git text streams to container paths.

    Binary safety:
    - Streams containing NUL (`\\x00`) are returned byte-for-byte untouched.
    - `stdout` of binary/pack subcommands (`archive`, `bundle`, `pack-objects`,
      `fast-export`, `cat-file`, `hash-object`) is returned byte-for-byte untouched.
    - Non-UTF-8 binary payloads are returned byte-for-byte untouched.
    """
    if not raw_stream or not mappings:
        return raw_stream
    if is_stdout and subcommand in _BINARY_STDOUT_GIT_SUBCOMMANDS:
        return raw_stream
    if b"\x00" in raw_stream:
        return raw_stream
    try:
        text = raw_stream.decode("utf-8")
    except UnicodeDecodeError:
        return raw_stream

    deduped: dict[str, str] = {}
    for host_path, target in mappings:
        cleaned = str(host_path).rstrip("/")
        if cleaned and cleaned not in deduped:
            deduped[cleaned] = target

    ordered = sorted(deduped.items(), key=lambda item: len(item[0]), reverse=True)
    projected = text
    for host_path, target in ordered:
        if host_path not in projected:
            continue
        pattern = re.compile(
            r"(?<![A-Za-z0-9._-])" + re.escape(host_path) + r"(?![A-Za-z0-9_-]|\.[A-Za-z0-9_-])"
        )
        if target == "/":
            projected = pattern.sub(
                lambda m, src=projected: "" if src[m.end() : m.end() + 1] == "/" else "/",
                projected,
            )
        else:
            projected = pattern.sub(lambda _m, rep=target: rep, projected)
    if projected == text:
        return raw_stream
    return projected.encode("utf-8")


class GitRpcServer:
    """Host AF_UNIX RPC server executing real host `git` inside each worker's worktree."""

    def __init__(
        self,
        sock_path: Path | str,
        *,
        container_workdir: str,
        events_log_path: Path,
        bare_repo_dir: Path | str | None = None,
        git_state_dir: Path | str | None = None,
        worktrees_repo_dir: Path | str | None = None,
        run_dir: Path | str | None = None,
        socket_mode: int = 0o666,
        on_trunk_publish: Callable[[str, str, str], None] | None = None,
        write_tracker: InFlightWriteTracker | None = None,
        on_trunk_writes_drained: Callable[[str], None] | None = None,
        cli_recorder: CliExecRecorderHub | None = None,
    ) -> None:
        self.sock_path = Path(sock_path)
        self.container_workdir = posixpath.normpath(container_workdir)
        self.events_log_path = Path(events_log_path)
        self.bare_repo_dir, self._bare_repo_variants = _path_variants(bare_repo_dir)
        self.git_state_dir, self._git_state_variants = _path_variants(git_state_dir)
        self.worktrees_repo_dir, self._worktrees_repo_variants = _path_variants(worktrees_repo_dir)
        self.run_dir, self._run_dir_variants = _path_variants(run_dir)
        self.socket_mode = socket_mode
        self._on_trunk_publish = on_trunk_publish
        self._write_tracker = write_tracker if write_tracker is not None else InFlightWriteTracker()
        self._on_trunk_writes_drained = on_trunk_writes_drained
        self._cli_recorder = cli_recorder
        self._last_exec_result = threading.local()

        self._worktrees: dict[str, Path] = {}
        self._worktree_variants: dict[str, tuple[str, ...]] = {}
        self._reclaim_callbacks: dict[str, Callable[[Sequence[str]], bool]] = {}
        self._grant_callbacks: dict[str, Callable[[], bool]] = {}
        self._exclude_relpaths: dict[str, frozenset[str]] = {}
        self._registry_lock = threading.RLock()
        self._git_repo_lock = threading.Lock()
        self._events_lock = threading.Lock()
        self._freeze_lock = threading.Lock()
        self._trunk_frozen = threading.Event()
        self._freeze_reason: str = ""

        self._stop = threading.Event()
        self._sock: socket.socket | None = None
        self._accept_thread: threading.Thread | None = None
        self._conn_lock = threading.Lock()
        self._conn_threads: set[threading.Thread] = set()

    def freeze_trunk(self, reason: str = "frozen", *, pinned_version: str = "") -> None:
        """Immediately reject all further Git push and mutating ref write ops."""
        self._write_tracker.freeze(reason, pinned_version=pinned_version)
        with self._freeze_lock:
            if not self._trunk_frozen.is_set():
                self._freeze_reason = str(reason or "frozen")
                self._trunk_frozen.set()

    def unfreeze_trunk(self) -> None:
        """Clear trunk freeze (used on B-line Multi-step-SWE step transitions)."""
        self._write_tracker.unfreeze()
        with self._freeze_lock:
            self._freeze_reason = ""
            self._trunk_frozen.clear()

    @property
    def write_tracker(self) -> InFlightWriteTracker:
        return self._write_tracker

    @property
    def is_trunk_frozen(self) -> bool:
        tracker = getattr(self, "_write_tracker", None)
        return self._trunk_frozen.is_set() or (tracker is not None and tracker.is_frozen)

    @property
    def freeze_reason(self) -> str:
        tracker = getattr(self, "_write_tracker", None)
        with self._freeze_lock:
            return self._freeze_reason or (tracker.freeze_reason if tracker is not None else "")

    def register_worker(
        self,
        worker_id: str,
        worktree_dir: Path,
        *,
        reclaim_ownership: Callable[[Sequence[str]], bool] | None = None,
        grant_ownership: Callable[[], bool] | None = None,
        exclude_relpaths: Sequence[str] = (),
    ) -> None:
        with self._registry_lock:
            resolved_wt, wt_variants = _path_variants(worktree_dir)
            assert resolved_wt is not None
            self._worktrees[worker_id] = resolved_wt
            self._worktree_variants[worker_id] = wt_variants
            if reclaim_ownership is not None:
                self._reclaim_callbacks[worker_id] = reclaim_ownership
            else:
                self._reclaim_callbacks.pop(worker_id, None)
            if grant_ownership is not None:
                self._grant_callbacks[worker_id] = grant_ownership
            else:
                self._grant_callbacks.pop(worker_id, None)
            norm_excludes = frozenset(
                p.strip("/") for p in exclude_relpaths if str(p).strip("/")
            )
            if norm_excludes:
                self._exclude_relpaths[worker_id] = norm_excludes
            else:
                self._exclude_relpaths.pop(worker_id, None)

    def unregister_worker(self, worker_id: str) -> None:
        with self._registry_lock:
            self._worktrees.pop(worker_id, None)
            self._worktree_variants.pop(worker_id, None)
            self._reclaim_callbacks.pop(worker_id, None)
            self._grant_callbacks.pop(worker_id, None)
            self._exclude_relpaths.pop(worker_id, None)

    def start(self) -> GitRpcServer:
        if self._sock is not None:
            return self
        self.sock_path.parent.mkdir(parents=True, exist_ok=True)
        self.sock_path.unlink(missing_ok=True)
        self.events_log_path.parent.mkdir(parents=True, exist_ok=True)

        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            _bind_unix_socket(sock, self.sock_path)
            os.chmod(self.sock_path, self.socket_mode)
            sock.listen(64)
            sock.settimeout(0.1)
        except Exception:
            sock.close()
            raise

        self._stop.clear()
        self._sock = sock
        self._accept_thread = threading.Thread(target=self._accept_loop, name="pf-git-rpc-accept", daemon=True)
        self._accept_thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        sock = self._sock
        self._sock = None
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.close()
        self.sock_path.unlink(missing_ok=True)
        accept_thread = self._accept_thread
        self._accept_thread = None
        if accept_thread is not None and accept_thread is not threading.current_thread():
            accept_thread.join(timeout=3.0)
        with self._conn_lock:
            threads = list(self._conn_threads)
        cur = threading.current_thread()
        for t in threads:
            if t is not cur:
                t.join(timeout=5.0)

    def _accept_loop(self) -> None:
        sock = self._sock
        if sock is None:
            return
        while not self._stop.is_set():
            try:
                conn, _ = sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            worker = threading.Thread(target=self._handle_conn, args=(conn,), name="pf-git-rpc-conn", daemon=True)
            with self._conn_lock:
                self._conn_threads.add(worker)
            worker.start()

    def _resolve_host_cwd(self, worktree_dir: Path, container_cwd: str) -> Path:
        if not container_cwd:
            return worktree_dir
        norm_cwd = posixpath.normpath(container_cwd)
        root_p = PurePosixPath(self.container_workdir)
        cwd_p = PurePosixPath(norm_cwd)
        if cwd_p == root_p:
            return worktree_dir
        if cwd_p.is_relative_to(root_p):
            rel = cwd_p.relative_to(root_p).as_posix()
            candidate = (worktree_dir / rel).resolve()
            if candidate.is_relative_to(worktree_dir) and candidate.is_dir():
                return candidate
        return worktree_dir

    def _resolve_bare_repo_dir(self, worktree_dir: Path, *, env: dict[str, str]) -> Path | None:
        """Resolve the authoritative `bare.git` directory for trunk-head telemetry."""
        if self.bare_repo_dir is not None and self.bare_repo_dir.is_dir():
            return self.bare_repo_dir
        sibling_bare = self.events_log_path.parent / "bare.git"
        if sibling_bare.is_dir():
            return sibling_bare
        proc = _run_host_git(
            ["config", "--get", "remote.origin.url"],
            cwd=worktree_dir,
            env=env,
            timeout_sec=15.0,
            check=False,
        )
        if proc.returncode == 0:
            url = proc.stdout.strip()
            if url:
                candidate = Path(url)
                if not candidate.is_absolute():
                    candidate = (worktree_dir / candidate).resolve()
                if candidate.is_dir():
                    return candidate
        return None

    def _project_git_output_paths(
        self,
        raw_stream: bytes,
        *,
        worktree_dir: Path,
        subcommand: str,
        is_stdout: bool,
        worker_id: str | None = None,
        bare_repo_dir: Path | None = None,
    ) -> bytes:
        """Project host absolute paths in a Git text stream to canonical container paths."""
        mappings: list[tuple[str, str]] = []

        # 1. Caller's own worktree -> container_workdir (e.g. `/app`).
        wt_variants: tuple[str, ...] = ()
        if worker_id is not None:
            with self._registry_lock:
                wt_variants = self._worktree_variants.get(worker_id, ())
        if not wt_variants:
            _, wt_variants = _path_variants(worktree_dir)
        for v in wt_variants:
            mappings.append((v, self.container_workdir))

        # 2. Bare trunk repo -> logical remote URI (`git-rpc://origin/main.git`).
        bare_variants = self._bare_repo_variants
        if not bare_variants:
            candidate_bare = bare_repo_dir
            if candidate_bare is None:
                sibling_bare = self.events_log_path.parent / "bare.git"
                if sibling_bare.is_dir():
                    candidate_bare = sibling_bare
            if candidate_bare is not None:
                _, bare_variants = _path_variants(candidate_bare)
        for v in bare_variants:
            mappings.append((v, GIT_RPC_REMOTE_URI))
            # `git fetch` strips a trailing `.git` suffix when printing `From <repo>` on stderr.
            if v.endswith(".git") and len(v) > 4:
                mappings.append((v[:-4], GIT_RPC_REMOTE_URI))

        # 3. Worktrees repository -> `/git/worktrees.git`.
        wt_repo_variants = self._worktrees_repo_variants
        inferred_git_state: Path | None = self.git_state_dir
        if inferred_git_state is None and self.events_log_path.parent.name == GIT_STATE_DIRNAME:
            inferred_git_state = self.events_log_path.parent
        if not wt_repo_variants:
            wt_repo_parent = inferred_git_state if inferred_git_state is not None else self.events_log_path.parent
            sibling_wt_repo = wt_repo_parent / "worktrees.git"
            if sibling_wt_repo.is_dir():
                _, wt_repo_variants = _path_variants(sibling_wt_repo)
        for v in wt_repo_variants:
            mappings.append((v, GIT_CONTAINER_WORKTREES_REPO_DIR))

        # 4. `git-state` dir and `run_dir` -> `/git`.
        git_state_variants = self._git_state_variants
        if not git_state_variants and inferred_git_state is not None:
            _, git_state_variants = _path_variants(inferred_git_state)
        for v in git_state_variants:
            mappings.append((v, GIT_CONTAINER_STATE_DIR))

        run_dir_variants = self._run_dir_variants
        if not run_dir_variants and inferred_git_state is not None and inferred_git_state.name == GIT_STATE_DIRNAME:
            _, run_dir_variants = _path_variants(inferred_git_state.parent)
        for v in run_dir_variants:
            mappings.append((v, GIT_CONTAINER_STATE_DIR))

        return _apply_git_path_projections(
            raw_stream,
            mappings,
            subcommand=subcommand,
            is_stdout=is_stdout,
        )

    def _append_event(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n"
        with self._events_lock, self.events_log_path.open("a", encoding="utf-8") as fh:
            fh.write(line)

    def _execute_git(self, frame: RpcRequestFrame) -> RpcResponseFrame:
        resp, outcome = self._execute_git_with_outcome(frame)
        self._last_exec_result.value = outcome
        return resp

    def _execute_git_with_outcome(self, frame: RpcRequestFrame) -> tuple[RpcResponseFrame, CliExecResult]:
        worker_id = frame.worker_id or frame.session_id
        if not worker_id:
            return (
                RpcResponseFrame(exit_code=2, stderr="git-rpc: missing PF_WORKER_ID\n"),
                CliExecResult.REJECTED,
            )
        with self._registry_lock:
            worktree_dir = self._worktrees.get(worker_id)
            reclaim_cb = self._reclaim_callbacks.get(worker_id)
            grant_cb = self._grant_callbacks.get(worker_id)
            exclude_rels = self._exclude_relpaths.get(worker_id, frozenset())
        if worktree_dir is None or not worktree_dir.is_dir():
            return (
                RpcResponseFrame(exit_code=1, stderr=f"git-rpc: unknown worktree for worker {worker_id!r}\n"),
                CliExecResult.REJECTED,
            )

        raw_argv = list(frame.argv)
        if raw_argv and raw_argv[0] == GIT_SHIM_MARKER:
            raw_argv = raw_argv[1:]
        env = _worker_git_env(worker_id)
        mapped_argv = _rewrite_container_dash_c(
            raw_argv,
            container_workdir=self.container_workdir,
            worktree_dir=worktree_dir,
        )
        effective_bare = self.bare_repo_dir
        if effective_bare is None and any(GIT_RPC_REMOTE_URI in tok for tok in mapped_argv):
            effective_bare = self._resolve_bare_repo_dir(worktree_dir, env=env)
        unaliased_argv = _rewrite_logical_remote_uri(mapped_argv, bare_repo_dir=effective_bare)
        git_argv = _rewrite_push_main_refspec(unaliased_argv, worker_id=worker_id)
        subcmd = _detect_git_subcommand(git_argv)
        host_cwd = self._resolve_host_cwd(worktree_dir, frame.cwd)

        is_help_flag = _git_argv_has_flag(git_argv, frozenset({"-h", "--help"}))
        is_abort_flag = _git_argv_has_flag(git_argv, frozenset({"--abort"}))
        is_trunk_write = (subcmd in _TRUNK_WRITE_GIT_SUBCOMMANDS) and (not is_help_flag)
        is_frozen_write = (subcmd in _FROZEN_REJECTED_GIT_SUBCOMMANDS) and (not is_help_flag)

        t0 = time.monotonic()
        track_sync_facts = subcmd in _SYNC_FACT_GIT_SUBCOMMANDS
        track_push_facts = subcmd == "push"
        write_op_id: str | None = None
        if is_trunk_write:
            write_op_id, reject_reason = self._write_tracker.begin_write(worker_id, subcmd)
            if write_op_id is None:
                reason = reject_reason or self.freeze_reason or "trunk_frozen"
                msg = f"git {subcmd}: rejected because trunk is frozen ({reason})\n"
                dur_ms = max(0, round((time.monotonic() - t0) * 1000.0))
                reject_record: dict[str, Any] = {
                    "ts": utc_now_iso(),
                    "worker_id": worker_id,
                    "subcommand": subcmd,
                    "argv": git_argv,
                    "exit_code": 1,
                    "conflict_detected": False,
                    "duration_ms": dur_ms,
                    "frozen_rejected": True,
                    "freeze_reason": reason,
                }
                if track_push_facts:
                    reject_record["trunk_head_changed"] = False
                    reject_record["effective_publish"] = False
                self._append_event(reject_record)
                return RpcResponseFrame(exit_code=1, stderr=msg), CliExecResult.REJECTED

        host_uid = os.getuid()
        reclaimed = False
        if (
            reclaim_cb is not None
            and host_uid != 0
            and subcmd in _WORKTREE_RECLAIM_GIT_SUBCOMMANDS
            and not (self._trunk_frozen.is_set() and is_frozen_write and write_op_id is None)
        ):
            root_foreign = False
            with contextlib.suppress(OSError):
                root_foreign = os.lstat(worktree_dir).st_uid != host_uid
            if root_foreign:
                foreign_rels: list[str] = []
            elif exclude_rels:
                foreign_rels = _find_foreign_owned_relpaths(
                    worktree_dir, host_uid, exclude_relpaths=exclude_rels
                )
            else:
                foreign_rels = _find_foreign_owned_relpaths(worktree_dir, host_uid)
            if root_foreign or foreign_rels:
                target_paths: Sequence[str] = (
                    (self.container_workdir,)
                    if (root_foreign or len(foreign_rels) > 64)
                    else tuple(posixpath.join(self.container_workdir, r) for r in foreign_rels)
                )
                with contextlib.suppress(Exception):
                    reclaim_cb(target_paths)
                reclaimed = True

        needs_repo_lock = subcmd in _MUTATING_GIT_SUBCOMMANDS or is_frozen_write
        lock_ctx: Any = self._git_repo_lock if needs_repo_lock else contextlib.nullcontext()
        conflict_detected = False
        head_changed = False
        refs_changed = False
        effective_sync = False
        trunk_head_changed = False
        effective_publish = False
        frozen_rejected = False
        bare_repo: Path | None = None
        trunk_head_after: str | None = None
        try:
            with lock_ctx:
                if write_op_id is None and self._trunk_frozen.is_set() and is_frozen_write:
                    frozen_rejected = True
                    reason = self.freeze_reason or "trunk_frozen"
                    msg = f"git {subcmd}: rejected because trunk is frozen ({reason})\n"
                    dur_ms = max(0, round((time.monotonic() - t0) * 1000.0))
                    reject_record = {
                        "ts": utc_now_iso(),
                        "worker_id": worker_id,
                        "subcommand": subcmd,
                        "argv": git_argv,
                        "exit_code": 1,
                        "conflict_detected": False,
                        "duration_ms": dur_ms,
                        "frozen_rejected": True,
                        "freeze_reason": reason,
                    }
                    if track_sync_facts:
                        reject_record["head_changed"] = False
                        reject_record["refs_changed"] = False
                        reject_record["effective_sync"] = False
                    if track_push_facts:
                        reject_record["trunk_head_changed"] = False
                        reject_record["effective_publish"] = False
                    self._append_event(reject_record)
                    return RpcResponseFrame(exit_code=1, stderr=msg), CliExecResult.REJECTED
                head_before: str | None = None
                origin_main_before: str | None = None
                trunk_head_before: str | None = None
                if track_sync_facts:
                    head_before = _rev_parse_ref(worktree_dir, "HEAD", env=env)
                    if subcmd == "fetch":
                        origin_main_before = _rev_parse_ref(worktree_dir, "refs/remotes/origin/main", env=env)
                if is_trunk_write:
                    bare_repo = self._resolve_bare_repo_dir(worktree_dir, env=env)
                    if bare_repo is not None:
                        trunk_head_before = _rev_parse_bare_ref(bare_repo, "refs/heads/main", env=env)

                raw_proc = _run_host_git(
                    git_argv,
                    cwd=host_cwd,
                    env=env,
                    timeout_sec=120.0,
                    check=False,
                    raw_bytes=True,
                )
                raw_out_obj = raw_proc.stdout
                raw_err_obj = raw_proc.stderr
                raw_stdout = (
                    bytes(raw_out_obj)
                    if isinstance(raw_out_obj, (bytes, bytearray))
                    else str(raw_out_obj or "").encode("utf-8")
                )
                raw_stderr = (
                    bytes(raw_err_obj)
                    if isinstance(raw_err_obj, (bytes, bytearray))
                    else str(raw_err_obj or "").encode("utf-8")
                )

                if subcmd in _CONFLICT_GIT_SUBCOMMANDS and not is_help_flag:
                    combined = (
                        raw_stdout.decode("utf-8", errors="replace")
                        + "\n"
                        + raw_stderr.decode("utf-8", errors="replace")
                    )
                    if "CONFLICT" in combined or "Automatic merge failed" in combined:
                        conflict_detected = True
                    elif raw_proc.returncode != 0:
                        unmerged = _run_host_git(
                            ["diff", "--name-only", "--diff-filter=U"],
                            cwd=worktree_dir,
                            env=env,
                            timeout_sec=15.0,
                            check=False,
                        )
                        conflict_detected = bool(unmerged.stdout.strip())

                if track_sync_facts:
                    head_after = _rev_parse_ref(worktree_dir, "HEAD", env=env)
                    head_changed = head_before != head_after
                    if subcmd == "fetch":
                        origin_main_after = _rev_parse_ref(worktree_dir, "refs/remotes/origin/main", env=env)
                        refs_changed = head_changed or (origin_main_before != origin_main_after)
                    else:
                        refs_changed = head_changed
                    effective_sync = bool(
                        subcmd in _CONFLICT_GIT_SUBCOMMANDS
                        and not is_help_flag
                        and not is_abort_flag
                        and (head_changed or conflict_detected)
                    )

                if is_trunk_write:
                    trunk_head_after = (
                        _rev_parse_bare_ref(bare_repo, "refs/heads/main", env=env)
                        if bare_repo is not None
                        else None
                    )
                    trunk_head_changed = trunk_head_before != trunk_head_after
                    effective_publish = bool(
                        raw_proc.returncode == 0
                        and not is_help_flag
                        and trunk_head_after is not None
                        and trunk_head_changed
                    )
                    if effective_publish and trunk_head_after is not None and self._on_trunk_publish is not None:
                        pub_summary = ""
                        if bare_repo is not None:
                            with contextlib.suppress(Exception):
                                log_proc = _run_host_git(
                                    [f"--git-dir={bare_repo}", "log", "-1", "--format=%s", trunk_head_after],
                                    cwd=bare_repo,
                                    env=env,
                                    timeout_sec=5.0,
                                    check=False,
                                )
                                if log_proc.returncode == 0:
                                    pub_summary = (log_proc.stdout or "").strip()
                        try:
                            # Recorded BEFORE removing write_op_id from tracker (global lock order).
                            self._on_trunk_publish(worker_id, trunk_head_after, pub_summary)
                        except Exception:
                            logger.warning(
                                "GitRpcServer on_trunk_publish callback failed for %s (%s)",
                                worker_id,
                                trunk_head_after,
                                exc_info=True,
                            )
        except subprocess.TimeoutExpired:
            dur_ms = max(0, round((time.monotonic() - t0) * 1000.0))
            timeout_record: dict[str, Any] = {
                "ts": utc_now_iso(),
                "worker_id": worker_id,
                "subcommand": subcmd,
                "argv": git_argv,
                "exit_code": 124,
                "conflict_detected": False,
                "duration_ms": dur_ms,
                "timed_out": True,
            }
            if track_sync_facts:
                timeout_record["head_changed"] = False
                timeout_record["refs_changed"] = False
                timeout_record["effective_sync"] = False
            if track_push_facts:
                timeout_record["trunk_head_changed"] = False
                timeout_record["effective_publish"] = False
            self._append_event(timeout_record)
            return RpcResponseFrame(exit_code=124, stderr="git: command timed out\n"), CliExecResult.ERROR
        finally:
            if (
                grant_cb is not None
                and not frozen_rejected
                and (reclaimed or subcmd in _WORKTREE_RECLAIM_GIT_SUBCOMMANDS)
            ):
                with contextlib.suppress(Exception):
                    grant_cb()
            if write_op_id is not None:
                drained = self._write_tracker.end_write(write_op_id)
                if drained and self._on_trunk_writes_drained is not None:
                    latest = trunk_head_after
                    if not latest and bare_repo is not None:
                        with contextlib.suppress(Exception):
                            latest = _rev_parse_bare_ref(bare_repo, "refs/heads/main", env=env)
                    try:
                        self._on_trunk_writes_drained(latest or "")
                    except Exception:
                        logger.warning(
                            "GitRpcServer on_trunk_writes_drained callback failed for %s",
                            worker_id,
                            exc_info=True,
                        )

        dur_ms = max(0, round((time.monotonic() - t0) * 1000.0))
        record: dict[str, Any] = {
            "ts": utc_now_iso(),
            "worker_id": worker_id,
            "subcommand": subcmd,
            "argv": git_argv,
            "exit_code": int(raw_proc.returncode),
            "conflict_detected": conflict_detected,
            "duration_ms": dur_ms,
        }
        if track_sync_facts:
            record["head_changed"] = head_changed
            record["refs_changed"] = refs_changed
            record["effective_sync"] = effective_sync
        if track_push_facts:
            record["trunk_head_changed"] = trunk_head_changed
            record["effective_publish"] = effective_publish
        self._append_event(record)
        projected_stdout = self._project_git_output_paths(
            raw_stdout,
            worktree_dir=worktree_dir,
            subcommand=subcmd,
            is_stdout=True,
            worker_id=worker_id,
            bare_repo_dir=bare_repo or effective_bare,
        )
        projected_stderr = self._project_git_output_paths(
            raw_stderr,
            worktree_dir=worktree_dir,
            subcommand=subcmd,
            is_stdout=False,
            worker_id=worker_id,
            bare_repo_dir=bare_repo or effective_bare,
        )
        rc = int(raw_proc.returncode)
        return (
            RpcResponseFrame.from_raw_bytes(
                exit_code=rc,
                stdout=projected_stdout,
                stderr=projected_stderr,
            ),
            CliExecResult.OK if rc == 0 else CliExecResult.NONZERO,
        )

    def _handle_conn(self, conn: socket.socket) -> None:
        cur = threading.current_thread()
        recorder = self._cli_recorder
        try:
            with conn:
                conn.settimeout(5.0)
                try:
                    raw_line = _read_jsonl_line(conn)
                except (TimeoutError, OSError):
                    return
                except ValueError as exc:
                    inv = (
                        recorder.begin_invocation(
                            family=str(CliExecFamily.GIT),
                            subcommand="invalid",
                            worker_id=None,
                        )
                        if recorder is not None
                        else None
                    )
                    resp = RpcResponseFrame(exit_code=2, stderr=f"git-rpc: invalid request: {exc}\n")
                    send_ok = True
                    try:
                        conn.sendall(resp.to_jsonl())
                    except OSError:
                        send_ok = False
                    if recorder is not None and inv is not None:
                        recorder.finish_invocation(
                            inv,
                            result=CliExecResult.REJECTED if send_ok else CliExecResult.NO_RESPONSE,
                            exit_code=resp.exit_code,
                        )
                    return
                if not raw_line:
                    return
                try:
                    frame = parse_rpc_client_frame(raw_line)
                except ValueError as exc:
                    inv = (
                        recorder.begin_invocation(
                            family=str(CliExecFamily.GIT),
                            subcommand="invalid",
                            worker_id=None,
                        )
                        if recorder is not None
                        else None
                    )
                    resp = RpcResponseFrame(exit_code=2, stderr=f"git-rpc: invalid request: {exc}\n")
                    send_ok = True
                    try:
                        conn.sendall(resp.to_jsonl())
                    except OSError:
                        send_ok = False
                    if recorder is not None and inv is not None:
                        recorder.finish_invocation(
                            inv,
                            result=CliExecResult.REJECTED if send_ok else CliExecResult.NO_RESPONSE,
                            exit_code=resp.exit_code,
                        )
                    return
                if isinstance(frame, RpcCancelFrame):
                    inv = (
                        recorder.begin_invocation(
                            family=str(CliExecFamily.GIT),
                            subcommand="cancel",
                            worker_id=None,
                        )
                        if recorder is not None
                        else None
                    )
                    resp = RpcResponseFrame(exit_code=130, cancelled=True)
                    send_ok = True
                    try:
                        conn.sendall(resp.to_jsonl())
                    except OSError:
                        send_ok = False
                    if recorder is not None and inv is not None:
                        recorder.finish_invocation(
                            inv,
                            result=CliExecResult.CANCELLED if send_ok else CliExecResult.NO_RESPONSE,
                            exit_code=resp.exit_code,
                        )
                    return

                assert isinstance(frame, RpcRequestFrame)
                inv = (
                    recorder.begin_invocation(
                        family=str(CliExecFamily.GIT),
                        subcommand=_detect_git_rpc_subcommand(frame.argv),
                        worker_id=frame.worker_id or frame.session_id,
                        attempt_id=frame.attempt_id,
                    )
                    if recorder is not None
                    else None
                )
                rec_result: CliExecResult
                self._last_exec_result.value = None
                try:
                    resp = self._execute_git(frame)
                except Exception as exc:
                    logger.exception("Unhandled error in git-rpc execution for argv=%r", frame.argv)
                    resp = RpcResponseFrame(exit_code=1, stderr=f"git-rpc: internal error: {exc}\n")
                    rec_result = CliExecResult.ERROR
                else:
                    recorded = getattr(self._last_exec_result, "value", None)
                    if isinstance(recorded, CliExecResult):
                        rec_result = recorded
                    elif resp.cancelled:
                        rec_result = CliExecResult.CANCELLED
                    else:
                        rec_result = CliExecResult.OK if resp.exit_code == 0 else CliExecResult.NONZERO
                try:
                    payload = resp.to_jsonl()
                except Exception as exc:
                    logger.exception("Failed to serialize git-rpc response")
                    resp = RpcResponseFrame(
                        exit_code=1,
                        stderr=f"git-rpc: response serialization error: {exc}\n",
                    )
                    rec_result = CliExecResult.ERROR
                    payload = resp.to_jsonl()
                send_ok = True
                try:
                    conn.settimeout(30.0)
                    conn.sendall(payload)
                except OSError:
                    send_ok = False
                if recorder is not None and inv is not None:
                    recorder.finish_invocation(
                        inv,
                        result=rec_result if send_ok else CliExecResult.NO_RESPONSE,
                        exit_code=resp.exit_code,
                    )
        finally:
            with self._conn_lock:
                self._conn_threads.discard(cur)


def _find_foreign_owned_relpaths(
    root: Path,
    host_uid: int,
    *,
    exclude_relpaths: frozenset[str] = frozenset(),
) -> list[str]:
    """Return top-most workspace-relative paths under `root` not owned by `host_uid`."""
    foreign: list[str] = []

    def _scan(cur: Path, rel_prefix: str) -> None:
        try:
            with os.scandir(cur) as it:
                entries = list(it)
        except OSError:
            if rel_prefix:
                foreign.append(rel_prefix)
            return
        for entry in entries:
            if entry.name == ".git" and not rel_prefix:
                continue
            rel = f"{rel_prefix}/{entry.name}" if rel_prefix else entry.name
            if rel in exclude_relpaths:
                continue
            try:
                st = entry.stat(follow_symlinks=False)
            except OSError:
                foreign.append(rel)
                continue
            if st.st_uid != host_uid:
                foreign.append(rel)
                continue
            if stat.S_ISDIR(st.st_mode):
                _scan(Path(entry.path), rel)

    _scan(root, "")
    return foreign


def _chown_worktree_owner_best_effort(
    container: AgentContainer,
    workdir: str,
    target_uid: int,
    target_gid: int,
    *,
    exclude_paths: Sequence[str] = (),
    only_uid: int | None = None,
    timeout_sec: float = 5.0,
) -> bool:
    """Best-effort chown a container worktree to `target_uid:target_gid` skipping mounts/excludes.

    Uses `find <workdir> -xdev ... -exec chown -h <uid>:<gid> {} +` so read-only anti-cheat
    overlays and `.git` metadata are not touched; falls back to `find` without `-uid` and
    finally `chown -Rh` for minimal containers lacking GNU `find` flags.
    """
    norm_wd = posixpath.normpath(workdir)
    if not norm_wd or norm_wd in ("/", "."):
        return False
    clean_excludes = sorted(
        {
            posixpath.normpath(p)
            for p in exclude_paths
            if p and posixpath.normpath(p) not in ("/", ".", norm_wd)
        }
    )
    target_owner = f"{int(target_uid)}:{int(target_gid)}"

    def _build_find_cmd(filter_uid: int | None) -> list[str]:
        cmd: list[str] = ["find", norm_wd, "-xdev"]
        if clean_excludes:
            cmd.append("(")
            for idx, ex in enumerate(clean_excludes):
                if idx > 0:
                    cmd.append("-o")
                cmd.extend(["-path", ex])
            cmd.extend([")", "-prune", "-o"])
        if filter_uid is not None:
            cmd.extend(["-uid", str(int(filter_uid))])
        cmd.extend(["-exec", "chown", "-h", target_owner, "{}", "+"])
        return cmd

    attempts = [_build_find_cmd(only_uid)]
    if only_uid is not None:
        attempts.append(_build_find_cmd(None))

    for find_cmd in attempts:
        try:
            res = container.exec(find_cmd, user="0:0", timeout_sec=timeout_sec)
            if res.exit_code == 0 and not res.timed_out:
                return True
            if res.timed_out:
                return False
        except Exception:
            pass

    with contextlib.suppress(Exception):
        fb = container.exec(
            ["chown", "-Rh", target_owner, norm_wd],
            user="0:0",
            timeout_sec=timeout_sec,
        )
        return fb.exit_code == 0 and not fb.timed_out
    return False


def _chown_container_paths_best_effort(
    container: AgentContainer,
    paths: Sequence[str],
    *,
    runs_as_root: bool,
    host_uid: int | None = None,
    host_gid: int | None = None,
    timeout_sec: float = 5.0,
) -> bool:
    """Best-effort chown writable bind-mounted paths to host uid:gid before container teardown."""
    if not runs_as_root or not paths:
        return False
    uid = os.getuid() if host_uid is None else int(host_uid)
    gid = os.getgid() if host_gid is None else int(host_gid)
    if uid == 0:
        return False
    clean_paths = [
        posixpath.normpath(p)
        for p in paths
        if p and posixpath.normpath(p) not in ("/", ".")
    ]
    if not clean_paths:
        return False
    target_owner = f"{uid}:{gid}"
    with contextlib.suppress(Exception):
        res = container.exec(
            ["chown", "-Rh", target_owner, *clean_paths],
            user="0:0",
            timeout_sec=timeout_sec,
        )
        return res.exit_code == 0 and not res.timed_out
    return False


class GitContextToolWorkspace:
    """Thin Git-arm workspace wrapper binding per-call `PF_ATTEMPT_ID` tokens for provable RPC attribution.

    Does NOT add `pf-trace` to Git, does NOT alter CLI arguments, and does NOT modify model-visible
    tool outputs. Background processes detached after the tool call ends lose active token binding
    and are never attributed via time windows.
    """

    def __init__(
        self,
        inner: Any,
        *,
        worker_id: str,
        cli_recorder: CliExecRecorderHub | None = None,
    ) -> None:
        self._inner = inner
        self._worker_id = str(worker_id)
        self._cli_recorder = cli_recorder
        self._call_ctx = threading.local()
        self._exec_lock = threading.Lock()
        self.identity = dict(getattr(inner, "identity", {}))

    def set_call_context(self, *, logical_id: str | None = None, call_id: str | None = None) -> None:
        self._call_ctx.logical_id = logical_id
        self._call_ctx.call_id = call_id
        inner_setter = getattr(self._inner, "set_call_context", None)
        if callable(inner_setter):
            inner_setter(logical_id=logical_id, call_id=call_id)

    def compaction_status(self) -> str:
        return str(self._inner.compaction_status())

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
        recorder = self._cli_recorder
        lid = getattr(self._call_ctx, "logical_id", None)
        cid = getattr(self._call_ctx, "call_id", None)
        if name != "bash" or recorder is None or not lid or not cid:
            return self._inner.call(name, arguments)

        call_token = f"gcall-{uuid.uuid4().hex[:16]}"
        exec_prefix = getattr(self._inner, "exec_prefix", None)
        can_inject_docker_env = (
            isinstance(exec_prefix, list)
            and len(exec_prefix) >= 3
            and exec_prefix[0] == "docker"
            and exec_prefix[1] == "exec"
        )
        if not can_inject_docker_env:
            return self._inner.call(name, arguments)

        recorder.bind_call_context(self._worker_id, call_token, str(lid), str(cid))
        try:
            with self._exec_lock:
                saved_prefix = list(exec_prefix)
                # Insert `-e PF_ATTEMPT_ID=<call_token>` immediately before `<container_id>`.
                self._inner.exec_prefix = [
                    *saved_prefix[:-1],
                    "-e",
                    f"{PF_ATTEMPT_ENV}={call_token}",
                    saved_prefix[-1],
                ]
                try:
                    return self._inner.call(name, arguments)
                finally:
                    self._inner.exec_prefix = saved_prefix
        finally:
            recorder.unbind_call_context(self._worker_id, call_token)


@dataclass
class GitWorkerHandle:
    """Live runtime handle for one Git-arm worker container and its private worktree."""

    worker_id: str
    session_id: str
    worktree_dir: Path
    container: AgentContainer
    container_name: str
    workspace: ContainerToolWorkspace | GitContextToolWorkspace
    compaction_snapshot: Callable[[], str]
    docker_bin: str = "docker"
    runs_as_root: bool = False
    container_uid: int | None = None
    reclaim_exclude_paths: tuple[str, ...] = ()
    reclaim_cb: Callable[[Sequence[str]], bool] | None = None
    grant_cb: Callable[[], bool] | None = None

    def is_container_alive(self) -> bool:
        return is_container_running(self.container.container_id or self.container_name, docker_bin=self.docker_bin)


def _invoke_reclaim_cb(
    reclaim_cb: Callable[..., Any] | None,
    *,
    container_workdir: str | None = None,
) -> None:
    """Invoke a 0-arg or 1-arg `(container_paths)` ownership-reclaim callback best-effort."""
    if reclaim_cb is None:
        return
    if container_workdir is not None:
        try:
            sig = inspect.signature(reclaim_cb)
            positional = [
                p
                for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
            if positional or has_varargs:
                reclaim_cb((container_workdir,))
                return
        except (TypeError, ValueError):
            reclaim_cb((container_workdir,))
            return
    reclaim_cb()


def _git_ls_tree_entry(repo_dir: Path, ref: str, rel_path: str) -> tuple[str, str] | None:
    """Return `(mode, blob_oid)` for `rel_path` at `ref`, or `None` if absent."""
    proc = _run_host_git(["ls-tree", ref, "--", rel_path], cwd=repo_dir, check=False)
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    first_line = proc.stdout.splitlines()[0]
    head_part, _, _ = first_line.partition("\t")
    parts = head_part.split()
    if len(parts) < 3 or parts[1] != "blob":
        return None
    return parts[0], parts[2]


def _git_read_blob_bytes(repo_dir: Path, oid: str) -> bytes | None:
    try:
        proc = subprocess.run(
            ["git", "cat-file", "blob", oid],
            cwd=str(repo_dir),
            capture_output=True,
            timeout=15.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout if proc.returncode == 0 else None


def _git_commit_matches_manifest(repo_dir: Path, ref: str, manifest: Any) -> bool:
    """Return True iff `ref` in `repo_dir` already contains every entry in `manifest` verbatim."""
    if not manifest.entries:
        return True
    for entry in manifest.entries:
        info = _git_ls_tree_entry(repo_dir, ref, entry.path)
        if info is None:
            return False
        mode_str, oid = info
        blob = _git_read_blob_bytes(repo_dir, oid)
        if blob is None:
            return False
        if entry.kind == "symlink":
            if mode_str != "120000":
                return False
            if os.fsdecode(blob) != (entry.target or ""):
                return False
        else:
            if mode_str not in ("100644", "100755"):
                return False
            if (mode_str == "100755") != bool(entry.executable):
                return False
            if hashlib.sha256(blob).hexdigest() != entry.sha256:
                return False
    return True


def _find_existing_git_step_overlay_commit(
    bare_repo_dir: Path,
    *,
    step_commit_subject: str,
    manifest: Any,
) -> str | None:
    """Locate an already-landed `harbor-step` system overlay commit in `bare.git` matching `manifest`."""
    proc = _run_host_git(
        ["log", "-n", "64", "--format=%H%x1f%an%x1f%ae%x1f%s", "refs/heads/main"],
        cwd=bare_repo_dir,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    for line in proc.stdout.splitlines():
        parts = line.split("\x1f", 3)
        if len(parts) != 4:
            continue
        sha, author, email, subject = (
            parts[0].strip(),
            parts[1].strip(),
            parts[2].strip(),
            parts[3].strip(),
        )
        is_system_author = (
            author in ("worker-harbor-step", "harbor-step")
            or email == "harbor-step@provenancefs.local"
        )
        if (
            is_system_author
            and subject == step_commit_subject
            and _git_commit_matches_manifest(bare_repo_dir, sha, manifest)
        ):
            return sha
    return None


def _inspect_git_worktree_collisions(
    wt_dir: Path,
    manifest: Any,
    *,
    source_root: Path,
    known_baseline_entries: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Diff/check `wt_dir` against `manifest` and return structured conflict evidence for colliding local edits."""
    from pf_runner.step_workspace import build_file_conflict_evidence, entry_matches_path_on_disk

    collisions: list[dict[str, Any]] = []
    for entry in manifest.entries:
        if entry_matches_path_on_disk(wt_dir, entry):
            continue
        dst = wt_dir / entry.path
        if not (dst.exists() or dst.is_symlink()):
            continue

        # Read current local state on disk.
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
            # Directory occupying a file/symlink slot -> definite collision!
            collisions.append(
                build_file_conflict_evidence(
                    rel_path=entry.path,
                    reason="type_mismatch",
                )
            )
            continue

        # Check whether disk content matches HEAD cleanly (no local edit).
        head_info = _git_ls_tree_entry(wt_dir, "HEAD", entry.path)
        baseline_sha: str | None = None
        if head_info is not None:
            head_mode, head_oid = head_info
            head_blob = _git_read_blob_bytes(wt_dir, head_oid)
            if head_blob is not None:
                baseline_sha = hashlib.sha256(head_blob).hexdigest()
                if head_mode == "120000" and local_sym is not None and local_sym == os.fsdecode(head_blob):
                    continue
                if (
                    head_mode in ("100644", "100755")
                    and local_bytes is not None
                    and local_bytes == head_blob
                    and local_exec == (head_mode == "100755")
                ):
                    continue

        # Check whether disk content matches an untouched prior-step overlay baseline.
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

        reason = "colliding_local_edit" if head_info is not None else "untracked_collision"
        collisions.append(
            build_file_conflict_evidence(
                rel_path=entry.path,
                reason=reason,
                local_bytes=local_bytes,
                local_symlink_target=local_sym,
                overlay_bytes=overlay_bytes,
                overlay_symlink_target=overlay_sym,
                baseline_sha256=baseline_sha,
            )
        )
    return collisions


def apply_single_git_step_workdir(
    step: MultiStepSpec,
    wt_dir: Path,
    *,
    reclaim_cb: Callable[..., Any] | None = None,
    grant_cb: Callable[[], Any] | None = None,
    container_workdir: str | None = None,
    bare_repo_dir: Path | None = None,
    worker_id: str = "w1",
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
    """Apply a Multi-step-SWE step's `workdir/` onto an N=1 Git worktree with crash-resilient inspection.

    - Inspects `wt_dir` against the input manifest before mutating disk; if all entries
      already match on disk, adopts the existing state with ZERO redundant writes.
    - When `preserve_local_edits=True`, diffs/checks each manifest path first, preserves
      colliding local edits untouched (never wiping the whole tree), writes structured
      conflict evidence, and applies all non-colliding entries cleanly.
    - Reclaims container UID ownership before overlaying (`skip_git=True`) and restores
      ownership afterward, preserving `.git`, commit history, and unrelated drafts.
    """
    from pf_runner.step_workspace import (
        MemberSyncStatus,
        WorkspacePrepStatus,
        apply_single_manifest_entry,
        entry_matches_path_on_disk,
        inspect_directory_against_manifest,
        scan_step_workdir_manifest,
        write_conflict_evidence_file,
    )

    _ = worker_ids, isolated_workers
    trunk_ver = (
        (_rev_parse_bare_ref(bare_repo_dir, "refs/heads/main") or None)
        if (bare_repo_dir is not None and bare_repo_dir.is_dir())
        else None
    )
    eff_baseline = target_baseline or trunk_ver
    eff_manifest = manifest if manifest is not None else scan_step_workdir_manifest(step, skip_gitkeep=True, skip_git=True)
    if not eff_manifest.has_overlay or eff_manifest.source_dir is None:
        return RuntimeStepOverlayResult(
            step_index=step.index,
            step_name=step.name,
            applied=False,
            skipped_files=eff_manifest.skipped_files,
            trunk_version_before=eff_baseline,
            trunk_version_after=trunk_ver or eff_baseline,
            trunk_advanced=False,
            status=str(WorkspacePrepStatus.NOT_REQUIRED),
        )

    now = utc_now_iso()
    inspection = inspect_directory_against_manifest(wt_dir, eff_manifest)
    if inspection["all_matched"]:
        if on_trunk_landed is not None:
            on_trunk_landed(
                trunk_before=eff_baseline,
                trunk_after=trunk_ver or eff_baseline,
                trunk_advanced=False,
                trunk_adopted=True,
            )
        member_rec = {
            "worker_id": worker_id,
            "status": str(MemberSyncStatus.SYNCED),
            "target_trunk_version": trunk_ver or eff_baseline,
            "synced_at": now,
            "adopted": True,
            "preserved_local_edits": [],
            "conflict_paths": [],
            "conflict_evidence_path": None,
        }
        if on_member_synced is not None:
            on_member_synced(worker_id, member_rec)
        return RuntimeStepOverlayResult(
            step_index=step.index,
            step_name=step.name,
            applied=True,
            applied_files=tuple(e.path for e in eff_manifest.entries),
            overwritten_files=(),
            skipped_files=eff_manifest.skipped_files,
            trunk_version_before=eff_baseline,
            trunk_version_after=trunk_ver or eff_baseline,
            trunk_advanced=False,
            synced_workers=(worker_id,),
            unsynced_workers=(),
            status=str(WorkspacePrepStatus.COMMITTED),
            trunk_adopted=True,
            member_sync={worker_id: member_rec},
        )

    applied_files: list[str] = []
    overwritten_files: list[str] = []
    collisions: list[dict[str, Any]] = []
    try:
        if reclaim_cb is not None:
            with contextlib.suppress(Exception):
                _invoke_reclaim_cb(reclaim_cb, container_workdir=container_workdir)
        if preserve_local_edits:
            collisions = _inspect_git_worktree_collisions(
                wt_dir,
                eff_manifest,
                source_root=eff_manifest.source_dir,
                known_baseline_entries=known_baseline_entries,
            )
            colliding_set = {str(c["path"]) for c in collisions}
            for entry in eff_manifest.entries:
                if entry.path in colliding_set:
                    continue
                if entry_matches_path_on_disk(wt_dir, entry):
                    applied_files.append(entry.path)
                    continue
                was_overwritten = apply_single_manifest_entry(eff_manifest.source_dir, wt_dir, entry)
                applied_files.append(entry.path)
                if was_overwritten:
                    overwritten_files.append(entry.path)
        else:
            overlay = overlay_step_workdir(step, wt_dir, skip_git=True)
            applied_files = list(overlay.applied_files)
            overwritten_files = list(overlay.overwritten_files)
    finally:
        if grant_cb is not None:
            with contextlib.suppress(Exception):
                grant_cb()

    if on_trunk_landed is not None:
        on_trunk_landed(
            trunk_before=eff_baseline,
            trunk_after=trunk_ver or eff_baseline,
            trunk_advanced=False,
            trunk_adopted=False,
        )

    conflict_ev_map: dict[str, str] = {}
    if collisions:
        conflict_paths = sorted({str(c["path"]) for c in collisions})
        ev_path: str | None = None
        if run_dir is not None:
            ev_path = write_conflict_evidence_file(
                run_dir,
                step_index=step.index,
                step_name=step.name,
                worker_id=worker_id,
                arm=str(Arm.GIT),
                target_trunk_version=trunk_ver or eff_baseline,
                conflicts=collisions,
            )
            conflict_ev_map[worker_id] = ev_path
        member_rec = {
            "worker_id": worker_id,
            "status": str(MemberSyncStatus.CONFLICT_PRESERVED),
            "target_trunk_version": trunk_ver or eff_baseline,
            "synced_at": utc_now_iso(),
            "adopted": False,
            "preserved_local_edits": conflict_paths,
            "conflict_paths": conflict_paths,
            "conflict_evidence_path": ev_path,
            "conflict_summary": {"count": len(collisions), "paths": conflict_paths},
        }
        synced_out: tuple[str, ...] = ()
        unsynced_out: tuple[str, ...] = (worker_id,)
    else:
        member_rec = {
            "worker_id": worker_id,
            "status": str(MemberSyncStatus.SYNCED),
            "target_trunk_version": trunk_ver or eff_baseline,
            "synced_at": utc_now_iso(),
            "adopted": False,
            "preserved_local_edits": [],
            "conflict_paths": [],
            "conflict_evidence_path": None,
        }
        synced_out = (worker_id,)
        unsynced_out = ()

    if on_member_synced is not None:
        on_member_synced(worker_id, member_rec)

    applied = bool(applied_files or collisions)
    return RuntimeStepOverlayResult(
        step_index=step.index,
        step_name=step.name,
        applied=applied,
        applied_files=tuple(sorted(applied_files)),
        overwritten_files=tuple(sorted(overwritten_files)),
        skipped_files=eff_manifest.skipped_files,
        trunk_version_before=eff_baseline,
        trunk_version_after=trunk_ver or eff_baseline,
        trunk_advanced=False,
        synced_workers=synced_out if applied else (),
        unsynced_workers=unsynced_out,
        status=str(WorkspacePrepStatus.COMMITTED),
        trunk_adopted=False,
        member_sync={worker_id: member_rec},
        conflict_evidence=conflict_ev_map,
    )


def _prepare_git_bin_dir(target_dir: Path, native_bin_dir: Path) -> None:
    """Populate read-only container bin dir for Git arm (board, pf-fsop, git shim; NO pf/pf-trace)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    for name in ("board", "pf-fsop"):
        src = native_bin_dir / name
        if not src.is_file():
            raise FileNotFoundError(f"Required C11 static binary missing: {src}. Run `make -C native all` first.")
        dst = target_dir / name
        shutil.copy2(src, dst)
        os.chmod(dst, 0o755)

    # Copy static C11 RPC client as hidden `.git-rpc` and install tiny POSIX `git` shim.
    pf_src = native_bin_dir / "pf"
    if not pf_src.is_file():
        raise FileNotFoundError(f"Required C11 static RPC binary missing: {pf_src}. Run `make -C native all` first.")
    git_rpc_dst = target_dir / ".git-rpc"
    shutil.copy2(pf_src, git_rpc_dst)
    os.chmod(git_rpc_dst, 0o755)

    # Strictly ensure `pf` and `pf-trace` are NOT exposed in Git arm.
    for forbidden in ("pf", "pf-trace"):
        bad = target_dir / forbidden
        if bad.exists() or bad.is_symlink():
            bad.unlink()

    git_shim = target_dir / "git"
    git_shim.write_text(
        "#!/bin/sh\n"
        f'exec env PF_RPC_SOCK="{GIT_RPC_SOCK}" "{CONTAINER_BIN_DIR}/.git-rpc" "{GIT_SHIM_MARKER}" "$@"\n',
        encoding="utf-8",
    )
    os.chmod(git_shim, 0o755)


class GitRuntime:
    """Symmetric Git worktree arm runtime managing bare repo, worktrees, containers, and GitRpcServer."""

    arm: Arm = Arm.GIT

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
        native_bin_dir: Path = DEFAULT_HOST_NATIVE_BIN_DIR,
        bash_timeout_sec: float = DEFAULT_BASH_TIMEOUT_SEC,
        fsop_timeout_sec: float = DEFAULT_FSOP_TIMEOUT_SEC,
        agent_image: str | None = None,
        cli_recorder: CliExecRecorderHub | None = None,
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
        # Keep Git and PF user fallback symmetric when host lacks user_allow_other.
        self.host_user_fallback = (
            (not is_user_allow_other_enabled()) if host_user_fallback is None else bool(host_user_fallback)
        )
        self.native_bin_dir = Path(native_bin_dir).resolve()
        self.bash_timeout_sec = float(bash_timeout_sec)
        self.fsop_timeout_sec = float(fsop_timeout_sec)

        self.git_state_dir = self.run_dir / GIT_STATE_DIRNAME
        self.bare_repo_dir = self.git_state_dir / "bare.git"
        self.worktrees_repo_dir = self.git_state_dir / "worktrees.git"
        self.worktrees_root = self.git_state_dir / "worktrees"
        self.seed_dir = self.git_state_dir / "seed"
        self.events_log_path = self.git_state_dir / GIT_EVENTS_FILENAME

        self.runtime_dir = self.run_dir / "runtime"
        self.bin_dir = self.runtime_dir / "bin"
        self.git_rpc_dir = self.runtime_dir / "git-rpc"
        self.git_rpc_sock = self.git_rpc_dir / "git.sock"
        self.review_root_dir = self.runtime_dir / "review"

        self._agent_image: str | None = agent_image
        self._image_path: str = _DEFAULT_CONTAINER_PATH
        self._seed_info: SeedWorkspaceInfo | None = None
        self._rpc_server: GitRpcServer | None = None
        self._lock = threading.RLock()
        self._write_tracker = InFlightWriteTracker()
        self._freeze_lock = threading.Lock()
        self._trunk_frozen = threading.Event()
        self._freeze_reason: str = ""
        self._closed = False
        self._workers: dict[str, GitWorkerHandle] = {}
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
        """Return cumulative collected container CPU ms per worker."""
        lock = getattr(self, "_lock", None)
        if lock is not None:
            with lock:
                cpu_map = getattr(self, "_container_cpu_ms_by_worker", None)
                return dict(cpu_map) if isinstance(cpu_map, dict) else {}
        cpu_map = getattr(self, "_container_cpu_ms_by_worker", None)
        return dict(cpu_map) if isinstance(cpu_map, dict) else {}

    def freeze_trunk(self, reason: str = "frozen", *, pinned_version: str = "") -> None:
        """Immediately reject all further Git push and mutating ref write ops."""
        tracker = getattr(self, "_write_tracker", None)
        if tracker is not None:
            tracker.freeze(reason, pinned_version=pinned_version)
        with self._freeze_lock:
            if not self._trunk_frozen.is_set():
                self._freeze_reason = str(reason or "frozen")
                self._trunk_frozen.set()
        srv = self._rpc_server
        if srv is not None:
            if pinned_version:
                srv.freeze_trunk(reason, pinned_version=pinned_version)
            else:
                srv.freeze_trunk(reason)

    def unfreeze_trunk(self) -> None:
        """Clear trunk freeze (used on B-line Multi-step-SWE step transitions)."""
        tracker = getattr(self, "_write_tracker", None)
        if tracker is not None:
            tracker.unfreeze()
        with self._freeze_lock:
            self._freeze_reason = ""
            self._trunk_frozen.clear()
        srv = self._rpc_server
        if srv is not None and callable(getattr(srv, "unfreeze_trunk", None)):
            srv.unfreeze_trunk()

    def in_flight_trunk_writes(self) -> tuple[dict[str, Any], ...]:
        """Return currently active trunk-mutating Git RPC writes."""
        return self._write_tracker.active_writes()

    def wait_in_flight_writes_drained(self, timeout_sec: float = 5.0) -> bool:
        """Wait for all already-admitted in-flight Git trunk writes to drain."""
        return self._write_tracker.wait_until_drained(timeout_sec)

    def acquire_finalize_gate(self) -> FinalizeGateResult:
        """Atomically block new Git trunk writes and read `bare.git` `refs/heads/main` if 0 writes are in flight."""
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
        return build_git_workspace_prompt(protocol=proto)

    def _init_bare_and_worktrees_repo(self) -> None:
        """Idempotently initialize `bare.git` (trunk `main`) and `worktrees.git` from seed workspace."""
        self.git_state_dir.mkdir(parents=True, exist_ok=True)
        self.worktrees_root.mkdir(parents=True, exist_ok=True)

        if self._agent_image is None:
            self._agent_image = self.adapter.ensure_agent_image(self.spec)
        self._image_path = inspect_image_default_path(self._agent_image, docker_bin=self.adapter.docker_bin)

        if not self.bare_repo_dir.exists():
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

            # 1. Create authoritative center bare repo (`main`).
            _run_host_git(["init", "--quiet", "--bare", "--initial-branch=main", str(self.bare_repo_dir)], cwd=self.git_state_dir)

            # 2. Seed initial commit on `main` via temporary working directory and push to `bare.git`.
            with tempfile.TemporaryDirectory(prefix="pf-git-seed-", dir=self.git_state_dir) as tmp:
                tmp_dir = Path(tmp)
                _run_host_git(["init", "--quiet", "--initial-branch=main"], cwd=tmp_dir)
                _copy_seed_without_git(self.seed_dir, tmp_dir)
                _run_host_git(["add", "-A"], cwd=tmp_dir, env=_worker_git_env("seed"))
                _run_host_git(
                    ["commit", "--quiet", "--allow-empty", "-m", f"seed: initialize {self.spec.slug}"],
                    cwd=tmp_dir,
                    env=_worker_git_env("seed"),
                )
                _run_host_git(["remote", "add", "origin", str(self.bare_repo_dir)], cwd=tmp_dir)
                _run_host_git(["push", "--quiet", "-u", "origin", "main"], cwd=tmp_dir, env=_worker_git_env("seed"))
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

        if not self.worktrees_repo_dir.exists():
            _run_host_git(
                ["clone", "--quiet", "--bare", str(self.bare_repo_dir), str(self.worktrees_repo_dir)],
                cwd=self.git_state_dir,
            )
            # Configure origin fetch refspec so `origin/main` tracks `bare.git` `refs/heads/main`.
            _run_host_git(
                ["config", "remote.origin.fetch", "+refs/heads/*:refs/remotes/origin/*"],
                cwd=self.worktrees_repo_dir,
            )
            # Remove local `main` branch in `worktrees.git` so `bare.git` is the single trunk authority,
            # while keeping HEAD under `refs/heads/` as required by `git worktree add`.
            _run_host_git(["fetch", "--quiet", "origin"], cwd=self.worktrees_repo_dir)
            _run_host_git(["branch", "-f", "_worktree_base", "origin/main"], cwd=self.worktrees_repo_dir)
            _run_host_git(["symbolic-ref", "HEAD", "refs/heads/_worktree_base"], cwd=self.worktrees_repo_dir)
            _run_host_git(["branch", "-D", "main"], cwd=self.worktrees_repo_dir, check=False)
            _run_host_git(["config", "pull.rebase", "false"], cwd=self.worktrees_repo_dir)
            _run_host_git(["config", "push.default", "upstream"], cwd=self.worktrees_repo_dir)
            _configure_relative_worktrees(self.worktrees_repo_dir)

    def _ensure_worker_worktree(self, worker_id: str) -> Path:
        wt_dir = self.worktrees_root / worker_id
        branch_name = f"worker/{worker_id}"
        if wt_dir.is_dir() and (wt_dir / ".git").exists():
            # Preserve existing worktree on `--resume`!
            return wt_dir

        _run_host_git(["worktree", "prune"], cwd=self.worktrees_repo_dir, check=False)
        _run_host_git(["fetch", "--quiet", "origin"], cwd=self.worktrees_repo_dir)
        branch_exists = (
            _run_host_git(
                ["show-ref", "--verify", "--quiet", f"refs/heads/{branch_name}"],
                cwd=self.worktrees_repo_dir,
                check=False,
            ).returncode
            == 0
        )
        if branch_exists:
            _run_host_git(["worktree", "add", "--quiet", str(wt_dir), branch_name], cwd=self.worktrees_repo_dir)
        else:
            _run_host_git(
                ["worktree", "add", "--quiet", "-b", branch_name, str(wt_dir), "origin/main"],
                cwd=self.worktrees_repo_dir,
            )
        _run_host_git(["config", f"branch.{branch_name}.remote", "origin"], cwd=wt_dir)
        _run_host_git(["config", f"branch.{branch_name}.merge", "refs/heads/main"], cwd=wt_dir)
        _run_host_git(["config", "pull.rebase", "false"], cwd=wt_dir)
        _run_host_git(["config", "push.default", "upstream"], cwd=wt_dir)
        return wt_dir

    def current_trunk_version(self) -> str:
        """Return authoritative `bare.git` `refs/heads/main` commit SHA (or empty string if absent)."""
        if not self.bare_repo_dir.is_dir():
            return ""
        return _rev_parse_bare_ref(self.bare_repo_dir, "refs/heads/main") or ""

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
        """Overlay a Multi-step-SWE step's `workdir/` onto Git trunk and cleanly sync worker worktrees.

        - No-op (zero noise commits) when `step.workdir_dir` is absent or yields 0 applicable files.
        - Inspects `bare.git` `refs/heads/main` BEFORE committing: if this step's overlay commit
          (or exact manifest tree) already landed before a crash, adopts it with ZERO duplicate commit.
        - Bypasses `GitRpcServer` so host-side step transitions never pollute `git-state/events.jsonl`.
        - For each worker worktree, tracks sync individually: adopts if already ancestor-synced,
          otherwise diffs/checks colliding paths first, attempts fast-forward or clean merge while
          preserving unrelated dirty WIP and `.git` history; rolls back cleanly via `git merge --abort`
          on collision/conflict, writes structured conflict evidence, and reports that worker in
          `unsynced_workers` (never wiping the whole tree).
        """
        from pf_runner.step_workspace import (
            MemberSyncStatus,
            WorkspacePrepStatus,
            scan_step_workdir_manifest,
            write_conflict_evidence_file,
        )

        trunk_before_fast = self.current_trunk_version() or None
        eff_manifest = manifest if manifest is not None else scan_step_workdir_manifest(step, skip_gitkeep=True, skip_git=True)
        if not eff_manifest.has_overlay or eff_manifest.source_dir is None:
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
        step_commit_subject = f"step({step.index}): overlay workdir for {step.name}"

        with self._lock:
            rpc_srv = self._rpc_server
            repo_lock: Any = rpc_srv._git_repo_lock if rpc_srv is not None else contextlib.nullcontext()
            with repo_lock:
                trunk_before = self.current_trunk_version() or None
                eff_baseline = target_baseline or trunk_before
                if not self.bare_repo_dir.is_dir():
                    raise RuntimeError(f"Git bare repository not initialized at {self.bare_repo_dir}")

                trunk_advanced = False
                trunk_adopted = False
                target_commit: str | None = None
                applied_files: tuple[str, ...] = tuple(e.path for e in eff_manifest.entries)
                overwritten_files: tuple[str, ...] = ()

                # 1. Inspect actual `bare.git` trunk BEFORE mutating: adopt if already landed!
                existing_ov_sha = _find_existing_git_step_overlay_commit(
                    self.bare_repo_dir,
                    step_commit_subject=step_commit_subject,
                    manifest=eff_manifest,
                )
                if existing_ov_sha is not None:
                    trunk_adopted = True
                    target_commit = existing_ov_sha
                elif _git_commit_matches_manifest(self.bare_repo_dir, "refs/heads/main", eff_manifest):
                    trunk_adopted = True
                    target_commit = trunk_before
                else:
                    with tempfile.TemporaryDirectory(prefix="pf-git-step-overlay-", dir=self.git_state_dir) as tmp:
                        tmp_parent = Path(tmp)
                        tmp_dir = tmp_parent / "repo"
                        _run_host_git(
                            ["clone", "--quiet", "--branch", "main", str(self.bare_repo_dir), str(tmp_dir)],
                            cwd=tmp_parent,
                        )
                        overlay = overlay_step_workdir(step, tmp_dir, skip_git=True)
                        applied_files = overlay.applied_files
                        overwritten_files = overlay.overwritten_files
                        if not overlay.applied_files:
                            return RuntimeStepOverlayResult(
                                step_index=step.index,
                                step_name=step.name,
                                applied=False,
                                applied_files=(),
                                overwritten_files=(),
                                skipped_files=overlay.skipped_files,
                                trunk_version_before=eff_baseline,
                                trunk_version_after=trunk_before,
                                trunk_advanced=False,
                                status=str(WorkspacePrepStatus.NOT_REQUIRED),
                            )

                        status_proc = _run_host_git(["status", "--porcelain"], cwd=tmp_dir)
                        if status_proc.stdout.strip():
                            step_env = _worker_git_env("harbor-step")
                            _run_host_git(["add", "-A"], cwd=tmp_dir, env=step_env)
                            _run_host_git(
                                ["commit", "--quiet", "-m", step_commit_subject],
                                cwd=tmp_dir,
                                env=step_env,
                            )
                            _run_host_git(["push", "--quiet", "origin", "main"], cwd=tmp_dir, env=step_env)
                            trunk_advanced = True
                        else:
                            trunk_adopted = True

                trunk_after = self.current_trunk_version() or trunk_before
                if target_commit is None:
                    target_commit = trunk_after
                if trunk_after != trunk_before:
                    trunk_advanced = True

                if on_trunk_landed is not None:
                    on_trunk_landed(
                        trunk_before=eff_baseline,
                        trunk_after=trunk_after,
                        trunk_advanced=trunk_advanced,
                        trunk_adopted=trunk_adopted,
                    )

                synced: list[str] = []
                unsynced: list[str] = []
                member_sync: dict[str, dict[str, Any]] = {}
                conflict_evidence_map: dict[str, str] = {}

                if (trunk_advanced or trunk_adopted) and self.worktrees_repo_dir.is_dir():
                    _run_host_git(["fetch", "--quiet", "origin"], cwd=self.worktrees_repo_dir)

                    worker_wt_map: dict[str, Path] = {}
                    if self.worktrees_root.is_dir():
                        for entry in sorted(self.worktrees_root.iterdir()):
                            if entry.is_dir() and (entry / ".git").exists():
                                worker_wt_map[entry.name] = entry
                    if rpc_srv is not None:
                        with rpc_srv._registry_lock:
                            for wid, wt_path in rpc_srv._worktrees.items():
                                if wt_path.is_dir() and (wt_path / ".git").exists():
                                    worker_wt_map[wid] = wt_path
                    for wid, handle in self._workers.items():
                        if handle.worktree_dir.is_dir() and (handle.worktree_dir / ".git").exists():
                            worker_wt_map[wid] = handle.worktree_dir

                    ordered_workers = sorted(
                        set(worker_wt_map.keys()) | (set(str(w) for w in worker_ids) if worker_ids else set())
                    )
                    for wid in ordered_workers:
                        if wid in isolated_set:
                            m_rec = {
                                "worker_id": wid,
                                "status": str(MemberSyncStatus.ISOLATED),
                                "target_trunk_version": trunk_after,
                                "synced_at": utc_now_iso(),
                                "adopted": False,
                                "preserved_local_edits": [],
                                "conflict_paths": [],
                                "conflict_evidence_path": None,
                            }
                            member_sync[wid] = m_rec
                            if on_member_synced is not None:
                                on_member_synced(wid, m_rec)
                            continue

                        wt_dir = worker_wt_map.get(wid)
                        if wt_dir is None:
                            continue

                        # If worker's HEAD already contains `target_commit`, adopt without touching local edits!
                        if target_commit:
                            anc_proc = _run_host_git(
                                ["merge-base", "--is-ancestor", target_commit, "HEAD"],
                                cwd=wt_dir,
                                check=False,
                            )
                            if anc_proc.returncode == 0:
                                m_rec = {
                                    "worker_id": wid,
                                    "status": str(MemberSyncStatus.SYNCED),
                                    "target_trunk_version": trunk_after,
                                    "synced_at": utc_now_iso(),
                                    "adopted": True,
                                    "preserved_local_edits": [],
                                    "conflict_paths": [],
                                    "conflict_evidence_path": None,
                                }
                                member_sync[wid] = m_rec
                                synced.append(wid)
                                if on_member_synced is not None:
                                    on_member_synced(wid, m_rec)
                                continue

                        handle = self._workers.get(wid)
                        reclaim_cb = handle.reclaim_cb if handle is not None else None
                        grant_cb = handle.grant_cb if handle is not None else None
                        if rpc_srv is not None and (reclaim_cb is None or grant_cb is None):
                            with rpc_srv._registry_lock:
                                if reclaim_cb is None:
                                    reclaim_cb = rpc_srv._reclaim_callbacks.get(wid)
                                if grant_cb is None:
                                    grant_cb = rpc_srv._grant_callbacks.get(wid)

                        worker_env = _worker_git_env(wid)
                        try:
                            if reclaim_cb is not None:
                                with contextlib.suppress(Exception):
                                    reclaim_cb((self.spec.workdir,))

                            pre_collisions = _inspect_git_worktree_collisions(
                                wt_dir,
                                eff_manifest,
                                source_root=eff_manifest.source_dir,
                            )

                            ff = _run_host_git(
                                ["merge", "--ff-only", "--quiet", "origin/main"],
                                cwd=wt_dir,
                                env=worker_env,
                                check=False,
                            )
                            if ff.returncode == 0:
                                m_rec = {
                                    "worker_id": wid,
                                    "status": str(MemberSyncStatus.SYNCED),
                                    "target_trunk_version": trunk_after,
                                    "synced_at": utc_now_iso(),
                                    "adopted": False,
                                    "preserved_local_edits": [],
                                    "conflict_paths": [],
                                    "conflict_evidence_path": None,
                                }
                                member_sync[wid] = m_rec
                                synced.append(wid)
                                if on_member_synced is not None:
                                    on_member_synced(wid, m_rec)
                                continue

                            mg = _run_host_git(
                                ["merge", "--no-edit", "--quiet", "origin/main"],
                                cwd=wt_dir,
                                env=worker_env,
                                check=False,
                            )
                            if mg.returncode == 0:
                                m_rec = {
                                    "worker_id": wid,
                                    "status": str(MemberSyncStatus.SYNCED),
                                    "target_trunk_version": trunk_after,
                                    "synced_at": utc_now_iso(),
                                    "adopted": False,
                                    "preserved_local_edits": [],
                                    "conflict_paths": [],
                                    "conflict_evidence_path": None,
                                }
                                member_sync[wid] = m_rec
                                synced.append(wid)
                            else:
                                has_merge_head = (
                                    _run_host_git(
                                        ["rev-parse", "--verify", "--quiet", "MERGE_HEAD"],
                                        cwd=wt_dir,
                                        check=False,
                                    ).returncode
                                    == 0
                                )
                                if has_merge_head:
                                    _run_host_git(
                                        ["merge", "--abort"],
                                        cwd=wt_dir,
                                        env=worker_env,
                                        check=False,
                                    )
                                collisions_final = pre_collisions
                                if not collisions_final:
                                    collisions_final = _inspect_git_worktree_collisions(
                                        wt_dir,
                                        eff_manifest,
                                        source_root=eff_manifest.source_dir,
                                    )
                                if not collisions_final:
                                    st_out = _run_host_git(
                                        ["status", "--porcelain"], cwd=wt_dir, check=False
                                    ).stdout
                                    dirty_paths = [
                                        ln[3:].strip() for ln in st_out.splitlines() if len(ln) > 3 and ln[3:].strip()
                                    ]
                                    collisions_final = [
                                        {
                                            "path": p,
                                            "reason": "git_merge_conflict",
                                            "recorded_at": utc_now_iso(),
                                        }
                                        for p in dirty_paths
                                    ] or [
                                        {
                                            "path": "",
                                            "reason": "git_merge_conflict",
                                            "detail": (mg.stderr or mg.stdout or "").strip()[:512],
                                            "recorded_at": utc_now_iso(),
                                        }
                                    ]
                                conflict_paths = sorted({str(c.get("path") or "") for c in collisions_final if c.get("path")})
                                ev_rel = write_conflict_evidence_file(
                                    self.run_dir,
                                    step_index=step.index,
                                    step_name=step.name,
                                    worker_id=wid,
                                    arm=str(Arm.GIT),
                                    target_trunk_version=trunk_after,
                                    conflicts=collisions_final,
                                )
                                conflict_evidence_map[wid] = ev_rel
                                m_rec = {
                                    "worker_id": wid,
                                    "status": str(MemberSyncStatus.CONFLICT_PRESERVED),
                                    "target_trunk_version": trunk_after,
                                    "synced_at": utc_now_iso(),
                                    "adopted": False,
                                    "preserved_local_edits": conflict_paths,
                                    "conflict_paths": conflict_paths,
                                    "conflict_evidence_path": ev_rel,
                                    "conflict_summary": {"count": len(collisions_final), "paths": conflict_paths},
                                }
                                member_sync[wid] = m_rec
                                unsynced.append(wid)
                            if on_member_synced is not None:
                                on_member_synced(wid, m_rec)
                        finally:
                            if grant_cb is not None:
                                with contextlib.suppress(Exception):
                                    grant_cb()

                return RuntimeStepOverlayResult(
                    step_index=step.index,
                    step_name=step.name,
                    applied=True,
                    applied_files=applied_files,
                    overwritten_files=overwritten_files,
                    skipped_files=eff_manifest.skipped_files,
                    trunk_version_before=eff_baseline,
                    trunk_version_after=trunk_after,
                    trunk_advanced=trunk_advanced,
                    synced_workers=tuple(synced),
                    unsynced_workers=tuple(unsynced),
                    status=str(WorkspacePrepStatus.COMMITTED),
                    trunk_adopted=trunk_adopted,
                    member_sync=member_sync,
                    conflict_evidence=conflict_evidence_map,
                )

    def _on_trunk_publish(self, worker_id: str, trunk_version: str, summary: str) -> None:
        if isinstance(self.board, FreeCollabBoardService):
            self.board.record_trunk_publish(worker_id, trunk_version, summary=summary)

    def _on_trunk_writes_drained(self, latest_trunk_version: str) -> None:
        if isinstance(self.board, FreeCollabBoardService):
            self.board.on_trunk_writes_drained(latest_trunk_version or self.current_trunk_version())

    def prepare(self, worker_ids: Sequence[str]) -> None:
        """Initialize or reattach Git bare repo, worktrees, bin dir, and `GitRpcServer`."""
        with self._lock:
            self._closed = False
            self._init_bare_and_worktrees_repo()
            _prepare_git_bin_dir(self.bin_dir, self.native_bin_dir)
            self.review_root_dir.mkdir(parents=True, exist_ok=True)
            with contextlib.suppress(OSError):
                os.chmod(self.review_root_dir, 0o755)
            if self._rpc_server is None:
                self._rpc_server = GitRpcServer(
                    self.git_rpc_sock,
                    container_workdir=self.spec.workdir,
                    events_log_path=self.events_log_path,
                    bare_repo_dir=self.bare_repo_dir,
                    git_state_dir=self.git_state_dir,
                    worktrees_repo_dir=self.worktrees_repo_dir,
                    run_dir=self.run_dir,
                    socket_mode=0o666,
                    on_trunk_publish=self._on_trunk_publish,
                    write_tracker=self._write_tracker,
                    on_trunk_writes_drained=self._on_trunk_writes_drained,
                    cli_recorder=self._cli_recorder,
                ).start()
                if self._trunk_frozen.is_set() or self._write_tracker.is_frozen:
                    self._rpc_server.freeze_trunk(
                        self.freeze_reason,
                        pinned_version=self._write_tracker.pinned_version,
                    )
            for wid in worker_ids:
                wt = self._ensure_worker_worktree(wid)
                self._rpc_server.register_worker(wid, wt)

    def compaction_snapshot(self, worker_id: str) -> str:
        """Return symmetric Git arm compaction snapshot (`git status -s` + board status/list)."""
        wt = self.worktrees_root / worker_id
        is_free = getattr(self.board, "protocol_mode", None) == BoardProtocol.FREE_COLLAB

        def _git_status() -> str:
            if not wt.is_dir():
                return ""
            proc = _run_host_git(["status", "--short", "--branch"], cwd=wt, timeout_sec=15.0, check=False)
            raw = (proc.stdout or proc.stderr).strip()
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

        return build_git_workspace_snapshot(
            _git_status,
            board_list_fn=_board_list,
            board_section_title="board status" if is_free else "board list",
            board_empty_text="(empty board status)" if is_free else "(no board tasks)",
        )

    def start_worker(self, worker_id: str) -> GitWorkerHandle:
        """Start an isolated Docker container mounted onto `worker_id`'s private `git worktree`."""
        with self._lock:
            if worker_id in self._workers:
                return self._workers[worker_id]
            assert self._agent_image is not None
            assert self._rpc_server is not None
            wt_dir = self._ensure_worker_worktree(worker_id)
            self._rpc_server.register_worker(worker_id, wt_dir)

            session_id = worker_id
            host_uid = os.getuid()
            host_gid = os.getgid()
            effective_user = f"{host_uid}:{host_gid}" if self.host_user_fallback else None
            effective_home = "/tmp" if self.host_user_fallback else None
            if self.host_user_fallback:
                container_uid = host_uid
                container_gid = host_gid
                runs_as_root = host_uid == 0
            elif self._seed_info is not None:
                container_uid = self._seed_info.runtime_info.uid
                container_gid = self._seed_info.runtime_info.gid
                runs_as_root = container_uid == 0
            else:
                container_uid = 0
                container_gid = 0
                runs_as_root = True

            needs_uid_reclaim = container_uid != host_uid
            needs_container_ownership = False
            if not self.host_user_fallback and container_uid != 0 and container_uid != host_uid:
                info = self._seed_info.runtime_info if self._seed_info is not None else None
                if info is None or info.workdir_mode is None:
                    needs_container_ownership = True
                else:
                    wd_uid = info.workdir_uid if info.workdir_uid is not None else 0
                    wd_gid = info.workdir_gid if info.workdir_gid is not None else 0
                    needs_container_ownership = is_dir_writable_by(
                        info.workdir_mode, wd_uid, wd_gid, container_uid, container_gid
                    )

            is_free_board = getattr(self.board, "protocol_mode", None) == BoardProtocol.FREE_COLLAB
            worker_board_rpc_dir = self.board_rpc_dir / worker_id
            effective_board_rpc_dir = (
                worker_board_rpc_dir if (is_free_board and worker_board_rpc_dir.is_dir()) else self.board_rpc_dir
            )
            extra_mount_list = [
                MountSpec(source=str(self.bin_dir), target=CONTAINER_BIN_DIR, read_only=True),
                MountSpec(source=str(self.git_rpc_dir), target=GIT_RPC_DIR, read_only=False),
                MountSpec(source=str(effective_board_rpc_dir), target=BOARD_RPC_DIR, read_only=False),
            ]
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
                BOARD_RPC_SOCK_ENV: BOARD_RPC_SOCK,
                BOARD_PROTOCOL_ENV: "free" if is_free_board else "legacy",
            }
            if effective_home is not None:
                extra_env["HOME"] = effective_home

            ac_mounts = self._seed_info.anti_cheat_mounts if self._seed_info is not None else ()
            cname = f"{container_prefix_for_run_id(self.run_id)}git-{self.run_id.lower()}-{worker_id}-{os.getpid()}"
            # Sanitize docker container name length/chars.
            cname = "".join(ch if (ch.isalnum() or ch in "._-") else "-" for ch in cname)[:63].strip("-")

            ctr = self.adapter.start_agent_container(
                self.spec,
                wt_dir,
                container_name=cname,
                allow_internet=self.allow_internet,
                host_user_fallback=self.host_user_fallback,
                run_id=self.run_id,
                arm=Arm.GIT,
                worker_id=worker_id,
                session_id=session_id,
                extra_mounts=extra_mounts,
                extra_env=extra_env,
                protect_anti_cheat=bool(ac_mounts),
                image=self._agent_image,
                runtime_info=self._seed_info.runtime_info if self._seed_info is not None else None,
            )
            assert ctr.container_id is not None

            ac_targets = tuple(m.target for m in ac_mounts)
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
                    _ctr: AgentContainer = ctr,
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
                    ctr,
                    norm_wd,
                    container_uid,
                    container_gid,
                    exclude_paths=grant_excludes,
                )

                def _grant_cb(
                    _ctr: AgentContainer = ctr,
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
                self._rpc_server.register_worker(
                    worker_id,
                    wt_dir,
                    reclaim_ownership=reclaim_cb,
                    grant_ownership=grant_cb,
                    exclude_relpaths=ac_relpaths,
                )

            def _snap_cb(wid: str = worker_id) -> str:
                return self.compaction_snapshot(wid)

            base_ws = ContainerToolWorkspace(
                ctr.container_id,
                workdir=self.spec.workdir,
                user=effective_user,
                home=effective_home,
                fsop_bin=CONTAINER_FSOP_BIN,
                trace_bin=CONTAINER_TRACE_BIN,
                trace_enabled=False,
                bash_timeout_sec=self.bash_timeout_sec,
                fsop_timeout_sec=self.fsop_timeout_sec,
                snapshot_callback=_snap_cb,
                allowed_bind_mounts=tuple(m.target for m in ac_mounts),
            )
            workspace: ContainerToolWorkspace | GitContextToolWorkspace = (
                GitContextToolWorkspace(
                    base_ws,
                    worker_id=worker_id,
                    cli_recorder=self._cli_recorder,
                )
                if self._cli_recorder is not None
                else base_ws
            )
            handle = GitWorkerHandle(
                worker_id=worker_id,
                session_id=session_id,
                worktree_dir=wt_dir,
                container=ctr,
                container_name=cname,
                workspace=workspace,
                compaction_snapshot=_snap_cb,
                docker_bin=self.adapter.docker_bin,
                runs_as_root=runs_as_root,
                container_uid=container_uid,
                reclaim_exclude_paths=ac_targets,
                reclaim_cb=reclaim_cb,
                grant_cb=grant_cb,
            )
            self._workers[worker_id] = handle
            return handle

    def _reclaim_worker_worktree_on_teardown(self, handle: GitWorkerHandle) -> None:
        host_uid = os.getuid()
        host_gid = os.getgid()
        if host_uid == 0:
            return
        container_uid = getattr(handle, "container_uid", None)
        needs_reclaim = handle.runs_as_root or (container_uid is not None and container_uid != host_uid)
        if not needs_reclaim:
            return
        excludes = getattr(handle, "reclaim_exclude_paths", ())
        if excludes:
            _chown_worktree_owner_best_effort(
                handle.container,
                self.spec.workdir,
                host_uid,
                host_gid,
                exclude_paths=excludes,
                timeout_sec=3.0,
            )
        else:
            _chown_container_paths_best_effort(
                handle.container,
                (self.spec.workdir,),
                runs_as_root=True,
                host_uid=host_uid,
                host_gid=host_gid,
                timeout_sec=3.0,
            )

    def stop_worker_containers(self, worker_ids: Sequence[str]) -> None:
        """Force-stop only live containers for `worker_ids` without closing worktrees or GitRpcServer."""
        for wid in worker_ids:
            with self._lock:
                handle = self._workers.get(wid)
            if handle is None or getattr(handle, "_container_stopped", False):
                continue
            if handle.is_container_alive():
                self._reclaim_worker_worktree_on_teardown(handle)
                self._record_container_cpu(handle.worker_id, handle.container, docker_bin=handle.docker_bin)
                with contextlib.suppress(Exception):
                    handle.container.remove(force=True)
                handle._container_stopped = True  # type: ignore[attr-defined]

    def stop_worker(self, worker_id: str, *, isolated: bool = False) -> None:
        """Stop and remove a single worker's Docker container while preserving its worktree."""
        _ = isolated
        with self._lock:
            handle = self._workers.pop(worker_id, None)
            rpc_srv = self._rpc_server
        if handle is not None:
            if not getattr(handle, "_container_stopped", False):
                self._reclaim_worker_worktree_on_teardown(handle)
            if rpc_srv is not None:
                rpc_srv.register_worker(
                    worker_id,
                    handle.worktree_dir,
                    reclaim_ownership=None,
                    grant_ownership=None,
                )
            if not getattr(handle, "_container_stopped", False):
                self._record_container_cpu(handle.worker_id, handle.container, docker_bin=handle.docker_bin)
                with contextlib.suppress(Exception):
                    handle.container.remove(force=True)
                handle._container_stopped = True  # type: ignore[attr-defined]

    def materialize_version(self, version: str, dest_dir: Path) -> Path:
        """Archive an exact commit SHA from `bare.git` cleanly into `dest_dir`."""
        target = Path(dest_dir).resolve()
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)
        if not self.bare_repo_dir.exists():
            return target
        clean_ref = str(version or "").strip()
        if not clean_ref:
            raise ValueError("Git materialize_version requires a non-empty commit SHA or ref")
        resolved = _rev_parse_bare_ref(self.bare_repo_dir, f"{clean_ref}^{{commit}}")
        if not resolved:
            raise RuntimeError(f"Git commit {clean_ref!r} not found in {self.bare_repo_dir}")

        with tempfile.TemporaryFile() as archive_fh:
            proc = subprocess.run(
                ["git", "-c", "safe.directory=*", f"--git-dir={self.bare_repo_dir}", "archive", "--format=tar", resolved],
                env=_clean_git_env(),
                stdin=subprocess.DEVNULL,
                stdout=archive_fh,
                stderr=subprocess.PIPE,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Failed to archive Git commit {resolved} from {self.bare_repo_dir}: "
                    f"{proc.stderr.decode('utf-8', errors='replace').strip()}"
                )
            archive_fh.seek(0)
            with tarfile.open(fileobj=archive_fh, mode="r:") as tf:
                tf.extractall(target, filter="tar")
        return target

    def host_review_dir_for_epoch(self, epoch: int) -> Path:
        return self.review_root_dir / f"epoch-{int(epoch)}"

    def prepare_review_view(self, epoch: int, trunk_version: str) -> tuple[str, str]:
        """Atomically materialize read-only review snapshot for `(epoch, trunk_version)`."""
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

    def export_trunk(self, dest_dir: Path, *, expected_version: str | None = None) -> Path:
        """Export authoritative `bare.git` `refs/heads/main` (strictly pinning `expected_version` when set)."""
        target = Path(dest_dir).resolve()
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)
        if not self.bare_repo_dir.exists():
            return target

        actual_head = _rev_parse_bare_ref(self.bare_repo_dir, "refs/heads/main")
        if expected_version is not None and str(expected_version).strip():
            exp = str(expected_version).strip()
            if actual_head != exp:
                raise RuntimeError(
                    f"Git trunk head mismatch during export: expected {exp}, actual {actual_head}"
                )
            ref_to_archive = exp
        else:
            ref_to_archive = actual_head or "main"

        return self.materialize_version(ref_to_archive, target)

    def checkpoint_state(self) -> None:
        """Ensure all host Git metadata is safely flushed (no-op beyond git atomic refs)."""
        return None

    def close(self) -> None:
        """Idempotently tear down `GitRpcServer` first, then all worker containers cleanly."""
        # Phase 1: Freeze trunk writes and stop GitRpcServer (close socket + drain in-flight threads).
        self.freeze_trunk("runtime_closing")
        with self._lock:
            srv = self._rpc_server
            self._rpc_server = None
            handles = list(self._workers.values())
            self._workers.clear()

        if srv is not None:
            with contextlib.suppress(Exception):
                srv.close()

        # Phase 2: Short-timeout chown + unconditional docker rm -f for all worker containers.
        for handle in handles:
            if not getattr(handle, "_container_stopped", False):
                self._reclaim_worker_worktree_on_teardown(handle)
                self._record_container_cpu(handle.worker_id, handle.container, docker_bin=handle.docker_bin)
            with contextlib.suppress(Exception):
                handle.container.remove(force=True)
            handle._container_stopped = True  # type: ignore[attr-defined]

        with self._lock:
            self._closed = True
