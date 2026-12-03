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
import hashlib
import json
import logging
import os
import shutil
import sqlite3
import stat
import subprocess
import tempfile
import time
import uuid
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pf_core.activity import ActivityRecorder, list_activities
from pf_core.contracts import (
    CONTAINER_BIN_DIR,
    PF_TRACE_DIR,
    STORE_DB_FILENAME,
    STORE_REQUIRED_TABLES,
)
from pf_core.mount import MountedSession, is_user_allow_other_enabled
from pf_core.store import Store
from pf_core.validation import StatusReport, ValidationRunner, format_status_text
from pf_runner.compaction import (
    COMPACTION_SECTION_TITLES,
    Tier2CompactionResult,
    compact_tier2,
)
from pf_runner.contracts import (
    DEFAULT_COMPACT_TAIL_TOKENS,
    DOCKER_LABEL_ARM,
    DOCKER_LABEL_RUN_ID,
    DOCKER_LABEL_SESSION_ID,
    Arm,
    IntegrityWarning,
    RunMode,
    utc_now_iso,
)
from pf_runner.host_archive import archive, encode, summarize_session_usage
from pf_runner.host_loop import (
    DEFAULT_HOST_NATIVE_BIN_DIR,
    SYSTEM,
    ContainerToolWorkspace,
    LocalToolWorkspace,
    run_session,
)
from pf_runner.host_provider import Provider, send

logger = logging.getLogger(__name__)

FORK_MANIFEST_SCHEMA_VERSION = "pf.fork_manifest.v1"
FORK_MANIFEST_FILENAME = "manifest.json"
FORK_SUMMARY_FILENAME = "compacted_summary.json"
FORK_WORKSPACE_DIRNAME = "workspace"
FORK_PREFIX_SESSION_DB = "prefix_session.sqlite3"
DEFAULT_PREFIX_SESSION_ID = "prefix_s1"

# Binaries permitted inside a silent-prefix container: STRICTLY NO `pf` CLI!
SILENT_PREFIX_ALLOWED_BINS: tuple[str, ...] = ("pf-fsop", "pf-trace")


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


def compute_workspace_digest(root: str | Path) -> WorkspaceDigest:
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


def copy_workspace_tree(src: str | Path, dst: str | Path) -> None:
    """Losslessly copy a workspace directory tree preserving files, symlinks, and permissions."""
    src_root = Path(src).resolve()
    dst_root = Path(dst).resolve()
    if dst_root.exists():
        shutil.rmtree(dst_root)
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


def _audit_zero_pf_leakage(
    *,
    bin_dir: Path | None,
    messages: Sequence[dict[str, Any]],
    container_id: str | None = None,
) -> dict[str, Any]:
    """Audit that the silent prefix had zero `pf` CLI mounted and zero `pf_context` leakage."""
    mounted_bins = sorted(p.name for p in bin_dir.iterdir()) if (bin_dir is not None and bin_dir.is_dir()) else []
    pf_cli_in_bin = "pf" in mounted_bins

    pf_cli_in_container = False
    pf_env_in_container: list[str] = []
    if container_id is not None:
        probe = subprocess.run(
            ["docker", "exec", container_id, "/bin/sh", "-c", f"test -e {CONTAINER_BIN_DIR}/pf && echo PRESENT || echo ABSENT"],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        pf_cli_in_container = probe.stdout.strip() == "PRESENT"
        insp = subprocess.run(
            ["docker", "inspect", "--type=container", container_id],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        if insp.returncode == 0:
            info = json.loads(insp.stdout)[0]
            for entry in info.get("Config", {}).get("Env") or []:
                k = entry.partition("=")[0]
                if k in ("PF_RPC_SOCK", "PF_SESSION_ID", "PF_CONTEXT"):
                    pf_env_in_container.append(k)

    pf_context_refs = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str) and "pf_context" in content:
            pf_context_refs += 1

    clean = (not pf_cli_in_bin) and (not pf_cli_in_container) and (not pf_env_in_container) and (pf_context_refs == 0)
    return {
        "zero_pf_leakage_verified": clean,
        "mounted_binaries": mounted_bins,
        "pf_cli_in_bin": pf_cli_in_bin,
        "pf_cli_in_container": pf_cli_in_container,
        "pf_env_in_container": pf_env_in_container,
        "pf_context_references": pf_context_refs,
    }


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
    schema_version: str = FORK_MANIFEST_SCHEMA_VERSION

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
) -> str:
    """Start an isolated Docker container for silent-prefix execution (ZERO `pf` CLI, ptrace enabled)."""
    cname = f"tb4-r1-prefix-{uuid.uuid4().hex[:10]}"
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
        f"{mountpoint}:{workdir}:rw",
        "-v",
        f"{bin_dir}:{CONTAINER_BIN_DIR}:ro",
        "-v",
        f"{trace_dir}:{PF_TRACE_DIR}:rw",
        "-w",
        workdir,
    ]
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


def run_silent_prefix(
    *,
    source_dir: str | Path,
    checkpoint_dir: str | Path,
    provider: Provider,
    task: str,
    fork_at_tokens: int | None = None,
    fork_at_turns: int | None = None,
    session_id: str = DEFAULT_PREFIX_SESSION_ID,
    system: str = SYSTEM,
    transport: Callable[[Provider, str, str, dict[str, Any]], dict[str, Any]] = send,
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
) -> SilentPrefixResult:
    """Execute Track B silent-prefix capture and freeze a symmetric checkpoint.

    - Mounts a real `libfuse3` session over `source_dir` via `Store` + `MountedSession`.
    - Captures file edits and `bash` commands silently via FUSE + `pf-trace` + `ActivityRecorder`.
    - Mounts ZERO `pf` CLI in the container and leaks ZERO `pf_context`.
    - Freezes workspace tree + 5-section compacted summary + `store.sqlite3` + `cas/` + `manifest.json`
      into `checkpoint_dir`, then guarantees clean unmount & container removal.
    """
    if fork_at_tokens is None and fork_at_turns is None:
        raise ValueError("Specify at least one of fork_at_tokens or fork_at_turns")
    if fork_at_tokens is not None and fork_at_tokens <= 0:
        raise ValueError(f"fork_at_tokens must be > 0: {fork_at_tokens!r}")
    if fork_at_turns is not None and fork_at_turns <= 0:
        raise ValueError(f"fork_at_turns must be > 0: {fork_at_turns!r}")

    src_path = Path(source_dir).resolve(strict=True)
    ckpt_dir = Path(checkpoint_dir).resolve()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    native_bins = Path(native_bin_dir).resolve()
    effective_run_id = run_id or f"silent-prefix-{uuid.uuid4().hex[:8]}"

    # Working scratch area outside checkpoint_dir so final checkpoint is completely clean.
    work_root = Path(tempfile.mkdtemp(prefix="pf-silent-prefix-"))
    os.chmod(work_root, 0o700)
    pf_state_dir = work_root / "pf-state"
    pf_state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    store_db_path = pf_state_dir / STORE_DB_FILENAME
    mount_parent = work_root / "mnt-parent"
    mount_parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    mountpoint = mount_parent / "workspace"
    mountpoint.mkdir(mode=0o755, exist_ok=True)
    session_dir = work_root / "prefix-session"
    trace_dir = work_root / "pf-trace"
    trace_dir.mkdir(mode=0o777 if docker_image else 0o700, parents=True, exist_ok=True)
    prefix_bin_dir = work_root / "prefix-bin"
    _prepare_silent_prefix_bin_dir(prefix_bin_dir, native_bins)

    container_id: str | None = None
    mounted: MountedSession | None = None
    store: Store | None = None
    ctl_sock_tmp_dir: Path | None = None
    leakage_audit: dict[str, Any] = {}

    try:
        # 1. Seed PF store and dispatch silent prefix session.
        store = Store.initialize(store_db_path, src_path, origin="track-b-seed")
        store.dispatch(session_id, worker_id="prefix")

        # Determine allow_other and container user fallback when host /etc/fuse.conf lacks user_allow_other.
        allow_other_avail = is_user_allow_other_enabled()
        effective_allow_other = (
            allow_other_avail if (docker_image is not None and allow_other is None) else allow_other
        )
        effective_container_user = container_user
        if docker_image is not None and effective_container_user is None and not allow_other_avail:
            effective_container_user = f"{os.getuid()}:{os.getgid()}"

        # 2. Mount real libfuse3 session (using AF_UNIX-safe short control socket path).
        ctl_sock, ctl_sock_tmp_dir = _short_control_sock_path(pf_state_dir / "sessions" / session_id / "mount-ctl.sock")
        mounted = MountedSession(
            store_db_path,
            session_id,
            mountpoint,
            allow_other=effective_allow_other,
            fallback_to_private=True,
            control_sock=ctl_sock,
        )
        mounted.start()

        recorder = ActivityRecorder(store, session_id, boundary=mounted)

        # Neutral, PF-free objective snapshot callback for silent-prefix compaction.
        def _neutral_snapshot() -> str:
            files = sorted(
                p.relative_to(mountpoint).as_posix()
                for p in mountpoint.rglob("*")
                if p.is_file() or p.is_symlink()
            )
            listing = "\n".join(files[:200]) if files else "(empty workspace)"
            return f"[Silent Prefix Workspace Files ({len(files)})]\n{listing}"

        # 3. Create workspace backend (Docker container or host-local FUSE dir) with ZERO `pf` CLI.
        if docker_image is not None:
            container_id = _start_silent_prefix_container(
                image=docker_image,
                mountpoint=mountpoint,
                bin_dir=prefix_bin_dir,
                trace_dir=trace_dir,
                workdir=container_workdir,
                run_id=effective_run_id,
                session_id=session_id,
                user=effective_container_user,
            )
            workspace: Any = ContainerToolWorkspace(
                container_id,
                workdir=container_workdir,
                user=effective_container_user,
                trace_enabled=True,
                host_trace_dir=trace_dir,
                container_trace_dir=PF_TRACE_DIR,
                activity_recorder=recorder,
                boundary=mounted,
                snapshot_callback=_neutral_snapshot,
                expose_act_id=False,
            )
        else:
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

        # 4. Run host execution loop until fork trigger is reached.
        prefix_state = run_session(
            session_dir,
            provider,
            workspace,
            task=task,
            transport=transport,
            wait=wait,
            system=system,
            snapshot_callback=_neutral_snapshot,
            compact_threshold_tokens=compact_threshold_tokens,
            compact_tail_tokens=compact_tail_tokens,
            stop_after_turns=fork_at_turns,
            stop_at_tokens=fork_at_tokens,
            wall_timeout_sec=wall_timeout_sec,
            git_commit_short=git_commit_short,
        )

        # 5. Audit ZERO PF leakage BEFORE tearing down container.
        leakage_audit = _audit_zero_pf_leakage(
            bin_dir=prefix_bin_dir,
            messages=prefix_state.get("messages") or [],
            container_id=container_id,
        )

        # 6. Produce final 5-section compacted handoff summary using the same provider.
        with archive(session_dir) as db:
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
            )
            usage_summary = summarize_session_usage(db)

        # 7. Freeze FUSE view and export exact workspace tree to `<checkpoint_dir>/workspace/`.
        mounted.freeze()
        ckpt_workspace = ckpt_dir / FORK_WORKSPACE_DIRNAME
        copy_workspace_tree(mountpoint, ckpt_workspace)
        ws_digest = compute_workspace_digest(ckpt_workspace)

        # Collect captured PF telemetry counts before closing store.
        activities_captured = len(list_activities(store, session_id, limit=10_000))
        events_captured = len(store.events(session_id))

        # 8. Tear down container & FUSE mount cleanly BEFORE snapshotting SQLite.
        if container_id is not None:
            _remove_container(container_id)
            container_id = None
        mounted.stop()
        mounted = None
        store.close()
        store = None

        # 9. Checkpoint WAL and copy `store.sqlite3` + `cas/` + `prefix_session.sqlite3` into `<checkpoint_dir>`.
        _checkpoint_sqlite_wal(store_db_path)
        shutil.copy2(store_db_path, ckpt_dir / STORE_DB_FILENAME)
        src_cas = pf_state_dir / "cas"
        dst_cas = ckpt_dir / "cas"
        if dst_cas.exists():
            shutil.rmtree(dst_cas)
        if src_cas.is_dir():
            shutil.copytree(src_cas, dst_cas)

        prefix_db_src = session_dir / "session.sqlite3"
        _checkpoint_sqlite_wal(prefix_db_src)
        shutil.copy2(prefix_db_src, ckpt_dir / FORK_PREFIX_SESSION_DB)

        # 10. Persist compacted summary and manifest.
        summary_payload = {
            "summary_text": t2.summary_text,
            "sections": dict(t2.sections),
            "section_titles": list(COMPACTION_SECTION_TITLES),
            "compaction_usage": t2.compaction_usage.to_dict(),
            "rebuilt_messages": t2.messages,
            "tail_tokens_est": t2.tail_tokens_est,
            "kept_tail_messages": t2.kept_tail_messages,
        }
        (ckpt_dir / FORK_SUMMARY_FILENAME).write_text(
            json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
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
            git_commit_short=git_commit_short,
        )
        (ckpt_dir / FORK_MANIFEST_FILENAME).write_text(manifest.to_json(), encoding="utf-8")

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
    finally:
        if container_id is not None:
            _remove_container(container_id)
        if mounted is not None:
            mounted.stop()
        if store is not None:
            store.close()
        if ctl_sock_tmp_dir is not None:
            shutil.rmtree(ctl_sock_tmp_dir, ignore_errors=True)
        shutil.rmtree(work_root, ignore_errors=True)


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
                self._mounted.stop()
            finally:
                self._mounted = None
        if self._store is not None:
            try:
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
) -> ResumedForkContext:
    """Instantiate a symmetric Git or PF arm workspace from a frozen Track B `<checkpoint_dir>`.

    Guarantees:
    - Byte-identical initial workspace between `--arm git` and `--arm pf`.
    - For `--arm pf`, clones `store.sqlite3` + `cas/` into `<output_dir>/pf-state/`
      so the PF arm can immediately query silently captured prefix history.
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
    initial_messages = list(summary_data.get("rebuilt_messages") or [])

    warnings = _verify_checkpoint_integrity(ckpt_dir, manifest, arm=target_arm)
    ckpt_ws = ckpt_dir / FORK_WORKSPACE_DIRNAME

    if target_arm == Arm.GIT:
        ws_dir = out_dir / "workspace"
        copy_workspace_tree(ckpt_ws, ws_dir)
        git_dir: Path | None = None
        if init_separate_git_dir:
            git_dir = out_dir / "git-repo.git"
            env = {
                **os.environ,
                "GIT_DIR": str(git_dir),
                "GIT_WORK_TREE": str(ws_dir),
                "GIT_AUTHOR_NAME": "ProvenanceFS",
                "GIT_AUTHOR_EMAIL": "pf@local",
                "GIT_COMMITTER_NAME": "ProvenanceFS",
                "GIT_COMMITTER_EMAIL": "pf@local",
            }
            subprocess.run(["git", "init", "--quiet"], env=env, check=True, capture_output=True)
            subprocess.run(["git", "add", "-A"], env=env, check=True, capture_output=True)
            subprocess.run(
                ["git", "commit", "--allow-empty", "--quiet", "-m", "track-b fork checkpoint"],
                env=env,
                check=True,
                capture_output=True,
            )
        digest = compute_workspace_digest(ws_dir)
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
            store_path=None,
            session_id=None,
            git_dir=git_dir,
            warnings=warnings,
        )

    # PF arm: clone store.sqlite3 + cas/ into `<output_dir>/pf-state/`.
    pf_state_dir = out_dir / "pf-state"
    pf_state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    dst_store_path = pf_state_dir / STORE_DB_FILENAME
    shutil.copy2(ckpt_dir / manifest.store_filename, dst_store_path)

    src_cas = ckpt_dir / "cas"
    dst_cas = pf_state_dir / "cas"
    if dst_cas.exists():
        shutil.rmtree(dst_cas)
    if src_cas.is_dir():
        shutil.copytree(src_cas, dst_cas)

    store = Store(dst_store_path)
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
                control_sock=ctl_sock,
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
            store_path=dst_store_path,
            session_id=manifest.prefix_session_id,
            warnings=warnings,
            _store=store,
            _mounted=mounted,
            _ctl_sock_tmp_dir=ctl_sock_tmp_dir,
        )
    except BaseException:
        if mounted is not None:
            mounted.stop()
        store.close()
        if ctl_sock_tmp_dir is not None:
            shutil.rmtree(ctl_sock_tmp_dir, ignore_errors=True)
        raise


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
    parser.add_argument("--checkpoint-dir", default=None, help="Target checkpoint directory for silent-prefix")
    parser.add_argument("--config", default=None, help="Provider YAML config for silent-prefix")
    parser.add_argument("--task", default=None, help="Task prompt for silent-prefix")
    parser.add_argument("--docker-image", default=None, help="Optional Docker image for container silent-prefix")
    parser.add_argument("--workdir", default="/workspace", help="Container workdir for Docker silent-prefix")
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
        if not (args.source and args.checkpoint_dir and args.config and args.task):
            parser.error("--mode silent-prefix requires --source, --checkpoint-dir, --config, and --task")
        provider = Provider.load(args.config)
        res = run_silent_prefix(
            source_dir=args.source,
            checkpoint_dir=args.checkpoint_dir,
            provider=provider,
            task=args.task,
            fork_at_tokens=args.fork_at_tokens,
            fork_at_turns=args.fork_at_turns,
            docker_image=args.docker_image,
            container_workdir=args.workdir,
        )
        print(encode(res.manifest.to_dict()))
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
