"""Run-directory process lock and crash-resilient multi-step chain state persistence.

Provides two cross-runner primitives shared symmetrically by N=1 (`single_agent.py`)
and N=3 (`orchestrator.py`):
1. `RunDirLock`: kernel-managed non-blocking `fcntl.flock` on `<run_dir>/.runner.lock`.
   - Rejects concurrent active duplicate launches with `DuplicateRunnerError` without
     mutating any run state, SQLite database, container, or mount.
   - Automatically recovers crashed stale locks (kernel releases `flock` on process death)
     while emitting a warn-only `IntegrityWarning(code="stale_runner_lock_recovered", ...)`
     in compliance with Operator Sovereignty.
   - Never unlinks `.runner.lock` (avoids inode races across concurrent launchers).
2. `ChainStateManager` + watermark/export helpers for `<run_dir>/steps/chain_state.json`
   (`pf.chain_state.v1`), enabling atomic multi-step crash recovery across all 7 crash
   windows and deterministic per-step accounting watermarks without polluting `pf_core/`.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import os
import shutil
import socket
import sqlite3
import threading
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pf_core.contracts import STORE_DB_FILENAME
from pf_runner.contracts import (
    CHAIN_STATE_FILENAME,
    CHAIN_STATE_SCHEMA_VERSION,
    PF_STATE_DIRNAME,
    RUNNER_LOCK_FILENAME,
    STEPS_DIRNAME,
    Arm,
    DuplicateRunnerError,
    IntegrityWarning,
    StepPhase,
    utc_now_iso,
)
from pf_runner.git_runtime import GIT_EVENTS_FILENAME, GIT_STATE_DIRNAME

logger = logging.getLogger(__name__)

EXPORT_STAGING_PREFIX = ".workspace.tmp."


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        tmp_path.write_text(serialized, encoding="utf-8")
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def _parse_json_dict(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _is_pid_alive(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def read_runner_lock_info(run_dir: Path | str) -> dict[str, Any]:
    """Read `<run_dir>/.runner.lock` strictly read-only without acquiring any lock."""
    lock_path = Path(run_dir) / RUNNER_LOCK_FILENAME
    if not lock_path.is_file():
        return {}
    try:
        return _parse_json_dict(lock_path.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return {}


class RunDirLock:
    """Exclusive kernel `flock` over `<run_dir>/.runner.lock` with stale-crash recovery."""

    def __init__(
        self,
        run_dir: Path | str,
        *,
        run_id: str,
        mode: str,
        arm: str,
    ) -> None:
        self.run_dir = Path(run_dir).expanduser().resolve()
        self.lock_path = self.run_dir / RUNNER_LOCK_FILENAME
        self.run_id = str(run_id)
        self.mode = str(mode)
        self.arm = str(arm)
        self._fd: int | None = None
        self.warnings: list[IntegrityWarning] = []
        self.recovered_stale_lock: bool = False
        self.previous_holder: dict[str, Any] = {}

    def _read_fd_text(self, fd: int) -> str:
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            chunks: list[bytes] = []
            while True:
                buf = os.read(fd, 8192)
                if not buf:
                    break
                chunks.append(buf)
            return b"".join(chunks).decode("utf-8", errors="replace")
        except OSError:
            return ""

    def _write_fd_json(self, fd: int, payload: Mapping[str, Any]) -> None:
        data = (json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        os.lseek(fd, 0, os.SEEK_SET)
        os.ftruncate(fd, 0)
        view = memoryview(data)
        written = 0
        while written < len(data):
            n = os.write(fd, view[written:])
            if n <= 0:
                break
            written += n
        with contextlib.suppress(OSError):
            os.fsync(fd)

    def acquire(self) -> list[IntegrityWarning]:
        """Acquire non-blocking exclusive lock; raise `DuplicateRunnerError` if held live."""
        if self._fd is not None:
            return list(self.warnings)

        self.run_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            holder = _parse_json_dict(self._read_fd_text(fd))
            os.close(fd)
            holder_pid = holder.get("pid")
            holder_run = holder.get("run_id") or self.run_id
            holder_started = holder.get("started_at") or "unknown"
            pid_alive = _is_pid_alive(holder_pid if isinstance(holder_pid, int) else None)
            msg = (
                f"Active runner process already owns {self.run_dir} "
                f"(lock={self.lock_path}, pid={holder_pid}, pid_alive={pid_alive}, "
                f"run_id={holder_run}, started_at={holder_started}). "
                "Refusing duplicate launch without modifying run state."
            )
            raise DuplicateRunnerError(
                msg,
                run_dir=self.run_dir,
                lock_path=self.lock_path,
                holder=holder,
            ) from None
        except BaseException:
            os.close(fd)
            raise

        self._fd = fd
        self.warnings = []
        self.recovered_stale_lock = False
        prev = _parse_json_dict(self._read_fd_text(fd))
        self.previous_holder = prev

        if prev.get("state") == "active":
            self.recovered_stale_lock = True
            prev_pid = prev.get("pid")
            prev_started = prev.get("started_at") or "unknown"
            warn = IntegrityWarning(
                code="stale_runner_lock_recovered",
                message=(
                    f"Recovered stale active runner lock at {self.lock_path} "
                    f"(previous pid={prev_pid}, started_at={prev_started}); "
                    "continuing safely under operator sovereignty."
                ),
                expected="released",
                actual=f"active:pid={prev_pid}",
            )
            self.warnings.append(warn)
            logger.warning("[%s] %s", warn.code, warn.message)

        active_payload = {
            "state": "active",
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "run_id": self.run_id,
            "mode": self.mode,
            "arm": self.arm,
            "started_at": utc_now_iso(),
        }
        self._write_fd_json(fd, active_payload)
        return list(self.warnings)

    def release(self) -> None:
        """Mark lock released in-place and unlock without unlinking the inode."""
        fd = self._fd
        if fd is None:
            return
        self._fd = None
        try:
            released_payload = {
                "state": "released",
                "pid": os.getpid(),
                "hostname": socket.gethostname(),
                "run_id": self.run_id,
                "mode": self.mode,
                "arm": self.arm,
                "released_at": utc_now_iso(),
            }
            with contextlib.suppress(OSError):
                self._write_fd_json(fd, released_payload)
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            with contextlib.suppress(OSError):
                os.close(fd)

    def __enter__(self) -> RunDirLock:
        self.acquire()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.release()


# ---------------------------------------------------------------------------
# Monotonic per-step watermarks (zero pf_core/ schema coupling)
# ---------------------------------------------------------------------------


# PF allocates d1, d2, ...; both ends of an accounting slice use the numeric suffix.
DEAD_END_SEQUENCE_SQL = "CAST(substr(dead_end_id, 2) AS INTEGER)"


def capture_step_watermarks(run_dir: Path | str, *, arm: Arm) -> dict[str, int]:
    """Capture monotonic storage watermarks for deterministic per-step accounting slices."""
    root = Path(run_dir).resolve()
    if arm == Arm.GIT:
        events_path = root / GIT_STATE_DIRNAME / GIT_EVENTS_FILENAME
        line_count = 0
        if events_path.is_file():
            with contextlib.suppress(OSError):
                raw_lines = events_path.read_text(encoding="utf-8", errors="replace").splitlines()
                line_count = sum(1 for ln in raw_lines if ln.strip())
        return {"git_events_count": line_count}

    store_path = root / PF_STATE_DIRNAME / STORE_DB_FILENAME
    marks: dict[str, int] = {
        "publications_max_id": 0,
        "pf_sync_events_max_id": 0,
        "pf_conflict_events_max_id": 0,
        "pf_dead_ends_max_id": 0,
        "pf_notice_deliveries_max_id": 0,
        "pf_stale_notice_events_max_id": 0,
    }
    if not store_path.is_file():
        return marks

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(f"file:{store_path.resolve()}?mode=ro", uri=True, timeout=5.0)
        tables = {
            str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        queries = (
            ("publications", "id", "publications_max_id"),
            ("pf_sync_events", "id", "pf_sync_events_max_id"),
            ("pf_conflict_events", "id", "pf_conflict_events_max_id"),
            ("pf_dead_ends", DEAD_END_SEQUENCE_SQL, "pf_dead_ends_max_id"),
            # Deliveries are append-only with a composite primary key and no id column.
            ("pf_notice_deliveries", "rowid", "pf_notice_deliveries_max_id"),
            ("pf_stale_notice_events", "id", "pf_stale_notice_events_max_id"),
        )
        for tbl, sequence_expr, key in queries:
            if tbl not in tables:
                continue
            with contextlib.suppress(sqlite3.Error):
                row = conn.execute(f"SELECT COALESCE(MAX({sequence_expr}), 0) FROM {tbl}").fetchone()
                if row is not None and row[0] is not None:
                    marks[key] = max(0, int(row[0]))
    except sqlite3.Error:
        pass
    finally:
        if conn is not None:
            with contextlib.suppress(sqlite3.Error):
                conn.close()
    return marks


# ---------------------------------------------------------------------------
# Atomic export directory staging & swap (Window 2 crash safety)
# ---------------------------------------------------------------------------


def cleanup_stale_export_staging(step_root: Path) -> None:
    """Remove leftover `.workspace.tmp.*` or `.workspace.old.*` staging directories."""
    if not step_root.is_dir():
        return
    for child in step_root.iterdir():
        if child.name.startswith((EXPORT_STAGING_PREFIX, ".workspace.old.")):
            with contextlib.suppress(OSError):
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)


def make_export_staging_dir(step_root: Path) -> Path:
    """Create a fresh staging directory alongside `steps/<step>/workspace`."""
    step_root.mkdir(parents=True, exist_ok=True)
    cleanup_stale_export_staging(step_root)
    staging = step_root / f"{EXPORT_STAGING_PREFIX}{os.getpid()}.{uuid.uuid4().hex[:8]}"
    staging.mkdir(parents=True, exist_ok=True)
    return staging


def atomic_swap_export_dir(staging_dir: Path, target_dir: Path) -> Path:
    """Atomically publish a completed staging export directory to `target_dir`."""
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    backup_dir: Path | None = None
    if target_dir.exists() or target_dir.is_symlink():
        backup_dir = target_dir.parent / f".workspace.old.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        os.replace(target_dir, backup_dir)
    try:
        os.replace(staging_dir, target_dir)
    except BaseException:
        if backup_dir is not None and backup_dir.exists() and not target_dir.exists():
            with contextlib.suppress(OSError):
                os.replace(backup_dir, target_dir)
        raise
    if backup_dir is not None:
        with contextlib.suppress(OSError):
            shutil.rmtree(backup_dir, ignore_errors=True)
    return target_dir


# ---------------------------------------------------------------------------
# Multi-step chain state persistence (`steps/chain_state.json`)
# ---------------------------------------------------------------------------


def upsert_step_result(
    step_results: list[dict[str, Any]],
    record: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Upsert a step record by `step_index`, keeping ascending step order with zero duplicates."""
    new_rec = dict(record)
    raw_idx = new_rec.get("step_index")
    if not isinstance(raw_idx, int) or isinstance(raw_idx, bool):
        step_results.append(new_rec)
        return step_results

    replaced = False
    for i, existing in enumerate(step_results):
        if existing.get("step_index") == raw_idx:
            step_results[i] = new_rec
            replaced = True
            break
    if not replaced:
        step_results.append(new_rec)
    step_results.sort(
        key=lambda r: int(r["step_index"])
        if isinstance(r.get("step_index"), int) and not isinstance(r.get("step_index"), bool)
        else 10**9
    )
    return step_results


def load_chain_state(run_dir: Path | str) -> dict[str, Any]:
    """Read `<run_dir>/steps/chain_state.json`, returning an empty dict if missing/corrupt."""
    path = Path(run_dir) / STEPS_DIRNAME / CHAIN_STATE_FILENAME
    if not path.is_file():
        return {}
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


class ChainStateStore:
    """Atomic manager for `<run_dir>/steps/chain_state.json` (`pf.chain_state.v1`)."""

    def __init__(
        self,
        run_dir: Path | str,
        *,
        total_steps: int,
        selected_steps: int,
        resume: bool = False,
    ) -> None:
        self.run_dir = Path(run_dir).resolve()
        self.path = self.run_dir / STEPS_DIRNAME / CHAIN_STATE_FILENAME
        self._lock = threading.RLock()
        existing = load_chain_state(self.run_dir) if resume else {}
        raw_steps = existing.get("steps") if isinstance(existing.get("steps"), dict) else {}
        steps_clean: dict[str, dict[str, Any]] = {}
        for k, v in raw_steps.items():
            if isinstance(v, dict):
                steps_clean[str(k)] = dict(v)

        self.data: dict[str, Any] = {
            "schema_version": CHAIN_STATE_SCHEMA_VERSION,
            "total_steps": int(total_steps),
            "selected_steps": int(selected_steps),
            "current_step_index": existing.get("current_step_index"),
            "current_step_name": existing.get("current_step_name"),
            "step_phase": existing.get("step_phase"),
            "step_phase_started_at": existing.get("step_phase_started_at"),
            "steps": steps_clean,
            "updated_at": str(existing.get("updated_at") or utc_now_iso()),
        }

    def save(self) -> Path:
        with self._lock:
            self.data["updated_at"] = utc_now_iso()
            return _atomic_write_json(self.path, self.data)

    def get_step(self, step_index: int) -> dict[str, Any]:
        with self._lock:
            key = str(int(step_index))
            steps = self.data.setdefault("steps", {})
            entry = steps.get(key)
            if not isinstance(entry, dict):
                entry = {"step_index": int(step_index)}
                steps[key] = entry
            return entry

    def set_phase(
        self,
        phase: StepPhase | str,
        *,
        step_index: int | None = None,
        step_name: str | None = None,
        reset_timestamp: bool = True,
    ) -> tuple[str, str]:
        with self._lock:
            phase_str = str(phase)
            prev_phase = self.data.get("step_phase")
            prev_ts = self.data.get("step_phase_started_at")
            if reset_timestamp or prev_phase != phase_str or not isinstance(prev_ts, str) or not prev_ts:
                phase_ts = utc_now_iso()
            else:
                phase_ts = prev_ts
            self.data["step_phase"] = phase_str
            self.data["step_phase_started_at"] = phase_ts
            if step_index is not None:
                self.data["current_step_index"] = int(step_index)
            if step_name is not None:
                self.data["current_step_name"] = str(step_name)
            self.save()
            return phase_str, phase_ts

    def update_step(self, step_index: int, *, step_name: str | None = None, **fields: Any) -> dict[str, Any]:
        with self._lock:
            entry = self.get_step(step_index)
            if step_name is not None:
                entry["step_name"] = str(step_name)
            for k, v in fields.items():
                entry[k] = v
            entry["updated_at"] = utc_now_iso()
            self.save()
            return entry

    def ensure_watermarks_start(self, step_index: int, *, step_name: str, arm: Arm) -> dict[str, int]:
        entry = self.get_step(step_index)
        existing = entry.get("watermarks_start")
        if isinstance(existing, dict) and existing:
            return {str(k): int(v) for k, v in existing.items() if isinstance(v, int)}
        marks = capture_step_watermarks(self.run_dir, arm=arm)
        self.update_step(step_index, step_name=step_name, watermarks_start=marks)
        return marks

    def record_watermarks_end(
        self,
        step_index: int,
        *,
        step_name: str,
        arm: Arm,
        overwrite: bool = False,
    ) -> dict[str, int]:
        entry = self.get_step(step_index)
        existing = entry.get("watermarks_end")
        if not overwrite and isinstance(existing, dict) and existing:
            return {str(k): int(v) for k, v in existing.items() if isinstance(v, int)}
        marks = capture_step_watermarks(self.run_dir, arm=arm)
        self.update_step(step_index, step_name=step_name, watermarks_end=marks)
        return marks

    def add_step_agent_wall_ms(self, step_index: int, delta_ms: int, *, step_name: str) -> int:
        entry = self.get_step(step_index)
        prev = entry.get("agent_wall_clock_ms")
        base = int(prev) if isinstance(prev, (int, float)) and not isinstance(prev, bool) else 0
        total = max(0, base + max(0, int(delta_ms)))
        self.update_step(step_index, step_name=step_name, agent_wall_clock_ms=total)
        return total

    def step_agent_wall_ms(self, step_index: int) -> int:
        entry = self.get_step(step_index)
        val = entry.get("agent_wall_clock_ms")
        return max(0, int(val)) if isinstance(val, (int, float)) and not isinstance(val, bool) else 0

    def record_step_cli_archive_integrity(
        self,
        step_index: int,
        integrity: Mapping[str, Any],
        *,
        step_name: str | None = None,
    ) -> dict[str, Any]:
        """Persist a compact per-step RPC archive integrity summary on `steps/chain_state.json`."""
        return self.update_step(
            step_index,
            step_name=step_name,
            cli_archive_integrity=dict(integrity),
        )


__all__ = [
    "ChainStateStore",
    "DEAD_END_SEQUENCE_SQL",
    "DuplicateRunnerError",
    "EXPORT_STAGING_PREFIX",
    "RunDirLock",
    "atomic_swap_export_dir",
    "capture_step_watermarks",
    "cleanup_stale_export_staging",
    "load_chain_state",
    "make_export_staging_dir",
    "read_runner_lock_info",
    "upsert_step_result",
]
