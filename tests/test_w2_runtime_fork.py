"""Wave 2 Stage C (W2-5 & W2-7) unit, fork checkpoint, and real Docker dual-mode E2E tests.

Covers:
1. `materialize_pf_trunk(publication=None)` overlaying `store.shared_dir` (including SQLite
   `.db` + `-wal` + `-shm` + shared logs, preserving modes, skipping `.pf-shared-tmp.*`),
   and `materialize_pf_trunk(publication=1)` strictly excluding live `shared/`.
2. `PFRuntime` `on_policy_published` UDS reload broadcast and shutdown permission cleanup
   (never touching `PF_SHARED_DIR` while peer workers remain active; cleaning `PF_SHARED_DIR`
   on last worker exit, `stop_worker_containers()`, and `close()`, including `chmod -R a+rwX`
   for non-root `allow_other=True` containers).
3. `fork_protocol` checkpoint capture & restore isolating `pf-state/shared/` independently
   across branches without cross-contaminating the source checkpoint.
4. Real Docker + real `libfuse3` dual-mode end-to-end tests:
   - Mode 1 (`allow_other=True` with BOTH root image AND non-root image): two containers on
     `PFRuntime` promote `pf.toml` with `[shared]`, run cross-container SQLite WAL reads/writes
     + `audit.log` writes through `/e2e_workspace/pf-shared`, export via `materialize_pf_trunk()`,
     stop cleanly, and confirm host `shutil.rmtree(pf_state_dir)` succeeds with zero `EACCES`.
   - Mode 2 (`host_user_fallback=True` / `rslave`): real container on `PFRuntime` mounts
     `PF_SHARED_DIR`, reads/writes promoted `[shared]` files, exports via `materialize_pf_trunk()`,
     and shuts down cleanly.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import stat
import subprocess
import tempfile
import threading
import uuid
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from pf_core.contracts import (
    PF_SHARED_DIR,
    PF_SHARED_DIR_ENV,
    PF_TRACE_DIR,
    SHARED_DIRNAME,
)
from pf_core.mount import is_user_allow_other_enabled
from pf_core.store import Store
from pf_plugins.harbor.adapter import HarborAdapter
from pf_plugins.harbor.spec import HarborTaskSpec
from pf_runner.board import BoardService
from pf_runner.contracts import (
    BOARD_DB_FILENAME,
    DOCKER_LABEL_RUN_ID,
    Arm,
)
from pf_runner.fork_protocol import (
    _restore_pf_state_from_checkpoint,
    resume_fork,
    run_silent_prefix,
)
from pf_runner.host_provider import Provider
from pf_runner.pf_runtime import (
    PFRuntime,
    PFWorkerHandle,
    _chmod_shared_dir_best_effort,
    materialize_pf_trunk,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "native"
BUILD_DIR = NATIVE_DIR / "build"

BASE_LOCAL_PYTHON_IMAGES: tuple[str, ...] = (
    "pf-harbor-agent/production-planning:9140c362f8ee",
    "pf-harbor-agent/production-planning:dffb2489920b",
    "pf-harbor-agent/batched-eval-parity:8290c2fe2608",
    "pf-harbor-agent/biped-contact-dynamics:37f553f3ce7d",
)


def _find_local_python_sqlite_image() -> str:
    for img in BASE_LOCAL_PYTHON_IMAGES:
        proc = subprocess.run(
            ["docker", "image", "inspect", img],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        if proc.returncode == 0:
            return img
    # Fallback: scan any locally cached image with python3 + sqlite3.
    ls_proc = subprocess.run(
        ["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"],
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )
    for line in ls_proc.stdout.splitlines():
        cand = line.strip()
        if not cand or cand.endswith(":<none>"):
            continue
        probe = subprocess.run(
            ["docker", "run", "--rm", cand, "python3", "-c", "import sqlite3"],
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
        if probe.returncode == 0:
            return cand
    raise RuntimeError("No local Docker image with python3+sqlite3 found")


def _containers_for_run(run_id: str) -> list[str]:
    proc = subprocess.run(
        [
            "docker",
            "ps",
            "-a",
            "--filter",
            f"label={DOCKER_LABEL_RUN_ID}={run_id}",
            "--format",
            "{{.Names}}",
        ],
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def _active_mounts_under(root: Path) -> list[str]:
    prefix = str(root.resolve())
    found: list[str] = []
    with Path("/proc/self/mountinfo").open(encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 5 and parts[4].startswith(prefix):
                found.append(parts[4])
    return found


def _make_minimal_harbor_spec(tmp_path: Path, slug: str = "w2-shared-e2e") -> HarborTaskSpec:
    task_dir = tmp_path / f"task-{slug}"
    env_dir = task_dir / "environment"
    env_dir.mkdir(parents=True, exist_ok=True)
    dockerfile = env_dir / "Dockerfile"
    dockerfile.write_text("FROM scratch\nWORKDIR /app\n", encoding="utf-8")
    instruction = task_dir / "instruction.md"
    instruction.write_text("Test shared SQLite and logs across containers.\n", encoding="utf-8")
    task_toml = task_dir / "task.toml"
    task_toml.write_text('version = "1.0"\nartifacts = []\n', encoding="utf-8")
    return HarborAdapter().load_task(task_dir)


@pytest.fixture(scope="module", autouse=True)
def built_native_binaries() -> None:
    if not all((BUILD_DIR / name).is_file() for name in ("pf", "board", "pf-fsop", "pf-trace")):
        subprocess.run(["make", "-C", str(NATIVE_DIR), "all"], check=True)


@pytest.fixture(scope="module")
def local_root_image() -> str:
    return _find_local_python_sqlite_image()


@pytest.fixture(scope="module")
def local_non_root_image(local_root_image: str) -> Iterator[str]:
    """Build a tiny ephemeral non-root image derived from the local base image (zero network)."""
    non_root_uid = 12345 if os.getuid() != 12345 else 12346
    tag = f"pf-w2-test-nonroot:{uuid.uuid4().hex[:10]}"
    build_ctx = Path(tempfile.mkdtemp(prefix="pf-w2-nonroot-ctx-"))
    try:
        (build_ctx / "Dockerfile").write_text(
            f"FROM {local_root_image}\n"
            f"RUN groupadd -g {non_root_uid} pfnonroot "
            f"&& useradd -m -u {non_root_uid} -g {non_root_uid} -s /bin/sh pfnonroot "
            f"&& mkdir -p /app && chown {non_root_uid}:{non_root_uid} /app\n"
            "WORKDIR /app\n"
            f"USER {non_root_uid}:{non_root_uid}\n",
            encoding="utf-8",
        )
        subprocess.run(
            ["docker", "build", "-q", "-t", tag, str(build_ctx)],
            check=True,
            capture_output=True,
            text=True,
            timeout=120.0,
        )
        yield tag
    finally:
        subprocess.run(["docker", "rmi", "-f", tag], capture_output=True, check=False, timeout=30.0)
        shutil.rmtree(build_ctx, ignore_errors=True)


# ---------------------------------------------------------------------------
# 1. `materialize_pf_trunk()` overlay & historical snapshot isolation
# ---------------------------------------------------------------------------


def test_materialize_pf_trunk_overlays_shared_and_skips_tmp_and_isolates_historical_pub(
    tmp_path: Path,
) -> None:
    seed_dir = tmp_path / "seed"
    seed_dir.mkdir()
    (seed_dir / "README.md").write_text("seed readme\n", encoding="utf-8")
    app_py = seed_dir / "app.py"
    app_py.write_text("#!/usr/bin/env python3\nprint('ok')\n", encoding="utf-8")
    os.chmod(app_py, 0o755)

    pf_state = tmp_path / "pf-state"
    pf_state.mkdir(mode=0o700)
    db_path = pf_state / "store.sqlite3"
    store = Store.initialize(db_path, seed_dir, origin="test:w2-materialize")
    store.close()

    shared_root = pf_state / SHARED_DIRNAME
    (shared_root / "data").mkdir(parents=True)
    (shared_root / "logs").mkdir(parents=True)
    (shared_root / "scripts").mkdir(parents=True)

    # Create a real SQLite WAL database and keep an uncheckpointed WAL transaction open while exporting.
    shared_db = shared_root / "data" / "state.db"
    conn = sqlite3.connect(str(shared_db))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA wal_autocheckpoint=0")
    conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, val TEXT)")
    conn.execute("INSERT INTO items(val) VALUES ('wal-row-1'), ('wal-row-2')")
    conn.commit()
    # Confirm -wal and -shm companions exist on disk before export.
    wal_file = shared_root / "data" / "state.db-wal"
    shm_file = shared_root / "data" / "state.db-shm"
    assert wal_file.is_file() and wal_file.stat().st_size > 0
    assert shm_file.is_file()

    audit_log = shared_root / "logs" / "audit.log"
    audit_log.write_text("event-1\nevent-2\n", encoding="utf-8")
    os.chmod(audit_log, 0o640)

    helper_sh = shared_root / "scripts" / "run.sh"
    helper_sh.write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
    os.chmod(helper_sh, 0o755)

    # Create temporary `.pf-shared-tmp.*` files and directories that MUST be skipped.
    (shared_root / ".pf-shared-tmp.root123").write_text("temp-root", encoding="utf-8")
    (shared_root / "data" / ".pf-shared-tmp.sub456").write_text("temp-sub", encoding="utf-8")
    tmp_sub = shared_root / ".pf-shared-tmp.dir789"
    tmp_sub.mkdir()
    (tmp_sub / "ignored.txt").write_text("temp-dir-child", encoding="utf-8")

    try:
        # Final authoritative trunk export (publication=None) MUST overlay all non-temp shared files.
        export_latest = tmp_path / "export-latest"
        materialize_pf_trunk(db_path, export_latest)

        assert (export_latest / "README.md").read_text(encoding="utf-8") == "seed readme\n"
        assert (export_latest / "data" / "state.db").is_file()
        assert (export_latest / "data" / "state.db-wal").is_file()
        assert (export_latest / "data" / "state.db-shm").is_file()
        with sqlite3.connect(str(export_latest / "data" / "state.db")) as exp_conn:
            rows = exp_conn.execute("SELECT val FROM items ORDER BY id").fetchall()
        assert [r[0] for r in rows] == ["wal-row-1", "wal-row-2"]

        assert (export_latest / "logs" / "audit.log").read_text(encoding="utf-8") == "event-1\nevent-2\n"
        assert stat.S_IMODE(os.lstat(export_latest / "logs" / "audit.log").st_mode) == 0o640
        assert stat.S_IMODE(os.lstat(export_latest / "scripts" / "run.sh").st_mode) == 0o755

        assert not (export_latest / ".pf-shared-tmp.root123").exists()
        assert not (export_latest / "data" / ".pf-shared-tmp.sub456").exists()
        assert not (export_latest / ".pf-shared-tmp.dir789").exists()

        # Historical snapshot export (publication=1) MUST NEVER overlay live shared_dir.
        export_pub1 = tmp_path / "export-pub1"
        materialize_pf_trunk(db_path, export_pub1, publication=1)
        assert (export_pub1 / "README.md").read_text(encoding="utf-8") == "seed readme\n"
        assert not (export_pub1 / "data").exists()
        assert not (export_pub1 / "logs").exists()
        assert not (export_pub1 / "scripts").exists()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 2. `PFRuntime` reload broadcast & shutdown permission cleanup
# ---------------------------------------------------------------------------


def test_pf_runtime_broadcast_reload_policy_reaches_all_workers_and_ignores_oserror(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[Path, dict[str, Any], float]] = []

    def _fake_send(sock: str | Path, payload: dict[str, Any], *, timeout: float = 120.0) -> dict[str, Any]:
        p = Path(sock)
        calls.append((p, dict(payload), float(timeout)))
        if "w1" in str(p):
            raise OSError("connection refused")
        return {"ok": True}

    monkeypatch.setattr("pf_runner.pf_runtime.send_control_request", _fake_send)

    rt = object.__new__(PFRuntime)
    rt._lock = threading.RLock()
    w1_sock = tmp_path / "w1.sock"
    w2_sock = tmp_path / "w2.sock"
    rt._workers = {}
    for wid, sock in (("w1", w1_sock), ("w2", w2_sock)):
        mounted = MagicMock()
        mounted.control_sock = sock
        rt._workers[wid] = PFWorkerHandle(
            worker_id=wid,
            session_id=wid,
            mountpoint=tmp_path / f"mp-{wid}",
            mounted=mounted,
            container=MagicMock(),
            container_name=f"ctr-{wid}",
            workspace=MagicMock(),
            compaction_snapshot=lambda: "",
            tool_store=MagicMock(),
            rpc_store=MagicMock(),
            rpc_runner=MagicMock(),
        )

    rt._broadcast_reload_policy()

    assert calls == [
        (w1_sock, {"op": "reload_policy"}, 2.0),
        (w2_sock, {"op": "reload_policy"}, 2.0),
    ]


def test_pf_runtime_shutdown_cleanup_guards_shared_dir_until_last_worker_or_final_teardown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chown_calls: list[tuple[str, tuple[str, ...], float]] = []

    def _fake_chown(
        ctr: Any,
        paths: Sequence[str],
        *,
        runs_as_root: bool,
        timeout_sec: float = 5.0,
        **_kwargs: Any,
    ) -> bool:
        if runs_as_root:
            chown_calls.append((ctr.name, tuple(paths), timeout_sec))
        return True

    monkeypatch.setattr("pf_runner.pf_runtime._chown_container_paths_best_effort", _fake_chown)

    def _make_handle(
        wid: str,
        *,
        runs_as_root: bool,
        allow_other: bool,
        fuse_uid: int,
    ) -> tuple[PFWorkerHandle, MagicMock]:
        ctr = MagicMock()
        ctr.name = f"ctr-{wid}"
        ctr.exec.return_value = MagicMock(exit_code=0, timed_out=False)
        h = PFWorkerHandle(
            worker_id=wid,
            session_id=wid,
            mountpoint=tmp_path / f"mp-{wid}",
            mounted=MagicMock(),
            container=ctr,
            container_name=f"ctr-{wid}",
            workspace=MagicMock(),
            compaction_snapshot=lambda: "",
            tool_store=MagicMock(),
            rpc_store=MagicMock(),
            rpc_runner=MagicMock(),
            runs_as_root=runs_as_root,
            allow_other=allow_other,
            fuse_uid=fuse_uid,
        )
        h.is_container_alive = lambda: True  # type: ignore[method-assign]
        return h, ctr

    # Case A: Root containers with 2 workers -> stop_worker(w1) MUST NOT chown PF_SHARED_DIR;
    # stopping last worker (w2) MUST chown (PF_TRACE_DIR, PF_SHARED_DIR).
    rt_root = object.__new__(PFRuntime)
    rt_root._lock = threading.RLock()
    rt_root._rpc_server = MagicMock()
    h1, _ = _make_handle("w1", runs_as_root=True, allow_other=True, fuse_uid=0)
    h2, _ = _make_handle("w2", runs_as_root=True, allow_other=True, fuse_uid=0)
    rt_root._workers = {"w1": h1, "w2": h2}

    rt_root.stop_worker("w1")
    assert chown_calls == [("ctr-w1", (PF_TRACE_DIR,), 3.0)]

    rt_root.stop_worker("w2")
    assert chown_calls[-1] == ("ctr-w2", (PF_TRACE_DIR, PF_SHARED_DIR), 3.0)

    # Case B: Non-root allow_other containers (fuse_uid != 0 and != host_uid) ->
    # stop_worker(w1) MUST NOT run chmod on PF_SHARED_DIR; stop_worker(w2) (last) MUST run chmod -R a+rwX.
    non_root_uid = os.getuid() + 500
    rt_nonroot = object.__new__(PFRuntime)
    rt_nonroot._lock = threading.RLock()
    rt_nonroot._rpc_server = MagicMock()
    nh1, nctr1 = _make_handle("w1", runs_as_root=False, allow_other=True, fuse_uid=non_root_uid)
    nh2, nctr2 = _make_handle("w2", runs_as_root=False, allow_other=True, fuse_uid=non_root_uid)
    rt_nonroot._workers = {"w1": nh1, "w2": nh2}

    rt_nonroot.stop_worker("w1")
    nctr1.exec.assert_not_called()

    rt_nonroot.stop_worker("w2")
    nctr2.exec.assert_called_once_with(["chmod", "-R", "a+rwX", PF_SHARED_DIR], timeout_sec=3.0)

    # Case C: stop_worker_containers() and close() clean PF_SHARED_DIR for both root and non-root allow_other.
    chown_calls.clear()
    rt_sc = object.__new__(PFRuntime)
    rt_sc._lock = threading.RLock()
    sh_root, _ = _make_handle("w1", runs_as_root=True, allow_other=True, fuse_uid=0)
    sh_nr, sh_nr_ctr = _make_handle("w2", runs_as_root=False, allow_other=True, fuse_uid=non_root_uid)
    rt_sc._workers = {"w1": sh_root, "w2": sh_nr}

    rt_sc.stop_worker_containers(["w1", "w2"])
    assert chown_calls == [("ctr-w1", (PF_TRACE_DIR, PF_SHARED_DIR), 3.0)]
    sh_nr_ctr.exec.assert_called_once_with(["chmod", "-R", "a+rwX", PF_SHARED_DIR], timeout_sec=3.0)

    chown_calls.clear()
    rt_close = object.__new__(PFRuntime)
    rt_close._lock = threading.RLock()
    rt_close._freeze_lock = threading.Lock()
    rt_close._trunk_frozen = threading.Event()
    rt_close._freeze_reason = ""
    rt_close._closed = False
    rt_close._rpc_server = MagicMock()
    rt_close._at_base_containers = set()
    rt_close._at_base_container_chown = {}
    rt_close.store_db_path = tmp_path / "missing.sqlite3"
    ch_root, _ = _make_handle("w1", runs_as_root=True, allow_other=True, fuse_uid=0)
    ch_nr, ch_nr_ctr = _make_handle("w2", runs_as_root=False, allow_other=True, fuse_uid=non_root_uid)
    rt_close._workers = {"w1": ch_root, "w2": ch_nr}

    rt_close.close()
    assert chown_calls == [("ctr-w1", (PF_TRACE_DIR, PF_SHARED_DIR), 3.0)]
    ch_nr_ctr.exec.assert_called_once_with(["chmod", "-R", "a+rwX", PF_SHARED_DIR], timeout_sec=3.0)

    # Sanity check: _chmod_shared_dir_best_effort is a no-op when fuse_uid == host_uid or allow_other=False.
    noop_ctr = MagicMock()
    assert _chmod_shared_dir_best_effort(noop_ctr, allow_other=False, fuse_uid=non_root_uid) is False
    assert _chmod_shared_dir_best_effort(noop_ctr, allow_other=True, fuse_uid=os.getuid()) is False
    assert _chmod_shared_dir_best_effort(noop_ctr, allow_other=True, fuse_uid=0) is False
    noop_ctr.exec.assert_not_called()


# ---------------------------------------------------------------------------
# 3. `fork_protocol` checkpoint capture & restore of `pf-state/shared/`
# ---------------------------------------------------------------------------


def test_fork_protocol_checkpoint_capture_and_restore_isolates_shared_dir(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "pf.toml").write_text(
        '[shared]\npaths = ["shared/state.log", "shared/sub/"]\n',
        encoding="utf-8",
    )
    (src_dir / "app.py").write_text("x = 1\n", encoding="utf-8")

    # Deterministic stub transport: turn 1 writes shared files via bash; compaction returns summary.
    turn_idx = {"n": 0}

    def _stub_transport(
        _provider: Provider,
        _sid: str,
        body: str,
        observed: dict[str, Any],
    ) -> dict[str, Any]:
        parsed = json.loads(body)
        observed["http_status"] = 200
        observed["done"] = True
        # Compaction call has no tools (or system asks for the 5-section summary).
        if not parsed.get("tools"):
            observed["finish"] = "stop"
            observed["usage"] = {"prompt_tokens": 50, "completion_tokens": 30, "total_tokens": 80}
            return {
                "role": "assistant",
                "content": (
                    "## 1. 当前目标与子单\nTest shared checkpoint\n"
                    "## 2. 已完成进展\nWrote shared files\n"
                    "## 3. 关键文件与发现\nshared/state.log\n"
                    "## 4. 失败尝试与踩坑\nNone\n"
                    "## 5. 下一步计划\nResume fork\n"
                ),
            }
        turn_idx["n"] += 1
        if turn_idx["n"] == 1:
            observed["finish"] = "tool_calls"
            observed["usage"] = {"prompt_tokens": 60, "completion_tokens": 25, "total_tokens": 85}
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc_1",
                        "type": "function",
                        "function": {
                            "name": "bash",
                            "arguments": json.dumps(
                                {
                                    "command": (
                                        "mkdir -p shared/sub && "
                                        "printf 'prefix-line\\n' > shared/state.log && "
                                        "printf 'sub-data\\n' > shared/sub/note.txt"
                                    )
                                }
                            ),
                        },
                    }
                ],
            }
        observed["finish"] = "stop"
        observed["usage"] = {"prompt_tokens": 40, "completion_tokens": 10, "total_tokens": 50}
        return {"role": "assistant", "content": "prefix done"}

    provider = Provider(
        provider="stub",
        endpoint="https://stub.local",
        model="stub-model",
        api_key_env="STUB_API_KEY",
    )
    ckpt_dir = tmp_path / "checkpoint"
    res = run_silent_prefix(
        source_dir=src_dir,
        checkpoint_dir=ckpt_dir,
        provider=provider,
        task="Write shared state during silent prefix.",
        fork_at_turns=2,
        transport=_stub_transport,
        wait=lambda _s: None,
        native_bin_dir=BUILD_DIR,
    )

    # Checkpoint captured `shared/` contents (workspace relpath `shared/state.log` -> `ckpt/shared/shared/state.log`)!
    ckpt_shared = ckpt_dir / SHARED_DIRNAME
    assert ckpt_shared.is_dir()
    assert (ckpt_shared / "shared" / "state.log").read_text(encoding="utf-8") == "prefix-line\n"
    assert (ckpt_shared / "shared" / "sub" / "note.txt").read_text(encoding="utf-8") == "sub-data\n"

    # Restore into two independent branches with different allow_other settings.
    branch_a_state = tmp_path / "branch-a" / "pf-state"
    branch_b_state = tmp_path / "branch-b" / "pf-state"
    _restore_pf_state_from_checkpoint(ckpt_dir, res.manifest, branch_a_state, allow_other=False)
    _restore_pf_state_from_checkpoint(ckpt_dir, res.manifest, branch_b_state, allow_other=True)

    assert stat.S_IMODE(os.lstat(branch_a_state).st_mode) == 0o700
    assert stat.S_IMODE(os.lstat(branch_a_state / SHARED_DIRNAME).st_mode) == 0o755
    assert stat.S_IMODE(os.lstat(branch_b_state).st_mode) == 0o700
    assert stat.S_IMODE(os.lstat(branch_b_state / SHARED_DIRNAME).st_mode) == 0o777

    # Mutating branch A MUST NOT contaminate checkpoint or branch B!
    (branch_a_state / SHARED_DIRNAME / "shared" / "state.log").write_text("branch-a-mutated\n", encoding="utf-8")
    (branch_a_state / SHARED_DIRNAME / "shared" / "only_a.txt").write_text("isolated\n", encoding="utf-8")

    assert (ckpt_shared / "shared" / "state.log").read_text(encoding="utf-8") == "prefix-line\n"
    assert not (ckpt_shared / "shared" / "only_a.txt").exists()
    assert (branch_b_state / SHARED_DIRNAME / "shared" / "state.log").read_text(encoding="utf-8") == "prefix-line\n"
    assert not (branch_b_state / SHARED_DIRNAME / "shared" / "only_a.txt").exists()

    # Also verify `resume_fork(..., arm=Arm.PF, mount_fuse=True)` exposes restored shared files cleanly.
    with resume_fork(ckpt_dir, arm=Arm.PF, output_dir=tmp_path / "resume-pf", mount_fuse=True) as ctx:
        assert (ctx.workspace_dir / "shared" / "state.log").read_text(encoding="utf-8") == "prefix-line\n"
        (ctx.workspace_dir / "shared" / "state.log").write_text("resumed-edit\n", encoding="utf-8")
        assert (ckpt_shared / "shared" / "state.log").read_text(encoding="utf-8") == "prefix-line\n"


# ---------------------------------------------------------------------------
# 4. REAL Docker + REAL libfuse3 dual-mode E2E tests (0 skipped!)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("image_kind", ["root", "non_root"])
def test_real_docker_pf_runtime_allow_other_dual_container_shared_sqlite_wal_and_clean_rmtree(
    tmp_path: Path,
    image_kind: str,
    local_root_image: str,
    local_non_root_image: str,
) -> None:
    """Mode 1 (`allow_other=True`, BOTH root and non-root container images):
    - Two real Docker containers on `PFRuntime` promote `pf.toml` with `[shared]`.
    - Live UDS `on_policy_published` broadcasts `reload_policy` to both workers.
    - Cross-container SQLite WAL reads/writes + `audit.log` writes + `0o755` subdir creation
      all flow cleanly through `/e2e_workspace/pf-shared`.
    - `MountedSnapshot` (`pf run --at-base`) does NOT mount live `PF_SHARED_DIR`.
    - `materialize_pf_trunk()` exports the live SQLite WAL state + shared logs;
      historical `publication=1` export does NOT.
    - Stopping `w1` while `w2` is still running leaves `w2` able to continue writing SQLite WAL.
    - Final shutdown + host `shutil.rmtree(pf_state_dir)` succeeds with ZERO `EACCES`!
    """
    assert is_user_allow_other_enabled(), "Host /etc/fuse.conf must enable user_allow_other"

    image = local_root_image if image_kind == "root" else local_non_root_image
    run_id = f"w2-ao-{image_kind.replace('_', '-')}-{uuid.uuid4().hex[:6]}"
    run_dir = tmp_path / f"run-{image_kind}"
    run_dir.mkdir(parents=True)
    spec = _make_minimal_harbor_spec(tmp_path, slug=f"shared-{image_kind}")
    board = BoardService(run_dir / BOARD_DB_FILENAME)
    board_rpc_dir = run_dir / "board-rpc"
    board_rpc_dir.mkdir(parents=True)
    adapter = HarborAdapter()

    rt = PFRuntime(
        run_dir=run_dir,
        run_id=run_id,
        spec=spec,
        adapter=adapter,
        board=board,
        board_rpc_dir=board_rpc_dir,
        host_user_fallback=False,
        native_bin_dir=BUILD_DIR,
        agent_image=image,
    )
    # Pre-seed minimal workspace so Store.initialize runs fast while adapter still inspects the real image USER.
    rt.seed_dir.mkdir(parents=True, exist_ok=True)
    (rt.seed_dir / "README.md").write_text("seed\n", encoding="utf-8")
    (rt.seed_dir / "app.py").write_text("print('hello')\n", encoding="utf-8")

    try:
        rt.prepare(["w1", "w2"])
        assert rt.effective_allow_other is True
        assert stat.S_IMODE(os.lstat(rt.pf_state_dir).st_mode) == 0o700
        assert stat.S_IMODE(os.lstat(rt.shared_dir).st_mode) == 0o777

        h1 = rt.start_worker("w1")
        h2 = rt.start_worker("w2")
        if image_kind == "root":
            assert h1.runs_as_root is True
            assert h1.fuse_uid == 0
        else:
            assert h1.runs_as_root is False
            assert h1.fuse_uid is not None and h1.fuse_uid != 0 and h1.fuse_uid != os.getuid()

        # Verify PF_SHARED_DIR env var and writable bind mount inside both containers.
        for h in (h1, h2):
            env_res = h.workspace.call("bash", {"command": f'test "${PF_SHARED_DIR_ENV}" = "{PF_SHARED_DIR}" && test -d "{PF_SHARED_DIR}"'})
            assert env_res["exit_code"] == 0, env_res

        # w1 writes pf.toml declaring [shared] paths and publishes -> broadcasts reload_policy to w1 & w2!
        w_res = h1.workspace.call(
            "write_file",
            {
                "path": "pf.toml",
                "content": '[shared]\npaths = ["state.db", "audit.log", "shared_dir/"]\n',
            },
        )
        assert "error" not in w_res and w_res.get("bytes_written", 0) > 0, w_res

        pub_res = h1.workspace.call("bash", {"command": 'pf publish pf.toml -m "promote shared paths"'})
        assert pub_res["exit_code"] == 0, pub_res

        # w1 creates SQLite WAL DB, writes audit.log, and creates a 0o755 nested subdir inside PF_SHARED_DIR.
        w1_script = (
            "python3 -c \""
            "import os, sqlite3, pathlib; "
            "c = sqlite3.connect('state.db'); "
            "c.execute('PRAGMA journal_mode=WAL'); "
            "c.execute('CREATE TABLE events (id INTEGER PRIMARY KEY, worker TEXT, msg TEXT)'); "
            "c.execute(\\\"INSERT INTO events(worker, msg) VALUES ('w1', 'from-w1')\\\"); "
            "c.commit(); c.close(); "
            "pathlib.Path('audit.log').write_text('w1:init\\n'); "
            "os.makedirs('shared_dir/sub_from_w1', exist_ok=True); "
            "os.chmod('shared_dir/sub_from_w1', 0o755); "
            "pathlib.Path('shared_dir/sub_from_w1/marker.txt').write_text('nested-ok\\n')"
            "\""
        )
        r1 = h1.workspace.call("bash", {"command": w1_script})
        assert r1["exit_code"] == 0, r1

        # Verify pf-fsop read_file works on the whitelisted PF_SHARED_DIR virtual symlink!
        fsop_read = h1.workspace.call("read_file", {"path": "audit.log"})
        assert "error" not in fsop_read, fsop_read
        assert "w1:init" in fsop_read.get("output", "")

        # w2 immediately reads w1's SQLite WAL row & appends its own row + audit.log entry across containers
        # (WITHOUT even calling `pf sync`, proving live `on_policy_published` UDS reload broadcast!).
        w2_script = (
            "python3 -c \""
            "import os, sqlite3, pathlib; "
            "link = os.readlink('state.db'); "
            f"assert link == '{PF_SHARED_DIR}/state.db', link; "
            "c = sqlite3.connect('state.db'); "
            "c.execute('PRAGMA journal_mode=WAL'); "
            "rows = c.execute('SELECT worker, msg FROM events ORDER BY id').fetchall(); "
            "assert rows == [('w1', 'from-w1')], rows; "
            "c.execute(\\\"INSERT INTO events(worker, msg) VALUES ('w2', 'from-w2')\\\"); "
            "c.commit(); c.close(); "
            "p = pathlib.Path('audit.log'); "
            "p.write_text(p.read_text() + 'w2:joined\\n'); "
            "assert pathlib.Path('shared_dir/sub_from_w1/marker.txt').read_text() == 'nested-ok\\n'"
            "\""
        )
        r2 = h2.workspace.call("bash", {"command": w2_script})
        assert r2["exit_code"] == 0, r2

        # w1 sees w2's cross-container SQLite WAL write and audit.log line!
        verify_w1 = h1.workspace.call(
            "bash",
            {
                "command": (
                    "python3 -c \""
                    "import sqlite3, pathlib; "
                    "c = sqlite3.connect('state.db'); "
                    "rows = c.execute('SELECT worker, msg FROM events ORDER BY id').fetchall(); "
                    "assert rows == [('w1', 'from-w1'), ('w2', 'from-w2')], rows; "
                    "c.close(); "
                    "txt = pathlib.Path('audit.log').read_text(); "
                    "assert 'w1:init' in txt and 'w2:joined' in txt, txt"
                    "\""
                )
            },
        )
        assert verify_w1["exit_code"] == 0, verify_w1

        # MountedSnapshot (`pf run --at-base`) MUST NOT mount live PF_SHARED_DIR!
        at_base_res = h1.workspace.call(
            "bash",
            {"command": f"pf run --at-base -- /bin/sh -c 'test ! -e {PF_SHARED_DIR} && echo NO_SHARED'"},
        )
        assert at_base_res["exit_code"] == 0, at_base_res
        assert "NO_SHARED" in at_base_res.get("output", "")

        # Stop w1 while w2 is still running -> MUST NOT break w2's SQLite WAL writes!
        rt.stop_worker("w1")
        r2_after = h2.workspace.call(
            "bash",
            {
                "command": (
                    "python3 -c \""
                    "import sqlite3; "
                    "c = sqlite3.connect('state.db'); "
                    "c.execute(\\\"INSERT INTO events(worker, msg) VALUES ('w2', 'after-w1-exit')\\\"); "
                    "c.commit(); c.close()"
                    "\""
                )
            },
        )
        assert r2_after["exit_code"] == 0, r2_after

        # Final trunk export MUST overlay live SQLite DB + audit.log + nested dir.
        export_latest = tmp_path / f"export-latest-{image_kind}"
        materialize_pf_trunk(rt.store_db_path, export_latest)
        with sqlite3.connect(str(export_latest / "state.db")) as exp_conn:
            exp_rows = exp_conn.execute("SELECT worker, msg FROM events ORDER BY id").fetchall()
        assert exp_rows == [
            ("w1", "from-w1"),
            ("w2", "from-w2"),
            ("w2", "after-w1-exit"),
        ]
        assert (export_latest / "audit.log").read_text(encoding="utf-8") == "w1:init\nw2:joined\n"
        assert (export_latest / "shared_dir" / "sub_from_w1" / "marker.txt").read_text(
            encoding="utf-8"
        ) == "nested-ok\n"

        # Historical publication #1 export MUST NOT include live shared files.
        export_pub1 = tmp_path / f"export-pub1-{image_kind}"
        materialize_pf_trunk(rt.store_db_path, export_pub1, publication=1)
        assert not (export_pub1 / "state.db").exists()
        assert not (export_pub1 / "audit.log").exists()
        assert not (export_pub1 / "shared_dir").exists()
    finally:
        rt.close()
        board.close()

    assert _containers_for_run(run_id) == []
    assert _active_mounts_under(run_dir) == []

    # CRITICAL: host `shutil.rmtree(pf_state_dir)` MUST succeed with ZERO EACCES
    # (for BOTH root images and non-root allow_other images with 0o755 subdirs!).
    shutil.rmtree(rt.pf_state_dir)
    assert not rt.pf_state_dir.exists()


def test_real_docker_pf_runtime_host_user_fallback_rslave_shared_mounts_and_export(
    tmp_path: Path,
    local_root_image: str,
) -> None:
    """Mode 2 (`host_user_fallback=True` / `rslave`):
    - Real Docker container on `PFRuntime` mounts `PF_SHARED_DIR` (`0o755`) and injects `PF_SHARED_DIR` env.
    - Promotes `pf.toml` with `[shared]`, reads/writes shared SQLite DB + log cleanly via FUSE + `pf-fsop`.
    - Exports via `materialize_pf_trunk()` and shuts down cleanly with zero leaks.
    """
    run_id = f"w2-rslave-{uuid.uuid4().hex[:6]}"
    run_dir = tmp_path / "run-rslave"
    run_dir.mkdir(parents=True)
    spec = _make_minimal_harbor_spec(tmp_path, slug="shared-rslave")
    board = BoardService(run_dir / BOARD_DB_FILENAME)
    board_rpc_dir = run_dir / "board-rpc"
    board_rpc_dir.mkdir(parents=True)
    adapter = HarborAdapter()

    rt = PFRuntime(
        run_dir=run_dir,
        run_id=run_id,
        spec=spec,
        adapter=adapter,
        board=board,
        board_rpc_dir=board_rpc_dir,
        host_user_fallback=True,
        native_bin_dir=BUILD_DIR,
        agent_image=local_root_image,
    )
    rt.seed_dir.mkdir(parents=True, exist_ok=True)
    (rt.seed_dir / "README.md").write_text("seed-rslave\n", encoding="utf-8")

    try:
        rt.prepare(["w1"])
        assert rt.effective_allow_other is False
        assert stat.S_IMODE(os.lstat(rt.pf_state_dir).st_mode) == 0o700
        assert stat.S_IMODE(os.lstat(rt.shared_dir).st_mode) == 0o755

        h1 = rt.start_worker("w1")
        env_res = h1.workspace.call(
            "bash",
            {"command": f'test "${PF_SHARED_DIR_ENV}" = "{PF_SHARED_DIR}" && test -d "{PF_SHARED_DIR}"'},
        )
        assert env_res["exit_code"] == 0, env_res

        w_res = h1.workspace.call(
            "write_file",
            {
                "path": "pf.toml",
                "content": '[shared]\npaths = ["shared/state.db", "shared/audit.log"]\n',
            },
        )
        assert "error" not in w_res and w_res.get("bytes_written", 0) > 0, w_res

        pub_res = h1.workspace.call("bash", {"command": 'pf publish pf.toml -m "enable shared in rslave"'})
        assert pub_res["exit_code"] == 0, pub_res

        write_res = h1.workspace.call(
            "bash",
            {
                "command": (
                    "python3 -c \""
                    "import os, sqlite3, pathlib; "
                    "os.makedirs('shared', exist_ok=True); "
                    "c = sqlite3.connect('shared/state.db'); "
                    "c.execute('PRAGMA journal_mode=WAL'); "
                    "c.execute('CREATE TABLE kv (k TEXT PRIMARY KEY, v TEXT)'); "
                    "c.execute(\\\"INSERT INTO kv VALUES ('mode', 'rslave')\\\"); "
                    "c.commit(); c.close(); "
                    "pathlib.Path('shared/audit.log').write_text('rslave:ok\\n'); "
                    f"assert os.readlink('shared/state.db') == '{PF_SHARED_DIR}/shared/state.db'"
                    "\""
                )
            },
        )
        assert write_res["exit_code"] == 0, write_res

        # Verify pf-fsop read_file works in rslave mode as well.
        read_res = h1.workspace.call("read_file", {"path": "shared/audit.log"})
        assert "error" not in read_res, read_res
        assert "rslave:ok" in read_res.get("output", "")

        export_dir = tmp_path / "export-rslave"
        materialize_pf_trunk(rt.store_db_path, export_dir)
        with sqlite3.connect(str(export_dir / "shared" / "state.db")) as exp_conn:
            rows = exp_conn.execute("SELECT k, v FROM kv").fetchall()
        assert rows == [("mode", "rslave")]
        assert (export_dir / "shared" / "audit.log").read_text(encoding="utf-8") == "rslave:ok\n"
    finally:
        rt.close()
        board.close()

    assert _containers_for_run(run_id) == []
    assert _active_mounts_under(run_dir) == []
    shutil.rmtree(rt.pf_state_dir)
    assert not rt.pf_state_dir.exists()
