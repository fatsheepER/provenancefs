"""WP-3 Part 3A tests:
1. Offline dependency tree `seed_scratch` kernel bind-mount passthrough (including nested
   `<subproject>/node_modules`, excluding cleanable dirs like `dist/`, skipping in `rslave` mode).
2. `pf-trace --skip-prefix` wiring from `seed_scratch_entries()` into `rpc_runner`, `tool_runner`,
   and `ContainerToolWorkspace` in both `allow_other` and `rslave` modes.
3. Incremental root ownership cleanup (`_chown_root_owned_best_effort` via
   `find <targets> -uid 0 -exec chown -h <uid>:<gid> {} +` with `chown -Rh` fallback)
   across `stop_worker`, `stop_worker_containers`, `close`, startup rollback, and `--at-base`.
4. `pf run --at-base` reflink mount fix for passthrough dependency trees + zero root residue.
5. Real Docker + `libfuse3` E2E verification on `react-lead-form`.
"""

from __future__ import annotations

import json
import os
import posixpath
import shutil
import sqlite3
import subprocess
import tempfile
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from pf_core.cas import files_share_physical_extents
from pf_core.mount import is_user_allow_other_enabled
from pf_core.observer import MAX_PF_TRACE_SKIP_PREFIXES
from pf_core.store import Store
from pf_plugins.harbor.adapter import HarborAdapter, SeedWorkspaceInfo
from pf_plugins.harbor.docker import ExecResult, ImageRuntimeInfo, MountSpec
from pf_plugins.harbor.spec import load_task_spec
from pf_runner.board import BoardRpcServer, BoardService
from pf_runner.pf_runtime import (
    _PASSTHROUGH_DEP_DIRNAMES,
    PFRuntime,
    PFWorkerHandle,
    _build_trace_skip_prefixes,
    _chown_root_owned_best_effort,
    _is_passthrough_dep_entry,
    _select_passthrough_dep_entries,
)

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "native"
NATIVE_BIN_DIR = NATIVE_DIR / "build"
TB4_TASKS_ROOT = Path.home() / "codes" / "terminal-bench" / "tasks"
REACT_LEAD_FORM_TASK = TB4_TASKS_ROOT / "react-lead-form"


def _has_fuse3() -> bool:
    return bool(shutil.which("fusermount3")) and Path("/dev/fuse").exists()


def _has_docker() -> bool:
    return (
        bool(shutil.which("docker"))
        and subprocess.run(["docker", "info"], capture_output=True, check=False).returncode == 0
    )


def _is_btrfs(path: Path) -> bool:
    proc = subprocess.run(["stat", "-f", "-c", "%T", str(path)], capture_output=True, text=True, check=False)
    return proc.returncode == 0 and proc.stdout.strip().lower() == "btrfs"


def _count_sqlite_mentions(db_path: Path, needle: str) -> dict[str, int]:
    """Count rows across EVERY user table in `store.sqlite3` whose text columns contain `needle`."""
    hits: dict[str, int] = {}
    conn = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)
    try:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        ]
        for tbl in tables:
            cols = [r[1] for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()]
            if not cols:
                continue
            where = " OR ".join(f"CAST({col} AS TEXT) LIKE ?" for col in cols)
            cnt = conn.execute(
                f"SELECT COUNT(*) FROM {tbl} WHERE {where}",
                tuple(f"%{needle}%" for _ in cols),
            ).fetchone()[0]
            if cnt:
                hits[tbl] = int(cnt)
    finally:
        conn.close()
    return hits


def _find_root_owned_paths(root: Path) -> list[str]:
    """Return any file, dir, or symlink under `root` whose `lstat().st_uid == 0`."""
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        cur = Path(dirpath)
        for name in dirnames:
            p = cur / name
            if os.lstat(p).st_uid == 0:
                found.append(str(p.relative_to(root)))
        for name in filenames:
            p = cur / name
            if os.lstat(p).st_uid == 0:
                found.append(str(p.relative_to(root)))
    return found


@pytest.fixture(scope="module")
def built_native_bins() -> Path:
    res = subprocess.run(
        ["make", "-C", str(NATIVE_DIR), "all"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"make failed:\nstdout={res.stdout}\nstderr={res.stderr}"
    for name in ("pf", "board", "pf-fsop", "pf-trace"):
        assert (NATIVE_BIN_DIR / name).is_file(), f"missing built binary {name}"
    return NATIVE_BIN_DIR


@pytest.fixture
def btrfs_workdir() -> Iterator[Path]:
    base = Path.home() / ".cache" / "provenancefs-pytest"
    base.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="pf-wp3-pt-", dir=base))
    try:
        yield work
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ---------------------------------------------------------------------------
# 1. Passthrough dependency directory selection unit tests
# ---------------------------------------------------------------------------


def test_select_passthrough_dep_entries_nested_excludes_dist_and_symlinks(tmp_path: Path) -> None:
    assert set(_PASSTHROUGH_DEP_DIRNAMES) == {"node_modules", ".venv", "venv"}

    scratch = tmp_path / "scratch"
    (scratch / "node_modules" / "vite").mkdir(parents=True)
    (scratch / "barber-shop-site" / "node_modules" / "react").mkdir(parents=True)
    (scratch / "apps" / "web" / "pkg" / "node_modules").mkdir(parents=True)
    (scratch / "services" / "ml" / ".venv" / "bin").mkdir(parents=True)
    (scratch / "tools" / "venv" / "bin").mkdir(parents=True)
    # Cleanable build/cache dirs must NEVER be bind-mounted.
    (scratch / "dist" / "assets").mkdir(parents=True)
    (scratch / "frontend" / "dist").mkdir(parents=True)
    (scratch / ".pytest_cache").mkdir(parents=True)
    (scratch / "__pycache__").mkdir(parents=True)
    # Symlinked dir and regular file named like a dep dir must be rejected.
    real_target = tmp_path / "outside_target"
    real_target.mkdir()
    (scratch / "symlinked").mkdir(parents=True)
    os.symlink(real_target, scratch / "symlinked" / "node_modules")
    (scratch / "not_a_dir").mkdir(parents=True)
    (scratch / "not_a_dir" / "venv").write_text("file-not-dir\n", encoding="utf-8")
    # Nested node_modules inside an already-selected node_modules should be deduped.
    (scratch / "node_modules" / "nested" / "node_modules").mkdir(parents=True)

    entries = [
        "node_modules",
        "node_modules/nested/node_modules",
        "barber-shop-site/node_modules",
        "apps/web/pkg/node_modules",
        "services/ml/.venv",
        "tools/venv",
        "dist",
        "frontend/dist",
        ".pytest_cache",
        "__pycache__",
        "symlinked/node_modules",
        "not_a_dir/venv",
        "missing/node_modules",
        "../escape/node_modules",
    ]
    selected = _select_passthrough_dep_entries(entries, scratch)
    rels = [rel for rel, _ in selected]
    assert rels == [
        "node_modules",
        "barber-shop-site/node_modules",
        "tools/venv",
        "services/ml/.venv",
        "apps/web/pkg/node_modules",
    ]
    for rel, host_src in selected:
        assert host_src == scratch / rel
        assert host_src.is_dir() and not host_src.is_symlink()

    assert _is_passthrough_dep_entry("barber-shop-site/node_modules") is True
    assert _is_passthrough_dep_entry("dist") is False
    assert _is_passthrough_dep_entry("frontend/dist") is False
    assert _is_passthrough_dep_entry("../node_modules") is False


def test_build_trace_skip_prefixes_normalizes_dedupes_and_caps() -> None:
    prefixes = _build_trace_skip_prefixes(
        "/app/",
        [
            "node_modules",
            "barber-shop-site/node_modules/",
            "dist",
            "node_modules",
            ".",
            "../outside",
            ".venv",
        ],
    )
    assert prefixes == (
        "/app/node_modules",
        "/app/barber-shop-site/node_modules",
        "/app/dist",
        "/app/.venv",
    )

    # Cap at MAX_PF_TRACE_SKIP_PREFIXES (32), prioritizing dependency trees over misc scratch dirs.
    many_entries = [f"cache_{i:02d}" for i in range(40)] + [
        "barber-shop-site/node_modules",
        ".venv",
    ]
    capped = _build_trace_skip_prefixes("/app", many_entries)
    assert len(capped) == MAX_PF_TRACE_SKIP_PREFIXES
    assert capped[0] == "/app/barber-shop-site/node_modules"
    assert capped[1] == "/app/.venv"


# ---------------------------------------------------------------------------
# 2. Incremental root ownership cleanup unit tests
# ---------------------------------------------------------------------------


def test_chown_root_owned_best_effort_find_primary_and_fallback() -> None:
    calls: list[tuple[list[str], str | None]] = []
    ctr = MagicMock()
    ctr.exec.side_effect = lambda cmd, **kw: (
        calls.append((list(cmd), kw.get("user"))),
        ExecResult(exit_code=0, stdout="", stderr="", duration_ms=4),
    )[1]

    ok = _chown_root_owned_best_effort(
        ctr,
        ("/app/node_modules", "/app/barber-shop-site/node_modules", "/app/node_modules"),
        1000,
        1000,
        runs_as_root=True,
        timeout_sec=3.0,
    )
    assert ok is True
    assert calls == [
        (
            [
                "find",
                "/app/node_modules",
                "/app/barber-shop-site/node_modules",
                "-uid",
                "0",
                "-exec",
                "chown",
                "-h",
                "1000:1000",
                "{}",
                "+",
            ],
            "0:0",
        )
    ]

    # Guard cases: non-root container, host uid 0, empty/root targets -> no exec.
    ctr.reset_mock()
    assert _chown_root_owned_best_effort(ctr, ("/app/node_modules",), 1000, 1000, runs_as_root=False) is False
    assert _chown_root_owned_best_effort(ctr, ("/app/node_modules",), 0, 0, runs_as_root=True) is False
    assert _chown_root_owned_best_effort(ctr, ("/", ".", ""), 1000, 1000, runs_as_root=True) is False
    ctr.exec.assert_not_called()

    # Fallback to `chown -Rh` when `find` fails (e.g. missing binary rc=127).
    fb_calls: list[list[str]] = []
    ctr_fb = MagicMock()

    def _exec_fb(cmd: list[str], **_kw: Any) -> ExecResult:
        fb_calls.append(list(cmd))
        if cmd[0] == "find":
            return ExecResult(exit_code=127, stdout="", stderr="find: not found", duration_ms=1)
        return ExecResult(exit_code=0, stdout="", stderr="", duration_ms=2)

    ctr_fb.exec.side_effect = _exec_fb
    assert _chown_root_owned_best_effort(ctr_fb, ("/app/node_modules",), 1000, 1000, runs_as_root=True) is True
    assert fb_calls[0][0] == "find"
    assert fb_calls[1] == ["chown", "-Rh", "1000:1000", "/app/node_modules"]

    # When `find` times out, do NOT double teardown delay with `chown -Rh`.
    timeout_calls: list[list[str]] = []
    ctr_to = MagicMock()

    def _exec_to(cmd: list[str], **_kw: Any) -> ExecResult:
        timeout_calls.append(list(cmd))
        return ExecResult(exit_code=124, stdout="", stderr="", duration_ms=3000, timed_out=True)

    ctr_to.exec.side_effect = _exec_to
    assert _chown_root_owned_best_effort(ctr_to, ("/app/node_modules",), 1000, 1000, runs_as_root=True) is False
    assert len(timeout_calls) == 1


# ---------------------------------------------------------------------------
# 3. PFRuntime.start_worker / teardown / rollback / at_base unit wiring tests
# ---------------------------------------------------------------------------


def _make_dummy_task_spec(tmp_path: Path) -> Any:
    task_dir = tmp_path / "dummy-task"
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "environment" / "Dockerfile").write_text("FROM scratch\nWORKDIR /app\n", encoding="utf-8")
    (task_dir / "task.toml").write_text(
        'schema_version = "2.0"\nartifacts = []\n[task]\nname = "dummy/task"\n',
        encoding="utf-8",
    )
    return load_task_spec(task_dir)


def _init_store_with_nested_seed_scratch(run_dir: Path, workers: tuple[str, ...] = ("w1",)) -> Store:
    seed = run_dir / "pf-state" / "seed"
    (seed / "src").mkdir(parents=True)
    (seed / "src" / "app.ts").write_text("export const v = 1;\n", encoding="utf-8")
    (seed / "node_modules" / "pkg").mkdir(parents=True)
    (seed / "node_modules" / "pkg" / "index.js").write_text("module.exports = 1;\n", encoding="utf-8")
    (seed / "barber-shop-site" / "node_modules" / "pkg2").mkdir(parents=True)
    (seed / "barber-shop-site" / "node_modules" / "pkg2" / "index.js").write_text("module.exports = 2;\n", encoding="utf-8")
    (seed / ".venv" / "bin").mkdir(parents=True)
    (seed / ".venv" / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
    (seed / "dist").mkdir(parents=True)
    (seed / "dist" / "bundle.js").write_text("console.log(1);\n", encoding="utf-8")

    db_path = run_dir / "pf-state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="wp3-unit", prefer_reflink=False)
    for wid in workers:
        store.dispatch(wid, worker_id=wid, prefer_reflink=False)
    return store


@pytest.mark.parametrize("allow_other_mode", [True, False])
def test_start_worker_passthrough_mounts_and_trace_skip_prefixes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    allow_other_mode: bool,
) -> None:
    import pf_runner.pf_runtime as pf_rt_mod

    spec = _make_dummy_task_spec(tmp_path)
    run_dir = tmp_path / f"run-{allow_other_mode}"
    with _init_store_with_nested_seed_scratch(run_dir):
        pass

    board = BoardService(run_dir / "board.sqlite3")
    monkeypatch.setattr(pf_rt_mod, "is_user_allow_other_enabled", lambda: allow_other_mode)

    captured: dict[str, Any] = {"validation_runners": [], "ws_kwargs": None, "extra_mounts": None}

    class _FakeMountedSession:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self.stopped = False

        def start(self) -> _FakeMountedSession:
            return self

        def stop(self) -> None:
            self.stopped = True

    class _FakeContainer:
        def __init__(self) -> None:
            self.container_id = "fake-ctr-123"
            self.exec_cmds: list[list[str]] = []
            self.removed = False

        def exec(self, cmd: list[str], **_kw: Any) -> ExecResult:
            self.exec_cmds.append(list(cmd))
            return ExecResult(exit_code=0, stdout="", stderr="", duration_ms=1)

        def remove(self, force: bool = True) -> None:
            self.removed = True

    fake_ctr = _FakeContainer()
    adapter = MagicMock(spec=HarborAdapter)
    adapter.docker_bin = "docker"

    def _fake_start_ctr(*_a: Any, **kw: Any) -> _FakeContainer:
        captured["extra_mounts"] = tuple(kw.get("extra_mounts", ()))
        return fake_ctr

    adapter.start_agent_container.side_effect = _fake_start_ctr

    class _FakeValidationRunner:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.trace_skip_prefixes = tuple(kwargs.get("trace_skip_prefixes", ()))
            self.recorder = MagicMock()
            captured["validation_runners"].append(self)

    class _FakeContainerToolWorkspace:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.identity = {"container_id": args[0]}
            self._trace_skip_prefixes = tuple(kwargs.get("trace_skip_prefixes", ()))
            captured["ws_kwargs"] = kwargs

    monkeypatch.setattr(pf_rt_mod, "MountedSession", _FakeMountedSession)
    monkeypatch.setattr(pf_rt_mod, "ValidationRunner", _FakeValidationRunner)
    monkeypatch.setattr(pf_rt_mod, "ContainerToolWorkspace", _FakeContainerToolWorkspace)
    monkeypatch.setattr(pf_rt_mod, "is_container_running", lambda *_a, **_kw: True)

    rt = PFRuntime(
        run_dir=run_dir,
        run_id="wp3-unit",
        spec=spec,
        adapter=adapter,
        board=board,
        board_rpc_dir=run_dir / "board-rpc",
        host_user_fallback=not allow_other_mode,
        agent_image="dummy:latest",
    )
    rt._rpc_server = MagicMock()
    rt._seed_info = SeedWorkspaceInfo(
        dest_dir=rt.seed_dir,
        image="dummy:latest",
        workdir="/app",
        runtime_info=ImageRuntimeInfo(
            image="dummy:latest",
            workdir="/app",
            user_spec="root",
            uid=0,
            gid=0,
            username="root",
        ),
        extracted_entries=0,
        skipped_protected_relpaths=(),
        anti_cheat_mounts=(),
    )

    try:
        handle = rt.start_worker("w1")

        # 1. trace_skip_prefixes wired into rpc_runner, tool_runner, and ContainerToolWorkspace in BOTH modes!
        expected_skips = {
            "/app/.venv",
            "/app/barber-shop-site/node_modules",
            "/app/dist",
            "/app/node_modules",
        }
        assert len(captured["validation_runners"]) == 2
        for runner in captured["validation_runners"]:
            assert set(runner.trace_skip_prefixes) == expected_skips
        assert set(captured["ws_kwargs"]["trace_skip_prefixes"]) == expected_skips

        # 2. Passthrough bind mounts present ONLY in allow_other mode; dist is NEVER bind-mounted.
        mount_targets = {m.target: m for m in captured["extra_mounts"]}
        assert "/app/dist" not in mount_targets
        if allow_other_mode:
            assert handle.passthrough_targets == (
                "/app/.venv",
                "/app/node_modules",
                "/app/barber-shop-site/node_modules",
            )
            for rel in (".venv", "node_modules", "barber-shop-site/node_modules"):
                target = posixpath.join("/app", rel)
                assert target in mount_targets
                assert mount_targets[target].read_only is False
                assert mount_targets[target].source == str(
                    rt.pf_state_dir / "sessions" / "w1" / "scratch" / rel
                )
        else:
            assert handle.passthrough_targets == ()
            for rel in (".venv", "node_modules", "barber-shop-site/node_modules"):
                assert posixpath.join("/app", rel) not in mount_targets

        # 3. stop_worker reclaims root-owned files on passthrough targets BEFORE removing container.
        rt.stop_worker("w1")
        assert fake_ctr.removed is True
        if allow_other_mode:
            assert any(
                cmd[0] == "find"
                and "/app/node_modules" in cmd
                and "/app/barber-shop-site/node_modules" in cmd
                and "-uid" in cmd
                for cmd in fake_ctr.exec_cmds
            ), fake_ctr.exec_cmds
        else:
            assert not any(cmd[0] == "find" for cmd in fake_ctr.exec_cmds)
    finally:
        board.close()


def test_start_worker_rollback_stop_containers_and_close_invoke_root_chown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pf_runner.pf_runtime as pf_rt_mod

    spec = _make_dummy_task_spec(tmp_path)
    run_dir = tmp_path / "run-rollback"
    with _init_store_with_nested_seed_scratch(run_dir):
        pass

    board = BoardService(run_dir / "board.sqlite3")
    monkeypatch.setattr(pf_rt_mod, "is_user_allow_other_enabled", lambda: True)
    monkeypatch.setattr(pf_rt_mod, "is_container_running", lambda *_a, **_kw: True)

    order: list[str] = []

    class _FakeMounted:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def start(self) -> _FakeMounted:
            return self

        def stop(self) -> None:
            order.append("unmount")

    class _FakeCtr:
        def __init__(self) -> None:
            self.container_id = "ctr-rb-1"

        def exec(self, cmd: list[str], **_kw: Any) -> ExecResult:
            order.append(f"exec:{cmd[0]}:{' '.join(cmd)}")
            return ExecResult(exit_code=0, stdout="", stderr="", duration_ms=1)

        def remove(self, force: bool = True) -> None:
            order.append("remove")

    fake_ctr = _FakeCtr()
    adapter = MagicMock(spec=HarborAdapter)
    adapter.docker_bin = "docker"
    adapter.start_agent_container.return_value = fake_ctr

    monkeypatch.setattr(pf_rt_mod, "MountedSession", _FakeMounted)
    monkeypatch.setattr(pf_rt_mod, "ValidationRunner", MagicMock())
    monkeypatch.setattr(pf_rt_mod, "ContainerToolWorkspace", MagicMock(side_effect=RuntimeError("boom")))

    rt = PFRuntime(
        run_dir=run_dir,
        run_id="wp3-rb",
        spec=spec,
        adapter=adapter,
        board=board,
        board_rpc_dir=run_dir / "board-rpc",
        host_user_fallback=False,
        agent_image="dummy:latest",
    )
    rt._rpc_server = MagicMock()
    rt._seed_info = SeedWorkspaceInfo(
        dest_dir=rt.seed_dir,
        image="dummy:latest",
        workdir="/app",
        runtime_info=ImageRuntimeInfo(
            image="dummy:latest",
            workdir="/app",
            user_spec="root",
            uid=0,
            gid=0,
            username="root",
        ),
        extracted_entries=0,
        skipped_protected_relpaths=(),
        anti_cheat_mounts=(),
    )

    try:
        # 1. Startup exception rollback reclaims passthrough targets before container removal.
        with pytest.raises(RuntimeError, match="boom"):
            rt.start_worker("w1")
        find_idx = next(i for i, e in enumerate(order) if e.startswith("exec:find:"))
        rm_idx = order.index("remove")
        assert find_idx < rm_idx, order
        assert "/app/node_modules" in order[find_idx]

        # 2. stop_worker_containers() and close() both reclaim passthrough targets before remove.
        for method_name in ("stop_worker_containers", "close"):
            m_order: list[str] = []
            ctr_m = MagicMock()
            ctr_m.exec.side_effect = lambda cmd, _log=m_order, **_kw: (
                _log.append(f"exec:{cmd[0]}:{' '.join(cmd)}"),
                ExecResult(exit_code=0, stdout="", stderr="", duration_ms=1),
            )[1]
            ctr_m.remove.side_effect = lambda _log=m_order, **_kw: _log.append("remove")
            h = PFWorkerHandle(
                worker_id="w1",
                session_id="w1",
                mountpoint=tmp_path / "m",
                mounted=MagicMock(),
                container=ctr_m,
                container_name="ctr-m",
                workspace=MagicMock(),
                compaction_snapshot=lambda: "",
                tool_store=MagicMock(),
                rpc_store=MagicMock(),
                rpc_runner=MagicMock(),
                runs_as_root=True,
                passthrough_targets=("/app/node_modules",),
            )
            rt._workers = {"w1": h}
            rt._closed = False
            if method_name == "stop_worker_containers":
                rt.stop_worker_containers(["w1"])
            else:
                rt.close()
            f_i = next(i for i, e in enumerate(m_order) if e.startswith("exec:find:"))
            r_i = m_order.index("remove")
            assert f_i < r_i, (method_name, m_order)
            assert "/app/node_modules" in m_order[f_i]
    finally:
        board.close()


@pytest.mark.parametrize("allow_other_mode", [True, False])
def test_at_base_runner_reflink_mounts_and_chown_unit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    allow_other_mode: bool,
) -> None:
    import pf_runner.pf_runtime as pf_rt_mod

    spec = _make_dummy_task_spec(tmp_path)
    run_dir = tmp_path / f"run-atbase-{allow_other_mode}"
    store = _init_store_with_nested_seed_scratch(run_dir)
    board = BoardService(run_dir / "board.sqlite3")
    monkeypatch.setattr(pf_rt_mod, "is_user_allow_other_enabled", lambda: allow_other_mode)

    events: list[str] = []
    captured_mounts: list[tuple[MountSpec, ...]] = []
    mp_dirs_before_ctr_start: dict[str, bool] = {}

    class _FakeMountedSnapshot:
        def __init__(self, _db: Any, _pub: int, mp: Path, **_kw: Any) -> None:
            self.mp = Path(mp)

        def start(self) -> _FakeMountedSnapshot:
            events.append("snap.start")
            return self

        def stop(self) -> None:
            events.append("snap.stop")

    class _FakeAgentContainer:
        def __init__(self, cfg: Any, **_kw: Any) -> None:
            self.cfg = cfg
            self.container_id = "ab-ctr-1"

        def start(self) -> None:
            events.append("ctr.start")
            mp = self.cfg.workspace_mount
            for rel in ("node_modules", "barber-shop-site/node_modules", ".venv"):
                mp_dirs_before_ctr_start[rel] = (mp / rel).is_dir()

        def exec(self, cmd: list[str], **_kw: Any) -> ExecResult:
            events.append(f"ctr.exec:{cmd[0]}:{' '.join(cmd)}")
            return ExecResult(exit_code=0, stdout="", stderr="", duration_ms=1)

        def remove(self, force: bool = True) -> None:
            events.append("ctr.remove")

    adapter = HarborAdapter()
    orig_build = adapter.build_agent_container_config

    def _spy_build(*args: Any, **kwargs: Any) -> Any:
        captured_mounts.append(tuple(kwargs.get("extra_mounts", ())))
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(adapter, "build_agent_container_config", _spy_build)
    monkeypatch.setattr(pf_rt_mod, "MountedSnapshot", _FakeMountedSnapshot)
    monkeypatch.setattr(pf_rt_mod, "AgentContainer", _FakeAgentContainer)
    monkeypatch.setattr(
        pf_rt_mod,
        "_exec_in_ephemeral_container",
        lambda *_a, **_kw: (
            events.append("exec_ephemeral"),
            pf_rt_mod._AtBaseExecResult(returncode=0, stdout=b"ok", stderr=b"", duration_ms=5),
        )[1],
    )

    rt = PFRuntime(
        run_dir=run_dir,
        run_id="wp3-ab",
        spec=spec,
        adapter=adapter,
        board=board,
        board_rpc_dir=run_dir / "board-rpc",
        host_user_fallback=not allow_other_mode,
        agent_image="dummy:latest",
    )

    try:
        runner = rt._make_at_base_runner(
            worker_id="w1",
            session_id="w1",
            fuse_uid=0 if allow_other_mode else os.getuid(),
            fuse_gid=0 if allow_other_mode else os.getgid(),
            effective_user=None if allow_other_mode else f"{os.getuid()}:{os.getgid()}",
            effective_home=None if allow_other_mode else "/tmp",
            ac_mounts=(),
        )
        res = runner(
            store=store,
            publication=1,
            argv=["echo", "ok"],
            command="echo ok",
            cwd=".",
        )
        assert res.returncode == 0
        assert len(captured_mounts) == 1
        mounts_by_target = {m.target: m for m in captured_mounts[0]}
        assert "/app/dist" not in mounts_by_target

        if allow_other_mode:
            assert set(mounts_by_target) == {
                "/app/.venv",
                "/app/node_modules",
                "/app/barber-shop-site/node_modules",
            }
            for rel in ("node_modules", "barber-shop-site/node_modules", ".venv"):
                assert mp_dirs_before_ctr_start[rel] is True
            # Verify find-chown runs BEFORE ctr.remove and snap.stop!
            find_i = next(i for i, e in enumerate(events) if e.startswith("ctr.exec:find:"))
            rm_i = events.index("ctr.remove")
            stop_i = events.index("snap.stop")
            assert find_i < rm_i < stop_i, events
        else:
            assert mounts_by_target == {}
            assert not any(e.startswith("ctr.exec:find:") for e in events)

        # snap_root cleaned up completely (zero leftovers in snapshots-tmp).
        snap_parent = rt.pf_state_dir / "snapshots-tmp"
        assert list(snap_parent.iterdir()) == []
    finally:
        store.close()
        board.close()


# ---------------------------------------------------------------------------
# 4. Real Docker + libfuse3 E2E verification on `react-lead-form`
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (_has_fuse3() and _has_docker()), reason="requires libfuse3 and Docker")
@pytest.mark.skipif(not is_user_allow_other_enabled(), reason="requires /etc/fuse.conf user_allow_other")
@pytest.mark.skipif(not REACT_LEAD_FORM_TASK.is_dir(), reason="terminal-bench react-lead-form task unavailable")
def test_real_docker_react_lead_form_passthrough_speed_at_base_chown_and_trace_skip(
    btrfs_workdir: Path,
    built_native_bins: Path,
) -> None:
    """End-to-end real Docker + libfuse3 verification on `react-lead-form`:
    1. Kernel bind-mount passthrough active for `/app/node_modules` (non-FUSE mount on top of FUSE `/app`).
    2. Cross-worker Btrfs `filefrag` shared physical extents + COW write isolation.
    3. `store.sqlite3` has 0 rows referencing `node_modules`; `rm -rf dist` never hits `EBUSY`.
    4. Real container `npm test` wall time < 5 s (printed for exact measurement).
    5. `pf-trace` JSONL skips `/app/node_modules` `open` events while keeping `src/`/`tests/` + `exec`/`proc_exit`.
    6. `pf run --at-base -- npx vitest run` succeeds cleanly on published baseline without touching dirty draft.
    7. Incremental `find -uid 0 -exec chown -h ... {} +` works in `node:20-slim` and teardown leaves
       0 lingering Docker containers, 0 FUSE mounts, and 0 root-owned leaked files.
    """
    adapter = HarborAdapter()
    spec = adapter.load_task(REACT_LEAD_FORM_TASK)

    run_dir = btrfs_workdir / "run-react-wp3"
    run_id = f"tb4-r2-wp3-{uuid.uuid4().hex[:6]}"
    board_dir = run_dir / "runtime" / "board-rpc"
    board_dir.mkdir(parents=True, exist_ok=True)
    board = BoardService(run_dir / "board.sqlite3")
    board_rpc = BoardRpcServer(board, board_dir / "board.sock", socket_mode=0o666).start()

    rt = PFRuntime(
        run_dir=run_dir,
        run_id=run_id,
        spec=spec,
        adapter=adapter,
        board=board,
        board_rpc_dir=board_dir,
        allow_internet=False,
        host_user_fallback=False,
        native_bin_dir=built_native_bins,
    )
    assert rt.effective_allow_other is True

    try:
        rt.prepare(["w1", "w2"])
        h1 = rt.start_worker("w1")
        h2 = rt.start_worker("w2")
        ws1 = h1.workspace

        # 1. Verify passthrough bind-mount is active in Docker inspect and container VFS.
        assert h1.passthrough_targets == ("/app/node_modules",)
        assert h2.passthrough_targets == ("/app/node_modules",)
        insp = subprocess.run(
            ["docker", "inspect", h1.container.container_id],
            capture_output=True,
            text=True,
            check=True,
        )
        mounts = {m["Destination"]: m for m in json.loads(insp.stdout)[0]["Mounts"]}
        assert "/app/node_modules" in mounts
        assert mounts["/app/node_modules"]["Source"] == str(
            rt.pf_state_dir / "sessions" / "w1" / "scratch" / "node_modules"
        )
        assert "/app/dist" not in mounts

        fstype_check = h1.container.exec(
            ["sh", "-c", "stat -f -c '%T' /app && stat -f -c '%T' /app/node_modules"],
            timeout_sec=10.0,
        )
        assert fstype_check.exit_code == 0, fstype_check
        fs_lines = [ln.strip().lower() for ln in fstype_check.stdout.splitlines() if ln.strip()]
        assert len(fs_lines) == 2, fs_lines
        assert "fuse" in fs_lines[0], f"expected FUSE on /app, got {fs_lines}"
        assert "fuse" not in fs_lines[1], f"expected native kernel FS on /app/node_modules, got {fs_lines}"

        # 2. Cross-worker Btrfs physical extent sharing (`filefrag` / FIEMAP) + COW write isolation.
        w1_vite_pkg = rt.pf_state_dir / "sessions" / "w1" / "scratch" / "node_modules" / "vite" / "package.json"
        w2_vite_pkg = rt.pf_state_dir / "sessions" / "w2" / "scratch" / "node_modules" / "vite" / "package.json"
        seed_vite_pkg = rt.pf_state_dir / "seed_scratch" / "node_modules" / "vite" / "package.json"
        assert w1_vite_pkg.is_file() and w2_vite_pkg.is_file() and seed_vite_pkg.is_file()
        if _is_btrfs(run_dir):
            assert files_share_physical_extents(w1_vite_pkg, w2_vite_pkg)
            assert files_share_physical_extents(seed_vite_pkg, w1_vite_pkg)
            if shutil.which("filefrag"):
                ff1 = subprocess.run(["filefrag", "-v", str(w1_vite_pkg)], capture_output=True, text=True, check=True)
                ff2 = subprocess.run(["filefrag", "-v", str(w2_vite_pkg)], capture_output=True, text=True, check=True)
                assert "shared" in ff1.stdout.lower() and "shared" in ff2.stdout.lower(), (ff1.stdout, ff2.stdout)

        # Write root-owned cache file + symlink + mutated file inside w1's `/app/node_modules`, verify w2 isolated!
        mutate_w1 = h1.container.exec(
            [
                "sh",
                "-c",
                "mkdir -p /app/node_modules/.vite/deps && "
                "printf 'w1-root-cache\\n' > /app/node_modules/.vite/deps/marker.txt && "
                "ln -sf marker.txt /app/node_modules/.vite/deps/marker.link && "
                "printf '{\"mutated\":true}\\n' > /app/node_modules/.wp3-isolated.json",
            ],
            timeout_sec=10.0,
        )
        assert mutate_w1.exit_code == 0, mutate_w1
        w1_marker = rt.pf_state_dir / "sessions" / "w1" / "scratch" / "node_modules" / ".vite" / "deps" / "marker.txt"
        w1_link = rt.pf_state_dir / "sessions" / "w1" / "scratch" / "node_modules" / ".vite" / "deps" / "marker.link"
        assert os.lstat(w1_marker).st_uid == 0
        assert os.lstat(w1_link).st_uid == 0
        assert not (rt.pf_state_dir / "sessions" / "w2" / "scratch" / "node_modules" / ".vite" / "deps" / "marker.txt").exists()
        assert not (rt.pf_state_dir / "seed_scratch" / "node_modules" / ".vite" / "deps" / "marker.txt").exists()
        w2_iso = h2.container.exec(["test", "!", "-e", "/app/node_modules/.wp3-isolated.json"], timeout_sec=10.0)
        assert w2_iso.exit_code == 0, w2_iso

        # 3. Write real Vitest test file, publish baseline pub #2, and measure `npm test` wall time!
        write_test = ws1.call(
            "write_file",
            {
                "path": "/app/tests/smoke.test.ts",
                "content": (
                    "import { describe, it, expect } from 'vitest'\n"
                    "import { submitLead } from '../src/lib/submitLead'\n"
                    "import leadInput from '../src/data/lead_input.json'\n\n"
                    "describe('lead smoke', () => {\n"
                    "  it('accepts fixture lead', async () => {\n"
                    "    const res = await submitLead(leadInput)\n"
                    "    expect(res.status).toBe('accepted')\n"
                    "  })\n"
                    "})\n"
                ),
            },
        )
        assert "error" not in write_test, write_test

        pub_res = ws1.call("bash", {"command": 'pf publish -m "add vitest smoke test"'})
        assert pub_res["exit_code"] == 0, pub_res

        trace_dir_w1 = run_dir / "workers" / "w1" / "pf-trace"
        before_traces = set(trace_dir_w1.glob("*.jsonl"))

        t0 = time.monotonic()
        res_test = ws1.call("bash", {"command": "npm test"})
        npm_test_sec = time.monotonic() - t0
        print(f"\n[WP3-MEASURED] react-lead-form npm test wall time: {npm_test_sec:.3f}s")
        assert res_test["exit_code"] == 0, res_test
        assert npm_test_sec < 5.0, f"expected npm test < 5.0s with passthrough, got {npm_test_sec:.3f}s"

        # 4. Verify `pf-trace` JSONL skipped `/app/node_modules` `open` events while keeping `src/`, `tests/`, `exec`, `proc_exit`.
        after_traces = sorted(set(trace_dir_w1.glob("*.jsonl")) - before_traces)
        assert after_traces, "expected a new pf-trace JSONL file for npm test"
        trace_events = [
            json.loads(line)
            for p in after_traces
            for line in p.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        open_paths = [str(ev.get("path", "")) for ev in trace_events if ev.get("kind") == "open"]
        event_kinds = {str(ev.get("kind", "")) for ev in trace_events}
        nm_opens = [
            p for p in open_paths if p == "/app/node_modules" or p.startswith("/app/node_modules/")
        ]
        assert nm_opens == [], f"pf-trace leaked node_modules open events: {nm_opens[:5]}"
        assert any(p.startswith("/app/src/") for p in open_paths), f"missing /app/src/ open events: {open_paths[:20]}"
        assert "/app/tests/smoke.test.ts" in open_paths, f"missing smoke.test.ts open event: {open_paths[:20]}"
        assert "exec" in event_kinds and "proc_exit" in event_kinds, event_kinds

        # Verify `rm -rf dist && npm run build` works cleanly (never hits EBUSY).
        res_build = ws1.call("bash", {"command": "npm run build && rm -rf /app/dist && npm run build"})
        assert res_build["exit_code"] == 0, res_build

        # 5. Break w1's unpublished draft, then run `pf run --at-base -- npx vitest run`!
        orig_submit = ws1.call("read_file", {"path": "/app/src/lib/submitLead.ts"})
        assert "error" not in orig_submit, orig_submit
        break_draft = ws1.call(
            "write_file",
            {
                "path": "/app/src/lib/submitLead.ts",
                "content": "export async function submitLead() { return { status: 'broken' } }\n",
            },
        )
        assert "error" not in break_draft, break_draft

        t_ab = time.monotonic()
        at_base_res = ws1.call("bash", {"command": "pf run --at-base -- npx vitest run"})
        at_base_sec = time.monotonic() - t_ab
        print(f"[WP3-MEASURED] react-lead-form pf run --at-base -- npx vitest run: {at_base_sec:.3f}s")
        assert at_base_res["exit_code"] == 0, at_base_res

        # Dirty draft MUST remain untouched after `--at-base`!
        after_draft = ws1.call("read_file", {"path": "/app/src/lib/submitLead.ts"})
        assert "broken" in after_draft.get("output", ""), after_draft
        # Ephemeral snapshots-tmp MUST be completely cleaned up!
        snap_parent = rt.pf_state_dir / "snapshots-tmp"
        assert not snap_parent.exists() or list(snap_parent.iterdir()) == []

        # 6. Verify `store.sqlite3` has ZERO rows referencing `node_modules`.
        rt.checkpoint_state()
        assert _count_sqlite_mentions(rt.store_db_path, "node_modules") == {}

        # 7. Verify incremental `find -uid 0 -exec chown -h ... {} +` works fast inside `node:20-slim`.
        t_ch = time.monotonic()
        ok_chown = _chown_root_owned_best_effort(
            h1.container,
            h1.passthrough_targets,
            runs_as_root=h1.runs_as_root,
            timeout_sec=3.0,
        )
        chown_ms = (time.monotonic() - t_ch) * 1000.0
        print(f"[WP3-MEASURED] incremental find -uid 0 chown on node_modules: {chown_ms:.1f}ms")
        assert ok_chown is True
        assert os.lstat(w1_marker).st_uid == os.getuid()
        assert os.lstat(w1_link).st_uid == os.getuid()

        # Re-create a fresh root-owned file right before `rt.close()` to verify teardown itself reclaims it.
        recreate_root = h1.container.exec(
            ["sh", "-c", "printf 'teardown-check\\n' > /app/node_modules/.vite/deps/teardown.txt"],
            timeout_sec=10.0,
        )
        assert recreate_root.exit_code == 0, recreate_root
        teardown_file = rt.pf_state_dir / "sessions" / "w1" / "scratch" / "node_modules" / ".vite" / "deps" / "teardown.txt"
        assert os.lstat(teardown_file).st_uid == 0
    finally:
        rt.close()
        board_rpc.close()
        board.close()

    # 8. Host hygiene after `rt.close()`: 0 containers, 0 FUSE mounts, 0 root-owned files!
    ps_out = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"label=org.provenancefs.run-id={run_id}"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert ps_out.stdout.strip() == "", f"lingering containers: {ps_out.stdout}"

    mounts_text = Path("/proc/mounts").read_text(encoding="utf-8")
    lingering_mounts = [ln for ln in mounts_text.splitlines() if str(run_dir) in ln]
    assert lingering_mounts == [], f"lingering FUSE mounts: {lingering_mounts}"

    root_owned = _find_root_owned_paths(run_dir)
    assert root_owned == [], f"root-owned files leaked under run_dir: {root_owned[:10]}"

    # Confirm non-root host user can delete the entire `run_dir` cleanly without ignore_errors!
    shutil.rmtree(run_dir)
    assert not run_dir.exists()
