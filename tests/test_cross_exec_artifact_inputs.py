"""P1 regression & real-stack tests: cross-execution-unit persistent artifact inputs within a single shell command.

Covers:
1. Generic single-shell repro: write generator/config first, execute another unit to read it
   and emit a persistent artifact. External command read list (`pf_activity_reads`) excludes
   same-command created files while per-artifact causal inputs (`pf_artifact_input_groups`)
   bind the artifact to the read-time persistent version of the generator/config.
2. Shell builtin producer (`printf ... > cfg.txt && awk ... cfg.txt > out.dat` and same-PID
   tail-call `printf ... > gen.py && python3 gen.py`) across bash/dash and BusyBox ash shapes.
3. Draft (`@~N`) vs trunk (`@vN`) handle isolation, `pf publish` promotion, and `pf_context`
   passive upstream reminders.
4. Multi-hop transitive chain (`cfg.txt -> gen.py -> out/artifact.bin`) in one shell command.
5. Multiple writes strictly before read (unique final binding) vs post-read overwrite / CPR
   collapse (keep known deps, mark incomplete `exact_causal=0`, never backfill final version,
   never fabricate placeholder versions), including pre-existing overwritten before & after read
   and 0-known-deps incomplete (`input_group=''`, `Reconciliation` status `'unknown'`).
6. Mid-command flush (`pf publish`) enabling unique intermediate version binding.
7. Post-read rename / post-read deletion of persistent inputs marking incomplete (`exact_causal=0`).
8. Counterexamples (0 false positives):
   - same-unit write+read (Condition b),
   - same-file self-loop,
   - pure ephemeral temp files (LogGC Rule 1),
   - Tier 3 scratch files,
   - unrelated sibling processes (Condition e),
   - verification reads strictly after artifact generation (Condition d),
   - concurrent unfinished write (Condition c).
9. Multi-output input group deduplication (`pf_artifact_input_groups` stores 1 shared group).
10. Real-stack FUSE + `pf-trace` + static C11 `pf` CLI (+ no-Python BusyBox Docker container):
    - Group 1: Python generator script written and executed in one shell vs two-tool-call flow.
    - Group 2: Non-Python BusyBox container using shell to create config consumed by `awk` vs
      two-tool-call flow.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from pf_core.activity import ActivityRecorder, get_activity
from pf_core.cli import PFCliDispatcher
from pf_core.contracts import (
    CONTAINER_PF_BIN,
    CONTAINER_TRACE_BIN,
    PF_RPC_SOCK_ENV,
    PF_TRACE_DIR,
    AccessMode,
    TraceEventFrame,
    TraceEventKind,
)
from pf_core.mount import MountedSession
from pf_core.observer import TimeoutBudget, run_observed_command
from pf_core.publication import publish, sync
from pf_core.queries import FileQueries
from pf_core.reconcile import Reconciliation
from pf_core.staleness import StalenessEngine
from pf_core.store import Store
from pf_core.validation import PfCommandDispatcher, PfRpcServer, ValidationRunner
from pf_core.view import View

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "native"
PF_TRACE_BIN = NATIVE_DIR / "build" / "pf-trace"
PF_CLI_BIN = NATIVE_DIR / "build" / "pf"
BUSYBOX_DOCKER_IMAGE = "swe-milestone-preflight/busybox:1.37.0"


def _has_fuse3() -> bool:
    return bool(shutil.which("fusermount3")) and Path("/dev/fuse").exists()


def _docker_image_available(image: str) -> bool:
    if shutil.which("docker") is None:
        return False
    res = subprocess.run(["docker", "image", "inspect", image], capture_output=True, check=False)
    return res.returncode == 0


def _ensure_native_bins() -> tuple[Path, Path]:
    if not (PF_TRACE_BIN.is_file() and PF_CLI_BIN.is_file()):
        if shutil.which("gcc") is None:
            pytest.skip("native binaries and gcc unavailable")
        res = subprocess.run(["make", "-C", str(NATIVE_DIR), "all"], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"make failed:\nstdout={res.stdout}\nstderr={res.stderr}"
    assert PF_TRACE_BIN.is_file() and PF_CLI_BIN.is_file()
    return PF_TRACE_BIN, PF_CLI_BIN


@pytest.fixture
def fuse_workdir() -> Iterator[Path]:
    if not _has_fuse3():
        pytest.skip("Linux fusermount3 / /dev/fuse unavailable")
    base = Path.home() / ".cache" / "provenancefs-pytest"
    base.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="pf-p1-cross-exec-", dir=base))
    try:
        yield work
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _make_store(tmp_path: Path, files: dict[str, bytes | str]) -> tuple[Store, Path]:
    seed = tmp_path / "seed"
    seed.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        dst = seed / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            dst.write_bytes(content)
        else:
            dst.write_text(content, encoding="utf-8")
    db_path = tmp_path / "pf-state" / "store.sqlite3"
    return Store.initialize(db_path, seed, origin="test:p1-cross-exec"), db_path


def _write_via_view(view: View, relpath: str, payload: bytes | str, *, mode: int = 0o644) -> None:
    raw = payload.encode("utf-8") if isinstance(payload, str) else payload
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
    view.flush(fh, pid)
    view.release(fh, pid)


def _write_row_meta(store: Store, act_id: str, path: str) -> tuple[int | None, str | None]:
    row = store.db.execute(
        "SELECT exact_causal, input_group FROM pf_activity_writes WHERE act_id = ? AND path = ?",
        (act_id, path),
    ).fetchone()
    assert row is not None, f"missing pf_activity_writes row for ({act_id}, {path})"
    exact = int(row["exact_causal"]) if row["exact_causal"] is not None else None
    gid = str(row["input_group"]) if row["input_group"] is not None else None
    return exact, gid


def _group_inputs_for_artifact(store: Store, act_id: str, path: str) -> dict[str, int]:
    _, gid = _write_row_meta(store, act_id, path)
    if not gid:
        return {}
    rows = store.db.execute(
        """
        SELECT input_path, input_version
        FROM pf_artifact_input_groups
        WHERE act_id = ? AND input_group = ? AND input_path != ?
        ORDER BY input_path ASC
        """,
        (act_id, gid, path),
    ).fetchall()
    return {str(r["input_path"]): int(r["input_version"]) for r in rows}


def _ev(
    kind: TraceEventKind,
    ts_ns: int,
    pid: int,
    *,
    ppid: int | None = None,
    path: str | None = None,
    dst_path: str | None = None,
    mode: AccessMode | None = None,
    flags: int | None = None,
    exit_code: int | None = None,
    cmd: str | None = None,
    extra: dict[str, object] | None = None,
) -> TraceEventFrame:
    return TraceEventFrame(
        kind=kind,
        ts_ns=ts_ns,
        pid=pid,
        ppid=ppid,
        tgid=pid,
        path=path,
        dst_path=dst_path,
        mode=mode,
        flags=flags,
        exit_code=exit_code,
        cmd=("sh" if cmd is None and kind == TraceEventKind.CMD_START else cmd),
        extra=extra or {},
    )


def _run_pf_cli(pf_bin: Path, rpc_sock: Path, args: list[str], *, cwd: Path) -> subprocess.CompletedProcess[bytes]:
    env = dict(os.environ)
    env[PF_RPC_SOCK_ENV] = str(rpc_sock)
    return subprocess.run(
        [str(pf_bin), *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        check=False,
    )


# ---------------------------------------------------------------------------
# 1. Core cross-exec single-shell reproduction & external read isolation
# ---------------------------------------------------------------------------


def test_cross_exec_new_generator_records_artifact_input_without_polluting_activity_reads(
    tmp_path: Path,
) -> None:
    """Single shell writes `gen.py` in u1 then executes `python3 gen.py` in u2 to emit `out/art.bin`.

    - `pf_activity_reads` MUST exclude same-command created `gen.py` (only external `seed.txt`).
    - `pf_artifact_input_groups` for `out/art.bin` MUST include both `seed.txt@v1` and `gen.py@~1`.
    - Editing `gen.py` -> `pf status` / `pf impact gen.py` / `pf check` report drift from `gen.py@~1`.
    - Rebuilding `out/art.bin` clears staleness.
    """
    store, _ = _make_store(
        tmp_path,
        {
            "pf.toml": '[derived]\ninclude = ["out/*.bin"]\n',
            "seed.txt": "alpha\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        runner = ValidationRunner(store, "w1", tmp_path / "ws", boundary=view)
        cli = PFCliDispatcher(runner)

        cmd = "cat <<'EOF' > gen.py && python3 gen.py"
        scope = runner.recorder.begin_activity(cmd, ".")
        t0 = time.time_ns()
        _write_via_view(view, "gen.py", "open('out/art.bin','wb').write(open('seed.txt','rb').read())\n")
        t1 = time.time_ns()
        time.sleep(0.002)
        t2 = time.time_ns()
        _write_via_view(view, "out/art.bin", b"\x00ALPHA-V1")
        t3 = time.time_ns()

        events = (
            _ev(TraceEventKind.CMD_START, t0 - 500, 10, ppid=1, cmd=cmd),
            _ev(TraceEventKind.EXEC, t0 - 400, 10, ppid=1, path="/bin/sh"),
            _ev(TraceEventKind.OPEN, t0 - 200, 11, ppid=10, path="/app/gen.py", mode=AccessMode.TRUNCATE, flags=577),
            _ev(TraceEventKind.EXEC, t0 - 100, 11, ppid=10, path="/usr/bin/cat"),
            _ev(TraceEventKind.PROC_EXIT, t1 + 100, 11, ppid=10, exit_code=0),
            _ev(TraceEventKind.EXEC, t2 - 100, 12, ppid=10, path="/usr/bin/python3"),
            _ev(TraceEventKind.OPEN, t2, 12, ppid=10, path="/app/gen.py", mode=AccessMode.READ),
            _ev(TraceEventKind.OPEN, t2 + 50, 12, ppid=10, path="/app/seed.txt", mode=AccessMode.READ),
            _ev(TraceEventKind.OPEN, t2 + 100, 12, ppid=10, path="/app/out/art.bin", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.PROC_EXIT, t3 + 100, 12, ppid=10, exit_code=0),
            _ev(TraceEventKind.PROC_EXIT, t3 + 200, 10, ppid=1, exit_code=0),
            _ev(TraceEventKind.CMD_END, t3 + 300, 10, ppid=1, exit_code=0),
        )
        rec = runner.recorder.finish_activity(scope, events=events, workspace_root="/app", exit_code=0)

        # Command's own external read list MUST still exclude same-command created `gen.py`!
        assert rec.read_handles == ("seed.txt@v1",)
        assert set(rec.write_handles) == {"gen.py@~1", "out/art.bin@~1"}
        loaded = get_activity(store, rec.act_id)
        assert loaded is not None
        assert loaded.read_handles == ("seed.txt@v1",)

        # Per-artifact causal group MUST include both external `seed.txt` and internal `gen.py@~1`.
        exact, gid = _write_row_meta(store, rec.act_id, "out/art.bin")
        assert exact == 1
        assert gid is not None
        snap = {r["path"]: int(r["version_id"]) for r in store.snapshot("w1")}
        assert _group_inputs_for_artifact(store, rec.act_id, "out/art.bin") == {
            "gen.py": snap["gen.py"],
            "seed.txt": snap["seed.txt"],
        }

        # Immediately after command: workspace is fresh.
        st0 = cli.dispatch(["status"])
        assert st0.exit_code == 0
        assert "STALE ARTIFACTS: none" in st0.stdout

        # Modify `gen.py` -> old artifact reports exact drift from `gen.py@~1`!
        _write_via_view(view, "gen.py", "open('out/art.bin','wb').write(b'V2')\n")
        st1 = cli.dispatch(["status"])
        assert st1.exit_code == 0
        assert "STALE ARTIFACTS: out/art.bin@~1 (from gen.py@~1, now @~2)" in st1.stdout

        imp1 = cli.dispatch(["impact", "gen.py"])
        assert imp1.exit_code == 0
        assert "STALE ARTIFACTS: out/art.bin@~1 (from gen.py@~1, now @~2)" in imp1.stdout

        chk1 = json.loads(cli.dispatch(["check", "--json"]).stdout)
        assert chk1["fresh"] is False
        assert chk1["stale_artifact_count"] == 1
        assert chk1["stale_artifacts"][0]["direct_drifts"][0]["input_path"] == "gen.py"
        assert chk1["stale_artifacts"][0]["direct_drifts"][0]["built_from_version"] == 1
        assert chk1["stale_artifacts"][0]["direct_drifts"][0]["built_from_is_draft"] is True

        # Rebuild `out/art.bin` -> staleness clears.
        s2 = runner.recorder.begin_activity("python3 gen.py", ".")
        t4 = time.time_ns()
        _write_via_view(view, "out/art.bin", b"\x00V2")
        t5 = time.time_ns()
        ev2 = (
            _ev(TraceEventKind.CMD_START, t4 - 200, 20, ppid=1, cmd="python3 gen.py"),
            _ev(TraceEventKind.EXEC, t4 - 100, 20, ppid=1, path="/usr/bin/python3"),
            _ev(TraceEventKind.OPEN, t4, 20, ppid=1, path="/app/gen.py", mode=AccessMode.READ),
            _ev(TraceEventKind.OPEN, t4 + 50, 20, ppid=1, path="/app/out/art.bin", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.PROC_EXIT, t5 + 100, 20, ppid=1, exit_code=0),
            _ev(TraceEventKind.CMD_END, t5 + 200, 20, ppid=1, exit_code=0),
        )
        runner.recorder.finish_activity(s2, events=ev2, workspace_root="/app", exit_code=0)
        assert "STALE ARTIFACTS: none" in cli.dispatch(["status"]).stdout
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 2. Shell builtin writes (printf/echo) + tail-call & BusyBox ash shapes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", ["bash_child_redir", "ash_parent_redir", "bash_tailcall"])
def test_cross_exec_shell_builtin_printf_then_consumer_all_shell_shapes(
    tmp_path: Path,
    shape: str,
) -> None:
    """Shell builtin `printf > cfg.txt` followed by `awk`/`python3` across bash, dash, and BusyBox ash shapes."""
    store, _ = _make_store(
        tmp_path,
        {"pf.toml": '[derived]\ninclude = ["out/*"]\n'},
    )
    try:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)

        scope = rec.begin_activity("printf 'k 1\\n' > cfg.txt && awk '{print $2}' cfg.txt > out/report.dat", ".")
        t_sh = time.time_ns()
        t_cfg_open = t_sh + 100
        time.sleep(0.002)
        _write_via_view(view, "cfg.txt", "k 1\n")
        time.sleep(0.002)
        t_exec = time.time_ns()
        t_read = t_exec + 500
        time.sleep(0.002)
        _write_via_view(view, "out/report.dat", "1\n")
        t_done = time.time_ns()

        if shape == "bash_child_redir":
            events = (
                _ev(TraceEventKind.CMD_START, t_sh - 100, 10, ppid=1),
                _ev(TraceEventKind.EXEC, t_sh, 10, ppid=1, path="/bin/bash"),
                _ev(TraceEventKind.OPEN, t_cfg_open, 10, ppid=1, path="/app/cfg.txt", mode=AccessMode.TRUNCATE, flags=577),
                _ev(TraceEventKind.OPEN, t_exec - 100, 11, ppid=10, path="/app/out/report.dat", mode=AccessMode.TRUNCATE, flags=577),
                _ev(TraceEventKind.EXEC, t_exec, 11, ppid=10, path="/usr/bin/awk"),
                _ev(TraceEventKind.OPEN, t_read, 11, ppid=10, path="/app/cfg.txt", mode=AccessMode.READ, flags=0),
                _ev(TraceEventKind.PROC_EXIT, t_done + 100, 11, ppid=10, exit_code=0),
                _ev(TraceEventKind.PROC_EXIT, t_done + 200, 10, ppid=1, exit_code=0),
                _ev(TraceEventKind.CMD_END, t_done + 300, 10, ppid=1, exit_code=0),
            )
        elif shape == "ash_parent_redir":
            events = (
                _ev(TraceEventKind.CMD_START, t_sh - 100, 10, ppid=1),
                _ev(TraceEventKind.EXEC, t_sh, 10, ppid=1, path="/bin/sh"),
                _ev(TraceEventKind.OPEN, t_cfg_open, 10, ppid=1, path="/app/cfg.txt", mode=AccessMode.TRUNCATE, flags=577),
                _ev(TraceEventKind.OPEN, t_exec - 100, 10, ppid=1, path="/app/out/report.dat", mode=AccessMode.TRUNCATE, flags=577),
                _ev(TraceEventKind.EXEC, t_exec, 11, ppid=10, path="/usr/bin/awk"),
                _ev(TraceEventKind.OPEN, t_read, 11, ppid=10, path="/app/cfg.txt", mode=AccessMode.READ, flags=0),
                _ev(TraceEventKind.PROC_EXIT, t_done + 100, 11, ppid=10, exit_code=0),
                _ev(TraceEventKind.PROC_EXIT, t_done + 200, 10, ppid=1, exit_code=0),
                _ev(TraceEventKind.CMD_END, t_done + 300, 10, ppid=1, exit_code=0),
            )
        else:  # bash_tailcall
            events = (
                _ev(TraceEventKind.CMD_START, t_sh - 100, 10, ppid=1),
                _ev(TraceEventKind.EXEC, t_sh, 10, ppid=1, path="/bin/bash"),
                _ev(TraceEventKind.OPEN, t_cfg_open, 10, ppid=1, path="/app/cfg.txt", mode=AccessMode.TRUNCATE, flags=577),
                _ev(TraceEventKind.EXEC, t_exec, 10, ppid=1, path="/usr/bin/python3"),
                _ev(TraceEventKind.OPEN, t_read, 10, ppid=1, path="/app/cfg.txt", mode=AccessMode.READ, flags=0),
                _ev(TraceEventKind.OPEN, t_read + 100, 10, ppid=1, path="/app/out/report.dat", mode=AccessMode.TRUNCATE, flags=577),
                _ev(TraceEventKind.PROC_EXIT, t_done + 100, 10, ppid=1, exit_code=0),
                _ev(TraceEventKind.CMD_END, t_done + 200, 10, ppid=1, exit_code=0),
            )

        act = rec.finish_activity(scope, events=events, workspace_root="/app", exit_code=0)
        assert act.read_handles == ()
        exact, gid = _write_row_meta(store, act.act_id, "out/report.dat")
        assert exact == 1 and gid is not None
        snap = {r["path"]: int(r["version_id"]) for r in store.snapshot("w1")}
        assert _group_inputs_for_artifact(store, act.act_id, "out/report.dat") == {"cfg.txt": snap["cfg.txt"]}

        # Editing cfg.txt marks out/report.dat stale!
        _write_via_view(view, "cfg.txt", "k 2\n")
        stale = StalenessEngine(store, "w1").analyze().stale_artifacts
        assert len(stale) == 1
        assert stale[0].artifact_path == "out/report.dat"
        assert stale[0].direct_drifts[0].format_short() == "from cfg.txt@~1, now @~2"
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 3. Draft `@~N` vs trunk `@vN` isolation + passive peer reminder
# ---------------------------------------------------------------------------


def test_cross_exec_draft_vs_trunk_isolation_and_passive_peer_reminder(tmp_path: Path) -> None:
    """Draft `@~N` promotes cleanly to trunk `@vN` on publish, and peer updates trigger passive reminder."""
    store, _ = _make_store(tmp_path, {"pf.toml": '[derived]\ninclude = ["out/*.bin"]\n'})
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        rec1 = ActivityRecorder(store, "w1", boundary=v1)

        scope = rec1.begin_activity("cat > gen.py && python3 gen.py", ".")
        _write_via_view(v1, "gen.py", "V = 1\n")
        _write_via_view(v1, "out/a.bin", b"\x00V1")
        events = (
            _ev(TraceEventKind.CMD_START, 10, 10, ppid=1),
            _ev(TraceEventKind.EXEC, 20, 11, ppid=10, path="/usr/bin/cat"),
            _ev(TraceEventKind.OPEN, 30, 11, ppid=10, path="/app/gen.py", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.PROC_EXIT, 40, 11, ppid=10, exit_code=0),
            _ev(TraceEventKind.EXEC, 50, 12, ppid=10, path="/usr/bin/python3"),
            _ev(TraceEventKind.OPEN, 60, 12, ppid=10, path="/app/gen.py", mode=AccessMode.READ),
            _ev(TraceEventKind.OPEN, 70, 12, ppid=10, path="/app/out/a.bin", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.PROC_EXIT, 80, 12, ppid=10, exit_code=0),
            _ev(TraceEventKind.CMD_END, 90, 10, ppid=1, exit_code=0),
        )
        rec1.finish_activity(scope, events=events, workspace_root="/app", exit_code=0)

        # Publish both gen.py@v1 and out/a.bin@v1 to trunk.
        assert publish(store, "w1", "publish gen and artifact", boundary=v1).state == "published"

        # w1 edits gen.py locally -> draft handle `@~2` vs promoted trunk `@v1`!
        _write_via_view(v1, "gen.py", "V = 2\n")
        stale_draft = StalenessEngine(store, "w1").analyze().stale_artifacts
        assert len(stale_draft) == 1
        assert stale_draft[0].handle == "out/a.bin@v1"
        assert stale_draft[0].direct_drifts[0].format_short() == "from gen.py@v1, now @~2"

        # w2 syncs pub #2, updates gen.py -> pub #3 (gen.py@v2).
        # Meanwhile w1 checks passive reminder on out/a.bin:
        assert sync(store, "w2", boundary=v2).state == "synced"
        _write_via_view(v2, "gen.py", "V = 3  # peer\n")
        assert publish(store, "w2", "peer update gen.py", boundary=v2).state == "published"
        ctx = FileQueries(store, "w1").passive_context_for_paths(["out/a.bin"])
        assert "gen.py" in ctx.text
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 4. Transitive multi-hop chain in one shell
# ---------------------------------------------------------------------------


def test_cross_exec_transitive_chain_in_one_shell(tmp_path: Path) -> None:
    """`u1 -> cfg.txt -> u2 -> gen.py -> u3 -> out/final.bin`: editing either cfg.txt or gen.py reports stale."""
    store, _ = _make_store(tmp_path, {"pf.toml": '[derived]\ninclude = ["out/*.bin"]\n'})
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=v1)

        scope = rec.begin_activity("write cfg && make gen && run gen", ".")
        _write_via_view(v1, "cfg.txt", "k=1\n")
        _write_via_view(v1, "gen.py", "# generated\n")
        _write_via_view(v1, "out/final.bin", b"\x00FINAL")
        events = (
            _ev(TraceEventKind.CMD_START, 10, 10, ppid=1),
            _ev(TraceEventKind.EXEC, 20, 11, ppid=10, path="/usr/bin/cat"),
            _ev(TraceEventKind.OPEN, 30, 11, ppid=10, path="/app/cfg.txt", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.PROC_EXIT, 40, 11, ppid=10, exit_code=0),
            _ev(TraceEventKind.EXEC, 50, 12, ppid=10, path="/usr/bin/python3"),
            _ev(TraceEventKind.OPEN, 60, 12, ppid=10, path="/app/cfg.txt", mode=AccessMode.READ),
            _ev(TraceEventKind.OPEN, 70, 12, ppid=10, path="/app/gen.py", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.PROC_EXIT, 80, 12, ppid=10, exit_code=0),
            _ev(TraceEventKind.EXEC, 90, 13, ppid=10, path="/usr/bin/python3"),
            _ev(TraceEventKind.OPEN, 100, 13, ppid=10, path="/app/gen.py", mode=AccessMode.READ),
            _ev(TraceEventKind.OPEN, 110, 13, ppid=10, path="/app/out/final.bin", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.PROC_EXIT, 120, 13, ppid=10, exit_code=0),
            _ev(TraceEventKind.CMD_END, 130, 10, ppid=1, exit_code=0),
        )
        act = rec.finish_activity(scope, events=events, workspace_root="/app", exit_code=0)
        assert act.read_handles == ()
        exact, _ = _write_row_meta(store, act.act_id, "out/final.bin")
        assert exact == 1
        snap = {r["path"]: int(r["version_id"]) for r in store.snapshot("w1")}
        assert _group_inputs_for_artifact(store, act.act_id, "out/final.bin") == {
            "cfg.txt": snap["cfg.txt"],
            "gen.py": snap["gen.py"],
        }

        _write_via_view(v1, "cfg.txt", "k=2\n")
        stale = StalenessEngine(store, "w1").analyze().stale_artifacts
        assert [a.artifact_path for a in stale] == ["out/final.bin"]
        assert {d.input_path for d in stale[0].direct_drifts} == {"cfg.txt"}
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 5. Multiple writes before read vs CPR-collapsed post-read overwrite
# ---------------------------------------------------------------------------


def test_cross_exec_multiple_writes_before_read_binds_uniquely(tmp_path: Path) -> None:
    """Two writes strictly before read with no post-read mutation uniquely resolve to final persisted version."""
    store, _ = _make_store(tmp_path, {"pf.toml": '[derived]\ninclude = ["out/*.bin"]\n'})
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=v1)

        scope = rec.begin_activity("write1 && append2 && run", ".")
        _write_via_view(v1, "cfg.txt", "a=1\nb=2\n")
        _write_via_view(v1, "out/a.bin", b"\x00AB")
        events = (
            _ev(TraceEventKind.CMD_START, 10, 10, ppid=1),
            _ev(TraceEventKind.EXEC, 20, 11, ppid=10, path="/usr/bin/cat"),
            _ev(TraceEventKind.OPEN, 30, 11, ppid=10, path="/app/cfg.txt", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.PROC_EXIT, 40, 11, ppid=10, exit_code=0),
            _ev(TraceEventKind.EXEC, 50, 12, ppid=10, path="/usr/bin/cat"),
            _ev(TraceEventKind.OPEN, 60, 12, ppid=10, path="/app/cfg.txt", mode=AccessMode.WRITE),
            _ev(TraceEventKind.PROC_EXIT, 70, 12, ppid=10, exit_code=0),
            _ev(TraceEventKind.EXEC, 80, 13, ppid=10, path="/usr/bin/awk"),
            _ev(TraceEventKind.OPEN, 90, 13, ppid=10, path="/app/cfg.txt", mode=AccessMode.READ),
            _ev(TraceEventKind.OPEN, 100, 13, ppid=10, path="/app/out/a.bin", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.PROC_EXIT, 110, 13, ppid=10, exit_code=0),
            _ev(TraceEventKind.CMD_END, 120, 10, ppid=1, exit_code=0),
        )
        act = rec.finish_activity(scope, events=events, workspace_root="/app", exit_code=0)
        exact, _ = _write_row_meta(store, act.act_id, "out/a.bin")
        assert exact == 1
        snap = {r["path"]: int(r["version_id"]) for r in store.snapshot("w1")}
        assert _group_inputs_for_artifact(store, act.act_id, "out/a.bin") == {"cfg.txt": snap["cfg.txt"]}
    finally:
        store.close()


def test_cross_exec_cpr_collapsed_post_read_overwrite_marks_incomplete_no_backfill(
    tmp_path: Path,
) -> None:
    """Overwriting `gen.py` AFTER `u2` read it (CPR-collapsed into single final version):

    - Keeps known dependency `base.txt@v1` for `out/with_base.bin`, drops `gen.py`, sets `exact_causal=0`.
    - For `out/zero_known.bin` (0 known deps + unresolved `gen.py`), sets `exact_causal=0, input_group=''`,
      `Reconciliation` returns `status='unknown'`, and unrelated `other.txt` causes 0 false positives!
    - For `out/after_v2.bin` (built AFTER the overwrite), binds uniquely to `gen.py@~1` with `exact_causal=1`!
    """
    store, _ = _make_store(
        tmp_path,
        {
            "pf.toml": '[derived]\ninclude = ["out/*.bin"]\n',
            "base.txt": "base\n",
            "other.txt": "other\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=v1)

        scope = rec.begin_activity("cat other && v1>gen && build1 && build_zero && v2>gen && build2", ".")
        _write_via_view(v1, "gen.py", "V = 1\n")
        _write_via_view(v1, "out/with_base.bin", b"\x00WB")
        _write_via_view(v1, "out/zero_known.bin", b"\x00ZK")
        _write_via_view(v1, "gen.py", "V = 2\n")  # CPR collapses V=1 and V=2 into single final version!
        _write_via_view(v1, "out/after_v2.bin", b"\x00V2")

        events = (
            _ev(TraceEventKind.CMD_START, 10, 10, ppid=1),
            # Unrelated sibling reading other.txt
            _ev(TraceEventKind.EXEC, 15, 11, ppid=10, path="/usr/bin/cat"),
            _ev(TraceEventKind.OPEN, 16, 11, ppid=10, path="/app/other.txt", mode=AccessMode.READ),
            _ev(TraceEventKind.PROC_EXIT, 18, 11, ppid=10, exit_code=0),
            # Write gen.py (V=1)
            _ev(TraceEventKind.EXEC, 20, 12, ppid=10, path="/usr/bin/cat"),
            _ev(TraceEventKind.OPEN, 25, 12, ppid=10, path="/app/gen.py", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.PROC_EXIT, 30, 12, ppid=10, exit_code=0),
            # Consumer 1: reads base.txt + gen.py (V=1), writes out/with_base.bin
            _ev(TraceEventKind.EXEC, 40, 13, ppid=10, path="/usr/bin/python3"),
            _ev(TraceEventKind.OPEN, 45, 13, ppid=10, path="/app/base.txt", mode=AccessMode.READ),
            _ev(TraceEventKind.OPEN, 50, 13, ppid=10, path="/app/gen.py", mode=AccessMode.READ),
            _ev(TraceEventKind.OPEN, 55, 13, ppid=10, path="/app/out/with_base.bin", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.PROC_EXIT, 60, 13, ppid=10, exit_code=0),
            # Consumer 2: reads ONLY gen.py (V=1), writes out/zero_known.bin
            _ev(TraceEventKind.EXEC, 65, 14, ppid=10, path="/usr/bin/python3"),
            _ev(TraceEventKind.OPEN, 70, 14, ppid=10, path="/app/gen.py", mode=AccessMode.READ),
            _ev(TraceEventKind.OPEN, 75, 14, ppid=10, path="/app/out/zero_known.bin", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.PROC_EXIT, 80, 14, ppid=10, exit_code=0),
            # Overwrite gen.py (V=2) — CPR-collapses V=1!
            _ev(TraceEventKind.EXEC, 90, 15, ppid=10, path="/usr/bin/cat"),
            _ev(TraceEventKind.OPEN, 95, 15, ppid=10, path="/app/gen.py", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.PROC_EXIT, 100, 15, ppid=10, exit_code=0),
            # Consumer 3: reads gen.py (V=2, final!), writes out/after_v2.bin
            _ev(TraceEventKind.EXEC, 110, 16, ppid=10, path="/usr/bin/python3"),
            _ev(TraceEventKind.OPEN, 115, 16, ppid=10, path="/app/gen.py", mode=AccessMode.READ),
            _ev(TraceEventKind.OPEN, 120, 16, ppid=10, path="/app/out/after_v2.bin", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.PROC_EXIT, 125, 16, ppid=10, exit_code=0),
            _ev(TraceEventKind.CMD_END, 130, 10, ppid=1, exit_code=0),
        )
        act = rec.finish_activity(scope, events=events, workspace_root="/app", exit_code=0)
        snap = {r["path"]: int(r["version_id"]) for r in store.snapshot("w1")}

        # 1) out/with_base.bin: incomplete (exact_causal=0), keeps known base.txt, does NOT backfill gen.py!
        ex_wb, gid_wb = _write_row_meta(store, act.act_id, "out/with_base.bin")
        assert ex_wb == 0
        assert gid_wb is not None and gid_wb != ""
        assert _group_inputs_for_artifact(store, act.act_id, "out/with_base.bin") == {
            "base.txt": snap["base.txt"],
        }

        # 2) out/zero_known.bin: incomplete (exact_causal=0, input_group=''), 0 rows, Reconciliation -> 'unknown'.
        ex_zk, gid_zk = _write_row_meta(store, act.act_id, "out/zero_known.bin")
        assert ex_zk == 0
        assert gid_zk == ""
        assert _group_inputs_for_artifact(store, act.act_id, "out/zero_known.bin") == {}
        with store.read_transaction():
            head_pub = int(store.db.execute("SELECT MAX(id) FROM publications").fetchone()[0])
            reconciler = Reconciliation(store, "w1", head_pub)
            prov = reconciler.producer_provenance(reconciler.local("out/zero_known.bin"), session_hint="w1")
        assert prov["freshness"]["status"] == "unknown"
        assert prov["freshness"]["total_inputs"] == 0

        # 3) out/after_v2.bin: exact (exact_causal=1), bound cleanly to gen.py@~1!
        ex_v2, gid_v2 = _write_row_meta(store, act.act_id, "out/after_v2.bin")
        assert ex_v2 == 1
        assert gid_v2 is not None and gid_v2 != ""
        assert _group_inputs_for_artifact(store, act.act_id, "out/after_v2.bin") == {
            "gen.py": snap["gen.py"],
        }

        # Editing unrelated `other.txt` MUST produce 0 false positives on ANY artifact!
        _write_via_view(v1, "other.txt", "other-v2\n")
        assert StalenessEngine(store, "w1").analyze().stale_artifacts == ()

        # Editing known dep `base.txt` MUST still mark `out/with_base.bin` stale!
        _write_via_view(v1, "base.txt", "base-v2\n")
        assert [a.artifact_path for a in StalenessEngine(store, "w1").analyze().stale_artifacts] == [
            "out/with_base.bin"
        ]
    finally:
        store.close()


def test_cross_exec_preexisting_overwritten_before_and_after_read_cpr_collapsed(tmp_path: Path) -> None:
    """Pre-existing `gen.py@v1` overwritten to V2, read by `u2`, overwritten to V3 (CPR-collapsed):
    MUST NOT bind `out/a.bin` to stale `@v1` OR final `@~1`; marks incomplete (`exact_causal=0`).
    """
    store, _ = _make_store(
        tmp_path,
        {
            "pf.toml": '[derived]\ninclude = ["out/*.bin"]\n',
            "gen.py": "V = 1\n",
            "base.txt": "base\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=v1)

        scope = rec.begin_activity("v2>gen && build && v3>gen", ".")
        _write_via_view(v1, "gen.py", "V = 2\n")
        _write_via_view(v1, "out/a.bin", b"\x00A")
        _write_via_view(v1, "gen.py", "V = 3\n")
        events = (
            _ev(TraceEventKind.CMD_START, 10, 10, ppid=1),
            _ev(TraceEventKind.EXEC, 20, 11, ppid=10, path="/usr/bin/cat"),
            _ev(TraceEventKind.OPEN, 25, 11, ppid=10, path="/app/gen.py", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.PROC_EXIT, 30, 11, ppid=10, exit_code=0),
            _ev(TraceEventKind.EXEC, 40, 12, ppid=10, path="/usr/bin/python3"),
            _ev(TraceEventKind.OPEN, 45, 12, ppid=10, path="/app/base.txt", mode=AccessMode.READ),
            _ev(TraceEventKind.OPEN, 50, 12, ppid=10, path="/app/gen.py", mode=AccessMode.READ),
            _ev(TraceEventKind.OPEN, 55, 12, ppid=10, path="/app/out/a.bin", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.PROC_EXIT, 60, 12, ppid=10, exit_code=0),
            _ev(TraceEventKind.EXEC, 70, 13, ppid=10, path="/usr/bin/cat"),
            _ev(TraceEventKind.OPEN, 75, 13, ppid=10, path="/app/gen.py", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.PROC_EXIT, 80, 13, ppid=10, exit_code=0),
            _ev(TraceEventKind.CMD_END, 90, 10, ppid=1, exit_code=0),
        )
        act = rec.finish_activity(scope, events=events, workspace_root="/app", exit_code=0)
        snap = {r["path"]: int(r["version_id"]) for r in store.snapshot("w1")}
        ex, _ = _write_row_meta(store, act.act_id, "out/a.bin")
        assert ex == 0
        # Keeps known base.txt, drops unresolvable gen.py (neither @v1 nor @~1!).
        assert _group_inputs_for_artifact(store, act.act_id, "out/a.bin") == {"base.txt": snap["base.txt"]}
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 6. Mid-command flush enables unique intermediate version binding
# ---------------------------------------------------------------------------


def test_cross_exec_mid_command_flush_binds_intermediate_version_uniquely(tmp_path: Path) -> None:
    """When `pf publish` flushes `gen.py@v1` mid-command before a later edit, `out/a.bin` binds uniquely to `@v1`."""
    store, _ = _make_store(tmp_path, {"pf.toml": '[derived]\ninclude = ["out/*.bin"]\n'})
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=v1)

        scope = rec.begin_activity("cat > gen.py && python3 gen.py && pf publish && echo '# v2' >> gen.py", ".")
        t0 = time.time_ns()
        _write_via_view(v1, "gen.py", "V = 1\n")
        t1 = time.time_ns()
        time.sleep(0.002)
        t2 = time.time_ns()
        _write_via_view(v1, "out/a.bin", b"\x00V1")
        t3 = time.time_ns()
        assert publish(store, "w1", "mid-publish", boundary=v1).state == "published"
        time.sleep(0.002)
        t4 = time.time_ns()
        _write_via_view(v1, "gen.py", "V = 2\n")
        t5 = time.time_ns()

        events = (
            _ev(TraceEventKind.CMD_START, t0 - 200, 10, ppid=1),
            _ev(TraceEventKind.EXEC, t0 - 100, 11, ppid=10, path="/usr/bin/cat"),
            _ev(TraceEventKind.OPEN, t0, 11, ppid=10, path="/app/gen.py", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.PROC_EXIT, t1 + 50, 11, ppid=10, exit_code=0),
            _ev(TraceEventKind.EXEC, t2 - 100, 12, ppid=10, path="/usr/bin/python3"),
            _ev(TraceEventKind.OPEN, t2, 12, ppid=10, path="/app/gen.py", mode=AccessMode.READ),
            _ev(TraceEventKind.OPEN, t2 + 50, 12, ppid=10, path="/app/out/a.bin", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.PROC_EXIT, t3 + 50, 12, ppid=10, exit_code=0),
            _ev(TraceEventKind.EXEC, t4 - 100, 13, ppid=10, path="/usr/bin/cat"),
            _ev(TraceEventKind.OPEN, t4, 13, ppid=10, path="/app/gen.py", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.PROC_EXIT, t5 + 50, 13, ppid=10, exit_code=0),
            _ev(TraceEventKind.CMD_END, t5 + 100, 10, ppid=1, exit_code=0),
        )
        act = rec.finish_activity(scope, events=events, workspace_root="/app", exit_code=0)

        ex, _ = _write_row_meta(store, act.act_id, "out/a.bin")
        assert ex == 1
        gen_v1_id = int(store.versions_for_path("gen.py")[0]["id"])
        assert _group_inputs_for_artifact(store, act.act_id, "out/a.bin") == {"gen.py": gen_v1_id}

        # Since gen.py moved to @~2 after the mid-command publish, out/a.bin@v1 MUST immediately report stale!
        stale = StalenessEngine(store, "w1").analyze().stale_artifacts
        assert len(stale) == 1
        assert stale[0].artifact_path == "out/a.bin"
        assert stale[0].direct_drifts[0].format_short() == "from gen.py@v1, now @~2"
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 7. Renamed or deleted after read -> marks incomplete
# ---------------------------------------------------------------------------


def test_cross_exec_renamed_or_deleted_after_read_marks_incomplete(tmp_path: Path) -> None:
    """Renaming a brand-new input away or deleting a modified pre-existing input after read marks incomplete."""
    store, _ = _make_store(
        tmp_path,
        {
            "pf.toml": '[derived]\ninclude = ["out/*.bin"]\n',
            "base.txt": "base\n",
            "old_cfg.txt": "orig\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=v1)

        # Case A: Brand-new cfg.txt written, read by u2, then renamed to surviving cfg_saved.txt.
        s1 = rec.begin_activity("write cfg && build && mv cfg cfg_saved", ".")
        _write_via_view(v1, "cfg.txt", "k=1\n")
        _write_via_view(v1, "out/a.bin", b"\x00A")
        v1.rename("cfg.txt", "cfg_saved.txt", pid=os.getpid())
        ev1 = (
            _ev(TraceEventKind.CMD_START, 10, 10, ppid=1),
            _ev(TraceEventKind.EXEC, 20, 11, ppid=10, path="/usr/bin/cat"),
            _ev(TraceEventKind.OPEN, 25, 11, ppid=10, path="/app/cfg.txt", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.PROC_EXIT, 30, 11, ppid=10, exit_code=0),
            _ev(TraceEventKind.EXEC, 40, 12, ppid=10, path="/usr/bin/awk"),
            _ev(TraceEventKind.OPEN, 45, 12, ppid=10, path="/app/base.txt", mode=AccessMode.READ),
            _ev(TraceEventKind.OPEN, 50, 12, ppid=10, path="/app/cfg.txt", mode=AccessMode.READ),
            _ev(TraceEventKind.OPEN, 55, 12, ppid=10, path="/app/out/a.bin", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.PROC_EXIT, 60, 12, ppid=10, exit_code=0),
            _ev(TraceEventKind.EXEC, 70, 13, ppid=10, path="/usr/bin/mv"),
            _ev(TraceEventKind.RENAME, 75, 13, ppid=10, path="/app/cfg.txt", dst_path="/app/cfg_saved.txt"),
            _ev(TraceEventKind.PROC_EXIT, 80, 13, ppid=10, exit_code=0),
            _ev(TraceEventKind.CMD_END, 90, 10, ppid=1, exit_code=0),
        )
        a1 = rec.finish_activity(s1, events=ev1, workspace_root="/app", exit_code=0)
        snap = {r["path"]: int(r["version_id"]) for r in store.snapshot("w1")}
        ex1, _ = _write_row_meta(store, a1.act_id, "out/a.bin")
        assert ex1 == 0
        assert _group_inputs_for_artifact(store, a1.act_id, "out/a.bin") == {"base.txt": snap["base.txt"]}

        # Case B: Pre-existing old_cfg.txt modified, read by u2, then unlinked.
        s2 = rec.begin_activity("edit old_cfg && build && rm old_cfg", ".")
        _write_via_view(v1, "old_cfg.txt", "mod\n")
        _write_via_view(v1, "out/b.bin", b"\x00B")
        v1.unlink("old_cfg.txt", pid=os.getpid())
        ev2 = (
            _ev(TraceEventKind.CMD_START, 10, 20, ppid=1),
            _ev(TraceEventKind.EXEC, 20, 21, ppid=20, path="/usr/bin/cat"),
            _ev(TraceEventKind.OPEN, 25, 21, ppid=20, path="/app/old_cfg.txt", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.PROC_EXIT, 30, 21, ppid=20, exit_code=0),
            _ev(TraceEventKind.EXEC, 40, 22, ppid=20, path="/usr/bin/awk"),
            _ev(TraceEventKind.OPEN, 45, 22, ppid=20, path="/app/base.txt", mode=AccessMode.READ),
            _ev(TraceEventKind.OPEN, 50, 22, ppid=20, path="/app/old_cfg.txt", mode=AccessMode.READ),
            _ev(TraceEventKind.OPEN, 55, 22, ppid=20, path="/app/out/b.bin", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.PROC_EXIT, 60, 22, ppid=20, exit_code=0),
            _ev(TraceEventKind.EXEC, 70, 23, ppid=20, path="/usr/bin/rm"),
            _ev(TraceEventKind.UNLINK, 75, 23, ppid=20, path="/app/old_cfg.txt"),
            _ev(TraceEventKind.PROC_EXIT, 80, 23, ppid=20, exit_code=0),
            _ev(TraceEventKind.CMD_END, 90, 20, ppid=1, exit_code=0),
        )
        a2 = rec.finish_activity(s2, events=ev2, workspace_root="/app", exit_code=0)
        ex2, _ = _write_row_meta(store, a2.act_id, "out/b.bin")
        assert ex2 == 0
        assert _group_inputs_for_artifact(store, a2.act_id, "out/b.bin") == {"base.txt": snap["base.txt"]}
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 8. Counterexamples (0 false positives)
# ---------------------------------------------------------------------------


def test_cross_exec_counterexamples_zero_false_positives(tmp_path: Path) -> None:
    """Verify all 7 counterexamples produce ZERO false dependencies."""
    store, _ = _make_store(
        tmp_path,
        {
            "pf.toml": '[derived]\ninclude = ["out/*.bin"]\n[scratch]\nignore = ["scratch/*"]\n',
            "base.txt": "base\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=v1)

        # (a) Same exec unit writes & reads self_cfg.txt and writes out/same_unit.bin (Condition b)
        # (b) Same-file self-loop: writes out/loop.bin and reads it back
        # (c) Pure temp file: u1 writes work.tmp, u2 reads base.txt + work.tmp -> out/from_tmp.bin, u3 unlinks work.tmp
        # (d) Tier 3 scratch: u1 writes scratch/tmp.dat, u2 reads scratch/tmp.dat -> out/from_scratch.bin
        # (e) Unrelated sibling: u1 writes sibling.txt, u2 writes out/unrel.bin, u3 reads sibling.txt
        # (f) Verification read AFTER artifact generation: u1 writes late.txt, u2 writes out/early.bin then u3 reads late.txt
        # (g) Concurrent unfinished write: u_race opens race.txt at t=100, u_cons reads at t=150, writes out/race.bin at t=180, u_race exits at t=250
        scope = rec.begin_activity("counterexamples", ".")
        _write_via_view(v1, "self_cfg.txt", "self\n")
        _write_via_view(v1, "out/same_unit.bin", b"\x00SU")
        _write_via_view(v1, "out/loop.bin", b"\x00LP")
        _write_via_view(v1, "work.tmp", "temp\n")
        _write_via_view(v1, "out/from_tmp.bin", b"\x00FT")
        v1.unlink("work.tmp", pid=os.getpid())
        _write_via_view(v1, "scratch/tmp.dat", "scr\n")
        _write_via_view(v1, "out/from_scratch.bin", b"\x00FS")
        _write_via_view(v1, "sibling.txt", "sib\n")
        _write_via_view(v1, "out/unrel.bin", b"\x00UR")
        _write_via_view(v1, "late.txt", "late\n")
        _write_via_view(v1, "out/early.bin", b"\x00ER")
        _write_via_view(v1, "race.txt", "race\n")
        _write_via_view(v1, "out/race.bin", b"\x00RC")

        events = (
            _ev(TraceEventKind.CMD_START, 10, 10, ppid=1),
            # (a) & (b): pid 11 writes self_cfg.txt, reads self_cfg.txt, writes out/same_unit.bin & out/loop.bin, reads out/loop.bin
            _ev(TraceEventKind.EXEC, 20, 11, ppid=10, path="/usr/bin/python3"),
            _ev(TraceEventKind.OPEN, 21, 11, ppid=10, path="/app/self_cfg.txt", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.OPEN, 22, 11, ppid=10, path="/app/self_cfg.txt", mode=AccessMode.READ),
            _ev(TraceEventKind.OPEN, 23, 11, ppid=10, path="/app/out/same_unit.bin", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.OPEN, 24, 11, ppid=10, path="/app/out/loop.bin", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.OPEN, 25, 11, ppid=10, path="/app/out/loop.bin", mode=AccessMode.READ),
            _ev(TraceEventKind.PROC_EXIT, 29, 11, ppid=10, exit_code=0),
            # (c): pid 12 writes work.tmp (from base.txt), pid 13 reads work.tmp -> out/from_tmp.bin, pid 14 unlinks work.tmp
            _ev(TraceEventKind.EXEC, 30, 12, ppid=10, path="/usr/bin/cat"),
            _ev(TraceEventKind.OPEN, 31, 12, ppid=10, path="/app/base.txt", mode=AccessMode.READ),
            _ev(TraceEventKind.OPEN, 32, 12, ppid=10, path="/app/work.tmp", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.PROC_EXIT, 34, 12, ppid=10, exit_code=0),
            _ev(TraceEventKind.EXEC, 35, 13, ppid=10, path="/usr/bin/awk"),
            _ev(TraceEventKind.OPEN, 36, 13, ppid=10, path="/app/work.tmp", mode=AccessMode.READ),
            _ev(TraceEventKind.OPEN, 37, 13, ppid=10, path="/app/out/from_tmp.bin", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.PROC_EXIT, 39, 13, ppid=10, exit_code=0),
            _ev(TraceEventKind.EXEC, 40, 14, ppid=10, path="/usr/bin/rm"),
            _ev(TraceEventKind.UNLINK, 41, 14, ppid=10, path="/app/work.tmp"),
            _ev(TraceEventKind.PROC_EXIT, 42, 14, ppid=10, exit_code=0),
            # (d): pid 15 writes scratch/tmp.dat, pid 16 reads scratch/tmp.dat -> out/from_scratch.bin
            _ev(TraceEventKind.EXEC, 50, 15, ppid=10, path="/usr/bin/cat"),
            _ev(TraceEventKind.OPEN, 51, 15, ppid=10, path="/app/scratch/tmp.dat", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.PROC_EXIT, 53, 15, ppid=10, exit_code=0),
            _ev(TraceEventKind.EXEC, 55, 16, ppid=10, path="/usr/bin/awk"),
            _ev(TraceEventKind.OPEN, 56, 16, ppid=10, path="/app/scratch/tmp.dat", mode=AccessMode.READ),
            _ev(TraceEventKind.OPEN, 57, 16, ppid=10, path="/app/out/from_scratch.bin", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.PROC_EXIT, 59, 16, ppid=10, exit_code=0),
            # (e): pid 17 writes sibling.txt, pid 18 writes out/unrel.bin (no read), pid 19 reads sibling.txt
            _ev(TraceEventKind.EXEC, 60, 17, ppid=10, path="/usr/bin/cat"),
            _ev(TraceEventKind.OPEN, 61, 17, ppid=10, path="/app/sibling.txt", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.PROC_EXIT, 62, 17, ppid=10, exit_code=0),
            _ev(TraceEventKind.EXEC, 63, 18, ppid=10, path="/usr/bin/python3"),
            _ev(TraceEventKind.OPEN, 64, 18, ppid=10, path="/app/out/unrel.bin", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.PROC_EXIT, 65, 18, ppid=10, exit_code=0),
            _ev(TraceEventKind.EXEC, 66, 19, ppid=10, path="/usr/bin/cat"),
            _ev(TraceEventKind.OPEN, 67, 19, ppid=10, path="/app/sibling.txt", mode=AccessMode.READ),
            _ev(TraceEventKind.PROC_EXIT, 68, 19, ppid=10, exit_code=0),
            # (f): pid 20 writes out/early.bin (renamed at t=75 -> done at 75), then pid 21 writes late.txt & pid 22 verifies
            _ev(TraceEventKind.EXEC, 70, 20, ppid=10, path="/usr/bin/python3"),
            _ev(TraceEventKind.OPEN, 71, 20, ppid=10, path="/app/out/early.bin.tmp", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.RENAME, 75, 20, ppid=10, path="/app/out/early.bin.tmp", dst_path="/app/out/early.bin"),
            _ev(TraceEventKind.PROC_EXIT, 76, 20, ppid=10, exit_code=0),
            _ev(TraceEventKind.EXEC, 77, 21, ppid=10, path="/usr/bin/cat"),
            _ev(TraceEventKind.OPEN, 78, 21, ppid=10, path="/app/late.txt", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.PROC_EXIT, 79, 21, ppid=10, exit_code=0),
            _ev(TraceEventKind.EXEC, 80, 22, ppid=10, path="/usr/bin/cat"),
            _ev(TraceEventKind.OPEN, 81, 22, ppid=10, path="/app/late.txt", mode=AccessMode.READ),
            _ev(TraceEventKind.OPEN, 82, 22, ppid=10, path="/app/out/early.bin", mode=AccessMode.READ),
            _ev(TraceEventKind.PROC_EXIT, 83, 22, ppid=10, exit_code=0),
            # (g): concurrent unfinished write (pid 23 writes race.txt from t=100..250 while pid 24 reads at t=150!)
            _ev(TraceEventKind.EXEC, 100, 23, ppid=10, path="/usr/bin/python3"),
            _ev(TraceEventKind.OPEN, 105, 23, ppid=10, path="/app/race.txt", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.EXEC, 140, 24, ppid=10, path="/usr/bin/awk"),
            _ev(TraceEventKind.OPEN, 150, 24, ppid=10, path="/app/race.txt", mode=AccessMode.READ),
            _ev(TraceEventKind.OPEN, 180, 24, ppid=10, path="/app/out/race.bin", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.PROC_EXIT, 190, 24, ppid=10, exit_code=0),
            _ev(TraceEventKind.PROC_EXIT, 250, 23, ppid=10, exit_code=0),
            _ev(TraceEventKind.CMD_END, 260, 10, ppid=1, exit_code=0),
        )
        act = rec.finish_activity(scope, events=events, workspace_root="/app", exit_code=0)
        snap = {r["path"]: int(r["version_id"]) for r in store.snapshot("w1")}

        # (a) Same unit: no self_cfg.txt edge!
        assert _write_row_meta(store, act.act_id, "out/same_unit.bin") == (1, None)
        # (b) Same-file self-loop: no loop.bin edge!
        assert _write_row_meta(store, act.act_id, "out/loop.bin") == (1, None)
        # (c) Pure temp file: work.tmp excluded (LogGC Rule 1), transitive base.txt preserved, exact_causal=1!
        ex_ft, _ = _write_row_meta(store, act.act_id, "out/from_tmp.bin")
        assert ex_ft == 1
        assert _group_inputs_for_artifact(store, act.act_id, "out/from_tmp.bin") == {"base.txt": snap["base.txt"]}
        # (d) Tier 3 scratch: excluded, exact_causal=1!
        assert _write_row_meta(store, act.act_id, "out/from_scratch.bin") == (1, None)
        # (e) Unrelated sibling: no sibling.txt edge!
        assert _write_row_meta(store, act.act_id, "out/unrel.bin") == (1, None)
        # (f) Post-generation verification read: no late.txt edge!
        assert _write_row_meta(store, act.act_id, "out/early.bin") == (1, None)
        # (g) Concurrent unfinished write: race.txt NOT bound, marked incomplete (exact_causal=0, input_group='')!
        assert _write_row_meta(store, act.act_id, "out/race.bin") == (0, "")

        # Editing self_cfg.txt, sibling.txt, late.txt, race.txt MUST produce 0 false stale artifacts!
        for p in ("self_cfg.txt", "sibling.txt", "late.txt", "race.txt"):
            _write_via_view(v1, p, "edited\n")
        assert StalenessEngine(store, "w1").analyze().stale_artifacts == ()
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 9. Input group deduplication for multi-output workloads
# ---------------------------------------------------------------------------


def test_cross_exec_multi_output_shares_single_input_group(tmp_path: Path) -> None:
    """30 outputs produced by u2 reading 20 pre-existing inputs + 1 generated `gen.py` share ONE group."""
    n_inputs = 20
    n_outputs = 30
    files: dict[str, bytes | str] = {
        "pf.toml": '[derived]\ninclude = ["out/*.bin"]\n',
        **{f"src/in_{i:02d}.txt": f"v1-{i}\n" for i in range(n_inputs)},
    }
    store, _ = _make_store(tmp_path, files)
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=v1)

        scope = rec.begin_activity("cat > gen.py && python3 gen.py", ".")
        _write_via_view(v1, "gen.py", "# multi-out\n")
        for j in range(n_outputs):
            _write_via_view(v1, f"out/art_{j:02d}.bin", f"\x00ART-{j}".encode())

        events: list[TraceEventFrame] = [
            _ev(TraceEventKind.CMD_START, 10, 10, ppid=1),
            _ev(TraceEventKind.EXEC, 20, 11, ppid=10, path="/usr/bin/cat"),
            _ev(TraceEventKind.OPEN, 30, 11, ppid=10, path="/app/gen.py", mode=AccessMode.TRUNCATE),
            _ev(TraceEventKind.PROC_EXIT, 40, 11, ppid=10, exit_code=0),
            _ev(TraceEventKind.EXEC, 50, 12, ppid=10, path="/usr/bin/python3"),
            _ev(TraceEventKind.OPEN, 60, 12, ppid=10, path="/app/gen.py", mode=AccessMode.READ),
        ]
        for i in range(n_inputs):
            events.append(_ev(TraceEventKind.OPEN, 70 + i, 12, ppid=10, path=f"/app/src/in_{i:02d}.txt", mode=AccessMode.READ))
        for j in range(n_outputs):
            events.append(_ev(TraceEventKind.OPEN, 200 + j, 12, ppid=10, path=f"/app/out/art_{j:02d}.bin", mode=AccessMode.TRUNCATE))
        events.extend([
            _ev(TraceEventKind.PROC_EXIT, 300, 12, ppid=10, exit_code=0),
            _ev(TraceEventKind.CMD_END, 310, 10, ppid=1, exit_code=0),
        ])

        act = rec.finish_activity(scope, events=events, workspace_root="/app", exit_code=0)
        assert len(act.reads) == n_inputs  # gen.py excluded from pf_activity_reads!

        distinct_groups = {
            str(r["input_group"])
            for r in store.db.execute(
                "SELECT DISTINCT input_group FROM pf_activity_writes WHERE act_id = ? AND path LIKE 'out/%'",
                (act.act_id,),
            ).fetchall()
        }
        assert len(distinct_groups) == 1
        group_rows = store.db.execute(
            "SELECT COUNT(*) FROM pf_artifact_input_groups WHERE act_id = ?",
            (act.act_id,),
        ).fetchone()[0]
        assert group_rows == n_inputs + 1  # 1 shared group, NOT 30 * 21!

        # Editing gen.py marks all 30 artifacts stale!
        _write_via_view(v1, "gen.py", "# multi-out v2\n")
        stale = StalenessEngine(store, "w1").analyze().stale_artifacts
        assert len(stale) == n_outputs
        assert all(a.direct_drifts[0].input_path == "gen.py" for a in stale)
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 10. Real-Stack Repro Group 1: Python generator in one shell vs two-tool-call
#     (Real libfuse3 + pf-trace + static C11 `pf` CLI)
# ---------------------------------------------------------------------------


def test_real_stack_group1_python_generator_single_shell_vs_two_tool_calls(
    fuse_workdir: Path,
) -> None:
    """Group 1 real-stack: single shell writes & executes `gen.py` over real FUSE + `pf-trace` + C11 `pf` CLI,
    compared side-by-side against equivalent two-tool-call flow.
    """
    pf_trace_bin, pf_cli_bin = _ensure_native_bins()

    def _run_scenario(name: str, *, single_shell: bool) -> dict[str, object]:
        case_dir = fuse_workdir / name
        seed = case_dir / "seed"
        seed.mkdir(parents=True)
        (seed / "pf.toml").write_text('[derived]\ninclude = ["out/*.bin"]\n', encoding="utf-8")
        (seed / "data.txt").write_text("seed-payload\n", encoding="utf-8")
        (seed / "unrelated.txt").write_text("noise\n", encoding="utf-8")

        db_path = case_dir / "pf-state" / "store.sqlite3"
        with Store.initialize(db_path, seed, origin=f"p1-group1-{name}") as init_store:
            init_store.dispatch("w1", worker_id="w1")

        mnt = case_dir / "mnt"
        trace_dir = case_dir / "traces"
        trace_dir.mkdir()

        py_exe = sys.executable
        gen_body = (
            "from pathlib import Path\n"
            "Path('out').mkdir(exist_ok=True)\n"
            "raw = Path('data.txt').read_bytes()\n"
            "Path('out/bundle.bin').write_bytes(b'HDR1:' + raw)\n"
        )

        with tempfile.TemporaryDirectory(prefix="pf-g1-", dir="/tmp") as sock_tmp:
            ctl_sock = Path(sock_tmp) / "ctl.sock"
            rpc_sock = Path(sock_tmp) / "pf.sock"
            with MountedSession(db_path, "w1", mnt, control_sock=ctl_sock, allow_other=False) as mounted, Store(db_path) as store:
                runner = ValidationRunner(store, "w1", mnt, boundary=mounted, trace_bin=pf_trace_bin)
                dispatcher = PfCommandDispatcher(runner)
                with PfRpcServer(rpc_sock, dispatcher):
                    if single_shell:
                        shell_cmd = (
                            f"cat <<'EOF' > gen.py\n{gen_body}EOF\n"
                            f"{py_exe} gen.py\n"
                            "cat unrelated.txt > /dev/null\n"
                        )
                        scope = runner.recorder.begin_activity(shell_cmd, ".")
                        traced = run_observed_command(
                            ["/bin/sh", "-c", shell_cmd],
                            host_trace_path=trace_dir / "single.jsonl",
                            trace_bin=pf_trace_bin,
                            cwd=mnt,
                            workspace_root=mnt,
                            budget=TimeoutBudget(command_timeout_sec=20.0),
                        )
                        assert traced.returncode == 0, traced.stderr.decode("utf-8", "replace")
                        act = runner.recorder.finish_activity(
                            scope,
                            observation=traced.observation,
                            events=traced.events,
                            stdio_frames=traced.stdio_frames,
                            exit_code=traced.returncode,
                            workspace_root=mnt,
                        )
                        gen_act_id = act.act_id
                    else:
                        cmd_a = f"cat <<'EOF' > gen.py\n{gen_body}EOF\n"
                        s_a = runner.recorder.begin_activity(cmd_a, ".")
                        tr_a = run_observed_command(
                            ["/bin/sh", "-c", cmd_a],
                            host_trace_path=trace_dir / "step1.jsonl",
                            trace_bin=pf_trace_bin,
                            cwd=mnt,
                            workspace_root=mnt,
                            budget=TimeoutBudget(command_timeout_sec=20.0),
                        )
                        assert tr_a.returncode == 0
                        runner.recorder.finish_activity(
                            s_a, observation=tr_a.observation, events=tr_a.events, exit_code=0, workspace_root=mnt
                        )

                        cmd_b = f"{py_exe} gen.py && cat unrelated.txt > /dev/null"
                        s_b = runner.recorder.begin_activity(cmd_b, ".")
                        tr_b = run_observed_command(
                            ["/bin/sh", "-c", cmd_b],
                            host_trace_path=trace_dir / "step2.jsonl",
                            trace_bin=pf_trace_bin,
                            cwd=mnt,
                            workspace_root=mnt,
                            budget=TimeoutBudget(command_timeout_sec=20.0),
                        )
                        assert tr_b.returncode == 0
                        act = runner.recorder.finish_activity(
                            s_b, observation=tr_b.observation, events=tr_b.events, exit_code=0, workspace_root=mnt
                        )
                        gen_act_id = act.act_id

                    # Check DB rows & real C11 `pf status` before editing gen.py.
                    exact, gid = _write_row_meta(store, gen_act_id, "out/bundle.bin")
                    group_inputs = _group_inputs_for_artifact(store, gen_act_id, "out/bundle.bin")
                    st_before = _run_pf_cli(pf_cli_bin, rpc_sock, ["status"], cwd=mnt).stdout.decode()
                    assert "STALE ARTIFACTS: none" in st_before

                    # Counterexample: editing unrelated.txt MUST NOT stale out/bundle.bin!
                    (mnt / "unrelated.txt").write_text("noise-edited\n", encoding="utf-8")
                    st_unrel = _run_pf_cli(pf_cli_bin, rpc_sock, ["status"], cwd=mnt).stdout.decode()
                    assert "STALE ARTIFACTS: none" in st_unrel

                    # Modify gen.py -> old artifact MUST report drift via real C11 `pf status` & `pf impact`!
                    (mnt / "gen.py").write_text(gen_body.replace("HDR1:", "HDR2:"), encoding="utf-8")
                    st_after = _run_pf_cli(pf_cli_bin, rpc_sock, ["status"], cwd=mnt).stdout.decode()
                    imp_after = _run_pf_cli(pf_cli_bin, rpc_sock, ["impact", "gen.py"], cwd=mnt).stdout.decode()
                    assert "STALE ARTIFACTS: out/bundle.bin@~1 (from gen.py@~1, now @~2)" in st_after
                    assert "STALE ARTIFACTS: out/bundle.bin@~1 (from gen.py@~1, now @~2)" in imp_after

                    # Rebuild -> clears staleness!
                    s_reb = runner.recorder.begin_activity(f"{py_exe} gen.py", ".")
                    tr_reb = run_observed_command(
                        [py_exe, "gen.py"],
                        host_trace_path=trace_dir / "rebuild.jsonl",
                        trace_bin=pf_trace_bin,
                        cwd=mnt,
                        workspace_root=mnt,
                        budget=TimeoutBudget(command_timeout_sec=20.0),
                    )
                    assert tr_reb.returncode == 0
                    runner.recorder.finish_activity(
                        s_reb, observation=tr_reb.observation, events=tr_reb.events, exit_code=0, workspace_root=mnt
                    )
                    st_rebuilt = _run_pf_cli(pf_cli_bin, rpc_sock, ["status"], cwd=mnt).stdout.decode()
                    assert "STALE ARTIFACTS: none" in st_rebuilt

                    return {
                        "exact": exact,
                        "gid": gid,
                        "input_paths": sorted(group_inputs),
                        "activity_reads": sorted(r.path for r in act.reads),
                        "st_after": st_after,
                    }

    single = _run_scenario("single_shell", single_shell=True)
    two_step = _run_scenario("two_calls", single_shell=False)

    assert single["exact"] == 1 and two_step["exact"] == 1
    assert single["input_paths"] == ["data.txt", "gen.py"]
    assert two_step["input_paths"] == ["data.txt", "gen.py"]
    # Key distinction: single-shell excludes same-command created `gen.py` from `pf_activity_reads`!
    assert "gen.py" not in single["activity_reads"]
    assert "gen.py" in two_step["activity_reads"]


# ---------------------------------------------------------------------------
# 11. Real-Stack Repro Group 2: No-Python BusyBox Docker container
#     (shell creates config -> awk produces artifact, vs two-tool-call flow)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _docker_image_available(BUSYBOX_DOCKER_IMAGE), reason="BusyBox Docker image unavailable")
def test_real_stack_group2_no_python_busybox_docker_shell_config_awk_vs_two_tool_calls(
    fuse_workdir: Path,
) -> None:
    """Group 2 real-stack: non-Python BusyBox Docker container creates config via shell builtin,
    consumes it with `awk` to produce persistent artifact; compares single-shell vs two-tool-call flow
    with real static C11 `pf-trace` and `pf` CLI inside the container.
    """
    pf_trace_bin, pf_cli_bin = _ensure_native_bins()

    def _run_docker_scenario(name: str, *, single_shell: bool) -> dict[str, object]:
        case_dir = fuse_workdir / name
        seed = case_dir / "seed"
        seed.mkdir(parents=True)
        (seed / "pf.toml").write_text('[derived]\ninclude = ["out/*.dat"]\n', encoding="utf-8")
        (seed / "unrelated.txt").write_text("idle\n", encoding="utf-8")
        (seed / "out").mkdir()
        (seed / "out" / ".keep").write_text("", encoding="utf-8")

        db_path = case_dir / "pf-state" / "store.sqlite3"
        with Store.initialize(db_path, seed, origin=f"p1-group2-{name}") as init_store:
            init_store.dispatch("w1", worker_id="w1")

        mnt = case_dir / "mnt"
        trace_dir = case_dir / "pf-trace"
        trace_dir.mkdir()
        os.chmod(case_dir, 0o755)
        os.chmod(trace_dir, 0o777)

        user_spec = f"{os.getuid()}:{os.getgid()}"
        with tempfile.TemporaryDirectory(prefix="pf-g2-", dir="/tmp") as sock_tmp:
            sock_root = Path(sock_tmp)
            os.chmod(sock_root, 0o755)
            ctl_sock = sock_root / "ctl.sock"
            rpc_dir = sock_root / "rpc"
            rpc_dir.mkdir()
            os.chmod(rpc_dir, 0o777)
            rpc_sock = rpc_dir / "pf.sock"

            docker_prefix = [
                "docker",
                "run",
                "--rm",
                "--user",
                user_spec,
                "-v",
                f"{pf_trace_bin}:{CONTAINER_TRACE_BIN}:ro",
                "-v",
                f"{pf_cli_bin}:{CONTAINER_PF_BIN}:ro",
                "-v",
                f"{trace_dir}:{PF_TRACE_DIR}",
                "-v",
                f"{rpc_dir}:/run/pf-rpc",
                "-v",
                f"{mnt}:/work",
                "-w",
                "/work",
                "-e",
                f"{PF_RPC_SOCK_ENV}=/run/pf-rpc/pf.sock",
                BUSYBOX_DOCKER_IMAGE,
            ]

            with MountedSession(db_path, "w1", mnt, control_sock=ctl_sock, allow_other=True) as mounted, Store(db_path) as store:
                # Verify container genuinely has ZERO python runtime.
                no_py = subprocess.run(
                    [*docker_prefix, "/bin/sh", "-c", "command -v python3 || command -v python"],
                    capture_output=True,
                    check=False,
                )
                assert no_py.returncode != 0

                runner = ValidationRunner(store, "w1", mnt, boundary=mounted, trace_bin=pf_trace_bin)
                dispatcher = PfCommandDispatcher(runner)
                with PfRpcServer(rpc_sock, dispatcher):
                    if single_shell:
                        cmd = "printf 'item 10\\nitem 25\\n' > cfg.txt && awk '{s+=$2} END {print s}' cfg.txt > out/sum.dat && cat unrelated.txt > /dev/null"
                        scope = runner.recorder.begin_activity(cmd, ".")
                        tr = run_observed_command(
                            ["/bin/sh", "-c", cmd],
                            host_trace_path=trace_dir / "single.jsonl",
                            container_trace_path=f"{PF_TRACE_DIR}/single.jsonl",
                            trace_bin=CONTAINER_TRACE_BIN,
                            exec_prefix=docker_prefix,
                            workspace_root="/work",
                            budget=TimeoutBudget(command_timeout_sec=20.0),
                        )
                        assert tr.returncode == 0, tr.stderr.decode("utf-8", "replace")
                        act = runner.recorder.finish_activity(
                            scope,
                            observation=tr.observation,
                            events=tr.events,
                            stdio_frames=tr.stdio_frames,
                            exit_code=tr.returncode,
                            workspace_root="/work",
                        )
                        art_act_id = act.act_id
                    else:
                        cmd1 = "printf 'item 10\\nitem 25\\n' > cfg.txt"
                        s1 = runner.recorder.begin_activity(cmd1, ".")
                        tr1 = run_observed_command(
                            ["/bin/sh", "-c", cmd1],
                            host_trace_path=trace_dir / "step1.jsonl",
                            container_trace_path=f"{PF_TRACE_DIR}/step1.jsonl",
                            trace_bin=CONTAINER_TRACE_BIN,
                            exec_prefix=docker_prefix,
                            workspace_root="/work",
                            budget=TimeoutBudget(command_timeout_sec=20.0),
                        )
                        assert tr1.returncode == 0
                        runner.recorder.finish_activity(
                            s1, observation=tr1.observation, events=tr1.events, exit_code=0, workspace_root="/work"
                        )

                        cmd2 = "awk '{s+=$2} END {print s}' cfg.txt > out/sum.dat && cat unrelated.txt > /dev/null"
                        s2 = runner.recorder.begin_activity(cmd2, ".")
                        tr2 = run_observed_command(
                            ["/bin/sh", "-c", cmd2],
                            host_trace_path=trace_dir / "step2.jsonl",
                            container_trace_path=f"{PF_TRACE_DIR}/step2.jsonl",
                            trace_bin=CONTAINER_TRACE_BIN,
                            exec_prefix=docker_prefix,
                            workspace_root="/work",
                            budget=TimeoutBudget(command_timeout_sec=20.0),
                        )
                        assert tr2.returncode == 0
                        act = runner.recorder.finish_activity(
                            s2, observation=tr2.observation, events=tr2.events, exit_code=0, workspace_root="/work"
                        )
                        art_act_id = act.act_id

                    assert (mnt / "out" / "sum.dat").read_text(encoding="utf-8").strip() == "35"
                    exact, gid = _write_row_meta(store, art_act_id, "out/sum.dat")
                    group_inputs = _group_inputs_for_artifact(store, art_act_id, "out/sum.dat")

                    # Real static C11 `pf status` inside the BusyBox container!
                    st_before = subprocess.run(
                        [*docker_prefix, CONTAINER_PF_BIN, "status"],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    assert st_before.returncode == 0, st_before.stderr
                    assert "STALE ARTIFACTS: none" in st_before.stdout

                    # Counterexample: editing unrelated.txt stays fresh.
                    (mnt / "unrelated.txt").write_text("idle-v2\n", encoding="utf-8")
                    st_unrel = subprocess.run(
                        [*docker_prefix, CONTAINER_PF_BIN, "status"],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    assert "STALE ARTIFACTS: none" in st_unrel.stdout

                    # Edit cfg.txt -> real C11 `pf status` & `pf impact cfg.txt` inside container report drift!
                    (mnt / "cfg.txt").write_text("item 10\nitem 40\n", encoding="utf-8")
                    st_after = subprocess.run(
                        [*docker_prefix, CONTAINER_PF_BIN, "status"],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    imp_after = subprocess.run(
                        [*docker_prefix, CONTAINER_PF_BIN, "impact", "cfg.txt"],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    assert "STALE ARTIFACTS: out/sum.dat@~1 (from cfg.txt@~1, now @~2)" in st_after.stdout
                    assert "STALE ARTIFACTS: out/sum.dat@~1 (from cfg.txt@~1, now @~2)" in imp_after.stdout

                    # Rebuild inside container -> clears staleness!
                    s_reb = runner.recorder.begin_activity("awk '{s+=$2} END {print s}' cfg.txt > out/sum.dat", ".")
                    tr_reb = run_observed_command(
                        ["/bin/sh", "-c", "awk '{s+=$2} END {print s}' cfg.txt > out/sum.dat"],
                        host_trace_path=trace_dir / "rebuild.jsonl",
                        container_trace_path=f"{PF_TRACE_DIR}/rebuild.jsonl",
                        trace_bin=CONTAINER_TRACE_BIN,
                        exec_prefix=docker_prefix,
                        workspace_root="/work",
                        budget=TimeoutBudget(command_timeout_sec=20.0),
                    )
                    assert tr_reb.returncode == 0
                    runner.recorder.finish_activity(
                        s_reb, observation=tr_reb.observation, events=tr_reb.events, exit_code=0, workspace_root="/work"
                    )
                    assert (mnt / "out" / "sum.dat").read_text(encoding="utf-8").strip() == "50"
                    st_rebuilt = subprocess.run(
                        [*docker_prefix, CONTAINER_PF_BIN, "status"],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    assert "STALE ARTIFACTS: none" in st_rebuilt.stdout

                    return {
                        "exact": exact,
                        "gid": gid,
                        "input_paths": sorted(group_inputs),
                        "activity_reads": sorted(r.path for r in act.reads),
                    }

    single = _run_docker_scenario("single_shell", single_shell=True)
    two_step = _run_docker_scenario("two_calls", single_shell=False)

    assert single["exact"] == 1 and two_step["exact"] == 1
    assert single["input_paths"] == ["cfg.txt"]
    assert two_step["input_paths"] == ["cfg.txt"]
    assert "cfg.txt" not in single["activity_reads"]
    assert "cfg.txt" in two_step["activity_reads"]
