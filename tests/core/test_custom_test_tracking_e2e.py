"""End-to-end and unit tests for Stage 2 custom test script tracking, lineage, and Tier A/B scoping."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from pf_core.active_trace import ActiveTraceEntry
from pf_core.activity import ActivityRecorder
from pf_core.cli import PFCliDispatcher
from pf_core.cli_format import format_status_text
from pf_core.contracts import (
    AccessMode,
    RpcRequestFrame,
    RpcResponseFrame,
    TraceEventFrame,
    TraceEventKind,
)
from pf_core.mount import MountedSession
from pf_core.observer import CommandObservation, ExecutionUnitSummary
from pf_core.plugin_api import TestCaseOutcome, TestCaseStatus, TestParseResult
from pf_core.publication import publish
from pf_core.rpc import PFRpcServer
from pf_core.staleness import InputDrift, StalenessEngine, StalenessReport, StaleTestRecord
from pf_core.store import Store
from pf_core.validation import StatusReport, ValidationRunner
from pf_core.view import View
from pf_runner.host_loop import _run_traced_shell

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[2]
NATIVE_DIR = REPO_ROOT / "native"
PF_BIN = NATIVE_DIR / "build" / "pf"
PF_TRACE_BIN = NATIVE_DIR / "build" / "pf-trace"
DIAG_LINE = "pf run: already inside traced shell; executing directly under active trace\n"


@pytest.fixture(scope="module")
def built_native_bins() -> tuple[Path, Path]:
    if not (PF_BIN.is_file() and PF_TRACE_BIN.is_file()):
        res = subprocess.run(["make", "-C", str(NATIVE_DIR), "all"], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"make failed:\nstdout={res.stdout}\nstderr={res.stderr}"
    assert PF_BIN.is_file()
    assert PF_TRACE_BIN.is_file()
    return PF_BIN, PF_TRACE_BIN


def _require_fuse() -> None:
    if not (shutil.which("fusermount3") and Path("/dev/fuse").exists()):
        pytest.skip("Linux fusermount3 / /dev/fuse unavailable")


class _SpyRpcDispatcher:
    """Wraps `PFCliDispatcher` to assert 0 SQLite test writes during live RPC."""

    def __init__(self, inner: PFCliDispatcher, inspect_store: Store) -> None:
        self.inner = inner
        self.inspect_store = inspect_store
        self.calls: list[dict[str, Any]] = []

    def dispatch_request(
        self,
        req: RpcRequestFrame,
        *,
        cancel_event: Any = None,
    ) -> RpcResponseFrame:
        resp = self.inner.dispatch_request(req, cancel_event=cancel_event)
        tc_count = 0
        ti_count = 0
        if req.attempt_id:
            tc_count = int(
                self.inspect_store.db.execute(
                    "SELECT COUNT(*) FROM pf_activity_test_cases WHERE act_id = ?",
                    (req.attempt_id,),
                ).fetchone()[0]
            )
            ti_count = int(
                self.inspect_store.db.execute(
                    "SELECT COUNT(*) FROM pf_test_inputs WHERE act_id = ?",
                    (req.attempt_id,),
                ).fetchone()[0]
            )
        self.calls.append(
            {
                "argv": req.argv,
                "attempt_id": req.attempt_id,
                "exit_code": resp.exit_code,
                "stdout": resp.stdout,
                "stderr": resp.stderr,
                "db_test_cases_during_rpc": tc_count,
                "db_test_inputs_during_rpc": ti_count,
            }
        )
        return resp


@contextmanager
def _dual_runner_fuse_env(tmp_path: Path, seed: Path) -> Iterator[dict[str, Any]]:
    _require_fuse()
    db_path = tmp_path / "state" / "store.sqlite3"
    mp = tmp_path / "mnt"
    trace_dir = tmp_path / "traces"
    sock_path = tmp_path / "rpc" / "pf.sock"

    with Store.initialize(db_path, seed, origin="custom-test-e2e") as init_store:
        init_store.dispatch("w1", worker_id="w1")

    tool_store = Store(db_path)
    rpc_store = Store(db_path)
    try:
        with MountedSession(db_path, "w1", mp) as mounted:
            tool_runner = ValidationRunner(tool_store, "w1", mp, boundary=mounted, trace_dir=trace_dir)
            rpc_runner = ValidationRunner(rpc_store, "w1", mp, boundary=mounted, trace_dir=trace_dir)
            cli = PFCliDispatcher(rpc_runner)
            spy = _SpyRpcDispatcher(cli, rpc_store)
            with PFRpcServer(sock_path, dispatcher=spy):
                yield {
                    "db_path": db_path,
                    "mp": mp,
                    "trace_dir": trace_dir,
                    "sock_path": sock_path,
                    "mounted": mounted,
                    "tool_store": tool_store,
                    "rpc_store": rpc_store,
                    "tool_runner": tool_runner,
                    "rpc_runner": rpc_runner,
                    "cli": cli,
                    "spy": spy,
                }
    finally:
        tool_store.close()
        rpc_store.close()


def _run_shell_in_env(env: dict[str, Any], pf_trace_bin: Path, command: str) -> dict[str, Any]:
    exports = (
        f"export PF_RPC_SOCK={shlex.quote(str(env['sock_path']))} "
        f"PF_SESSION_ID=w1 PF_WORKER_ID=w1 "
        f"PYTHONPATH={shlex.quote(str(env['mp']))}"
    )
    return _run_traced_shell(
        (),
        "/bin/sh",
        f"{exports}; {command}",
        trace_bin=str(pf_trace_bin),
        host_trace_dir=env["trace_dir"],
        container_trace_dir=None,
        workspace_root=str(env["mp"]),
        cwd=env["mp"],
        activity_recorder=env["tool_runner"].recorder,
        expose_act_id=True,
    )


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


def _make_base_seed(tmp_path: Path, *, pf_toml: str | None = None) -> Path:
    seed = tmp_path / "seed"
    (seed / "src").mkdir(parents=True)
    (seed / "tests").mkdir(parents=True)
    (seed / "src" / "__init__.py").write_text("", encoding="utf-8")
    (seed / "src" / "lib.py").write_text("LIMIT = 40\n", encoding="utf-8")
    if pf_toml is not None:
        (seed / "pf.toml").write_text(pf_toml, encoding="utf-8")
    return seed


# ---------------------------------------------------------------------------
# 1-3: Zero heuristics, [tests] policy tracking, and canonical single-key dedup
# ---------------------------------------------------------------------------


def test_e2e_zero_heuristics_without_policy_or_check(
    built_native_bins: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    """Running `python3 tests/custom_check.py` without `[tests]` and without `--check` records 0 test cases."""
    _, pf_trace_bin = built_native_bins
    seed = _make_base_seed(tmp_path)
    (seed / "tests" / "custom_check.py").write_text(
        "from src.lib import LIMIT\nassert LIMIT == 40\nprint('ok')\n",
        encoding="utf-8",
    )

    with _dual_runner_fuse_env(tmp_path, seed) as env:
        mp: Path = env["mp"]
        rpc_store: Store = env["rpc_store"]

        res = _run_shell_in_env(env, pf_trace_bin, f"{shlex.quote(sys.executable)} tests/custom_check.py")
        assert res["exit_code"] == 0, res
        assert rpc_store.get_activity_test_cases(res["act_id"]) is None
        assert rpc_store.db.execute("SELECT COUNT(*) FROM pf_activity_test_cases").fetchone()[0] == 0

        (mp / "src" / "lib.py").write_text("LIMIT = 41\n", encoding="utf-8")
        assert env["rpc_runner"].check().staleness.stale_tests == ()


def test_e2e_tests_policy_and_single_key_canonical_overwrite(
    built_native_bins: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    """`pf.toml [tests]` tracks custom scripts with canonical `nodeid == script_rel` & zero zombie rows."""
    _, pf_trace_bin = built_native_bins
    seed = _make_base_seed(
        tmp_path,
        pf_toml='[tests]\ninclude = ["tests/*.py", "probe/w3_*.py"]\n',
    )
    (seed / "tests" / "w1_e2e.py").write_text(
        "import sys\n"
        "from src.lib import LIMIT\n"
        "if '--help' in sys.argv:\n"
        "    print('usage: w1_e2e.py VAL EXP')\n"
        "    sys.exit(0)\n"
        "got = int(sys.argv[1])\n"
        "exp = int(sys.argv[2])\n"
        "if got <= LIMIT or got != exp:\n"
        "    sys.stderr.write('\\x1b[31mFAIL: limit check failed\\x1b[0m\\n')\n"
        "    sys.exit(1)\n"
        "print('PASS')\n",
        encoding="utf-8",
    )

    with _dual_runner_fuse_env(tmp_path, seed) as env:
        mp: Path = env["mp"]
        rpc_store: Store = env["rpc_store"]
        rpc_runner: ValidationRunner = env["rpc_runner"]

        # Info flag `--help` is excluded even under `[tests]`.
        r_help = _run_shell_in_env(env, pf_trace_bin, f"{shlex.quote(sys.executable)} tests/w1_e2e.py --help")
        assert r_help["exit_code"] == 0
        assert rpc_store.get_activity_test_cases(r_help["act_id"]) is None

        # Run 1 (FAIL) with CLI args `40 40`.
        r1 = _run_shell_in_env(env, pf_trace_bin, f"{shlex.quote(sys.executable)} tests/w1_e2e.py 40 40")
        assert r1["exit_code"] == 1
        tc1 = rpc_store.get_activity_test_cases(r1["act_id"])
        assert tc1 is not None
        assert tc1.framework == "script"
        assert len(tc1.cases) == 1
        c1 = tc1.cases[0]
        assert c1.nodeid == "tests/w1_e2e.py"
        assert c1.file_path == "tests/w1_e2e.py"
        assert c1.file_complete is True
        assert c1.status == TestCaseStatus.FAIL
        assert c1.message_head == "FAIL: limit check failed"

        # Run 2 (PASS) with different CLI args `41 40` -> overwrites single canonical key `tests/w1_e2e.py`!
        (mp / "src" / "lib.py").write_text("LIMIT = 39\n", encoding="utf-8")
        r2 = _run_shell_in_env(env, pf_trace_bin, f"{shlex.quote(sys.executable)} tests/w1_e2e.py 41 40")
        assert r2["exit_code"] == 1  # 41 != 40
        r3 = _run_shell_in_env(env, pf_trace_bin, f"{shlex.quote(sys.executable)} tests/w1_e2e.py 41 41")
        assert r3["exit_code"] == 0
        assert rpc_runner.check().staleness.stale_tests == ()

        # Mutate upstream -> ONLY 1 StaleTestRecord (no zombie `tests/w1_e2e.py 40 40` record).
        (mp / "src" / "lib.py").write_text("LIMIT = 50\n", encoding="utf-8")
        stale = rpc_runner.check().staleness.stale_tests
        assert len(stale) == 1
        assert stale[0].framework == "script"
        assert stale[0].nodeid == "tests/w1_e2e.py"
        assert stale[0].act_id == r3["act_id"]
        assert stale[0].last_status == TestCaseStatus.PASS


# ---------------------------------------------------------------------------
# 4-5: Real C11 `pf run --check` & Host `ValidationRunner.run(..., explicit_check=True)`
# ---------------------------------------------------------------------------


def test_e2e_c11_pf_run_check_execvp_timeout_compound_and_earlier_step_inputs(
    built_native_bins: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    """Real C11 `pf run --check` covers execvp, `--timeout`, compound isolation, and earlier-step inputs."""
    pf_bin, pf_trace_bin = built_native_bins
    seed = _make_base_seed(tmp_path)  # Zero `[tests]` in pf.toml!
    (seed / "src" / "gen_src.py").write_text("FACTOR = 2\n", encoding="utf-8")
    (seed / "data.txt").write_text("init\n", encoding="utf-8")
    (seed / "build.py").write_text(
        "from src.gen_src import FACTOR\n"
        "open('data.txt', 'w').write(f'val={FACTOR}\\n')\n",
        encoding="utf-8",
    )
    (seed / "verify.py").write_text(
        "from src.lib import LIMIT\n"
        "data = open('data.txt').read().strip()\n"
        "assert LIMIT == 40 and 'val=' in data, data\n",
        encoding="utf-8",
    )

    with _dual_runner_fuse_env(tmp_path, seed) as env:
        mp: Path = env["mp"]
        rpc_store: Store = env["rpc_store"]
        rpc_runner: ValidationRunner = env["rpc_runner"]

        # 1) Direct in-place execvp: `pf run --check -- python3 verify.py` (suppresses DIAG_LINE).
        (mp / "data.txt").write_text("val=0\n", encoding="utf-8")
        r1 = _run_shell_in_env(
            env,
            pf_trace_bin,
            f"{shlex.quote(str(pf_bin))} run --check -- {shlex.quote(sys.executable)} verify.py",
        )
        assert r1["exit_code"] == 0, r1
        assert DIAG_LINE not in r1["output"]
        tc1 = rpc_store.get_activity_test_cases(r1["act_id"])
        assert tc1 is not None
        assert [(c.framework, c.nodeid, c.file_complete) for c in tc1.cases] == [("script", "verify.py", True)]
        ti1 = rpc_store.get_test_inputs(r1["act_id"])
        assert any("src/lib.py" in paths and "data.txt" in paths for paths in ti1.values())

        # Mutate upstream `src/lib.py` -> `verify.py` becomes stale.
        (mp / "src" / "lib.py").write_text("LIMIT = 40  # v2\n", encoding="utf-8")
        assert [t.nodeid for t in rpc_runner.check().staleness.stale_tests] == ["verify.py"]

        # 2) `--timeout 10` fork child: clears staleness.
        r2 = _run_shell_in_env(
            env,
            pf_trace_bin,
            f"{shlex.quote(str(pf_bin))} run --check --timeout 10 -- {shlex.quote(sys.executable)} verify.py",
        )
        assert r2["exit_code"] == 0, r2
        assert DIAG_LINE not in r2["output"]
        assert rpc_runner.check().staleness.stale_tests == ()

        # 3) Compound bash `python3 build.py && pf run --check -- python3 verify.py`:
        #    isolates ONLY `verify.py` and preserves `data.txt` (written by earlier step `build.py`)!
        r3 = _run_shell_in_env(
            env,
            pf_trace_bin,
            f"{shlex.quote(sys.executable)} build.py && {shlex.quote(str(pf_bin))} run --check -- {shlex.quote(sys.executable)} verify.py",
        )
        assert r3["exit_code"] == 0, r3
        tc3 = rpc_store.get_activity_test_cases(r3["act_id"])
        assert tc3 is not None
        assert [(c.framework, c.nodeid) for c in tc3.cases] == [("script", "verify.py")]
        ti3 = rpc_store.get_test_inputs(r3["act_id"])
        all_inputs3 = {p for paths in ti3.values() for p in paths}
        assert "data.txt" in all_inputs3
        assert "src/gen_src.py" in all_inputs3  # Rule 4 transitive causal read from build.py!
        assert rpc_runner.check().staleness.stale_tests == ()

        # Mutating `data.txt` after compound run marks `verify.py` stale (`val=2 -> mutated`)!
        (mp / "data.txt").write_text("val=999\n", encoding="utf-8")
        stale_after_data = rpc_runner.check().staleness.stale_tests
        assert [t.nodeid for t in stale_after_data] == ["verify.py"]
        assert any(d.input_path == "data.txt" for d in stale_after_data[0].direct_drifts)


def test_e2e_host_validation_runner_and_cli_explicit_check(
    built_native_bins: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    """Host `PFCliDispatcher` `pf run --check` and `ValidationRunner.run(..., explicit_check=True)` track scripts."""
    _require_fuse()
    _, _ = built_native_bins
    seed = _make_base_seed(tmp_path)
    (seed / "sub").mkdir()
    (seed / "verify.py").write_text("from src.lib import LIMIT\nassert LIMIT == 40\n", encoding="utf-8")
    (seed / "sub" / "local_check.py").write_text("assert True\n", encoding="utf-8")

    db_path = tmp_path / "state" / "store.sqlite3"
    mp = tmp_path / "mnt"
    trace_dir = tmp_path / "traces"
    with Store.initialize(db_path, seed, origin="host-check-e2e") as init_store:
        init_store.dispatch("w1", worker_id="w1")

    with MountedSession(db_path, "w1", mp) as mounted, Store(db_path) as store:
        runner = ValidationRunner(store, "w1", mp, boundary=mounted, trace_dir=trace_dir)
        cli = PFCliDispatcher(runner)

        # 1) CLI `pf run --check -- python3 verify.py`
        resp = cli.dispatch(
            ["run", "--check", "--", sys.executable, "verify.py"],
        )
        assert resp.exit_code == 0, resp.stderr
        tc = store.get_activity_test_cases("a1")
        assert tc is not None
        assert [(c.framework, c.nodeid, c.file_complete) for c in tc.cases] == [("script", "verify.py", True)]

        # 2) Direct `ValidationRunner.run(..., explicit_check=True)` from `--cwd sub`
        res2 = runner.run(
            [sys.executable, "local_check.py"],
            cwd="sub",
            explicit_check=True,
            extra_env={"PYTHONPATH": str(mp)},
        )
        assert res2.returncode == 0
        assert res2.activity.test_result is not None
        assert [(c.framework, c.nodeid) for c in res2.activity.test_result.cases] == [
            ("script", "sub/local_check.py")
        ]

        # Edit `src/lib.py` -> ONLY `verify.py` becomes stale!
        (mp / "src" / "lib.py").write_text("LIMIT = 42\n", encoding="utf-8")
        assert [t.nodeid for t in runner.check().staleness.stale_tests] == ["verify.py"]


# ---------------------------------------------------------------------------
# 6: Refusing [derived] deliverables and build units writing derived outputs
# ---------------------------------------------------------------------------


def test_e2e_refuses_derived_deliverable_and_derived_writes_while_allowing_rw_probe(
    built_native_bins: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    """Refuses `[derived]` deliverables & build scripts writing derived files; allows read-only `O_RDWR` probe."""
    pf_bin, pf_trace_bin = built_native_bins
    seed = _make_base_seed(
        tmp_path,
        pf_toml=(
            '[derived]\ninclude = ["archive-clone", "out/report.sqlite"]\n'
            '[tests]\ninclude = ["archive-clone", "scripts/*.py"]\n'
        ),
    )
    (seed / "scripts").mkdir()
    (seed / "out").mkdir()
    (seed / "build").mkdir()
    (seed / "archive-clone").write_text("#!/bin/sh\necho derived-bin\n", encoding="utf-8")
    (seed / "archive-clone").chmod(0o755)
    (seed / "out" / "report.sqlite").write_text("sqlite-v1\n", encoding="utf-8")
    (seed / "scripts" / "build_trunc.py").write_text(
        "open('archive-clone', 'w').write('#!/bin/sh\\necho rebuilt\\n')\n",
        encoding="utf-8",
    )
    (seed / "scripts" / "build_so.py").write_text(
        "open('build/libfast.so', 'wb').write(b'\\x7fELFso')\n",
        encoding="utf-8",
    )
    (seed / "scripts" / "build_rdwr.py").write_text(
        "with open('archive-clone', 'r+') as fh:\n"
        "    data = fh.read()\n"
        "    fh.seek(0)\n"
        "    fh.write('#!/bin/sh\\necho rdwr\\n')\n",
        encoding="utf-8",
    )
    (seed / "scripts" / "probe_ro.py").write_text(
        "with open('out/report.sqlite', 'r+') as fh:\n"
        "    content = fh.read()\n"
        "assert 'sqlite' in content\n",
        encoding="utf-8",
    )

    with _dual_runner_fuse_env(tmp_path, seed) as env:
        mp: Path = env["mp"]
        rpc_store: Store = env["rpc_store"]

        # (a) Derived deliverable `./archive-clone` via `[tests]` and via `pf run --check` -> refused.
        r_deliv1 = _run_shell_in_env(env, pf_trace_bin, "./archive-clone")
        assert r_deliv1["exit_code"] == 0
        assert rpc_store.get_activity_test_cases(r_deliv1["act_id"]) is None

        r_deliv2 = _run_shell_in_env(env, pf_trace_bin, f"{shlex.quote(str(pf_bin))} run --check -- ./archive-clone")
        assert r_deliv2["exit_code"] == 0
        assert rpc_store.get_activity_test_cases(r_deliv2["act_id"]) is None

        # (b) Build unit writing `archive-clone` or `*.so` via O_WRONLY|O_TRUNC -> refused.
        r_b1 = _run_shell_in_env(
            env,
            pf_trace_bin,
            f"{shlex.quote(str(pf_bin))} run --check -- {shlex.quote(sys.executable)} scripts/build_trunc.py",
        )
        assert r_b1["exit_code"] == 0
        assert rpc_store.get_activity_test_cases(r_b1["act_id"]) is None

        r_b_so = _run_shell_in_env(
            env,
            pf_trace_bin,
            f"{shlex.quote(str(pf_bin))} run --check -- {shlex.quote(sys.executable)} scripts/build_so.py",
        )
        assert r_b_so["exit_code"] == 0
        assert rpc_store.get_activity_test_cases(r_b_so["act_id"]) is None

        # (c) Build unit writing `archive-clone` via in-place O_RDWR -> refused.
        r_b2 = _run_shell_in_env(env, pf_trace_bin, f"{shlex.quote(sys.executable)} scripts/build_rdwr.py")
        assert r_b2["exit_code"] == 0
        assert rpc_store.get_activity_test_cases(r_b2["act_id"]) is None

        # (d) Legitimate check script opening derived `out/report.sqlite` via read-only O_RDWR -> accepted!
        r_ok = _run_shell_in_env(env, pf_trace_bin, f"{shlex.quote(sys.executable)} scripts/probe_ro.py")
        assert r_ok["exit_code"] == 0
        tc_ok = rpc_store.get_activity_test_cases(r_ok["act_id"])
        assert tc_ok is not None
        assert [(c.framework, c.nodeid) for c in tc_ok.cases] == [("script", "scripts/probe_ro.py")]
        ti_ok = rpc_store.get_test_inputs(r_ok["act_id"])
        assert any("out/report.sqlite" in paths for paths in ti_ok.values())

        # Mutating `out/report.sqlite` marks `scripts/probe_ro.py` stale!
        (mp / "out" / "report.sqlite").write_text("sqlite-v2\n", encoding="utf-8")
        assert [t.nodeid for t in env["rpc_runner"].check().staleness.stale_tests] == ["scripts/probe_ro.py"]


# ---------------------------------------------------------------------------
# 7-9: Self-written temp exclusion, private non-derived drift, and script deletion
# ---------------------------------------------------------------------------


def test_e2e_self_written_temp_exclusion_and_rw_probe_preservation(
    built_native_bins: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    """Excludes self-written temp inputs (`O_WRONLY` and `O_RDWR` write) while keeping `O_RDWR` read-only probes."""
    pf_bin, pf_trace_bin = built_native_bins
    seed = _make_base_seed(tmp_path)
    (seed / "work" / "argtmp").mkdir(parents=True)
    (seed / "data").mkdir()
    (seed / "work" / "argtmp" / "-dash").write_text("old-seed\n", encoding="utf-8")
    (seed / "work" / "rw_tmp.dat").write_text("rw-seed\n", encoding="utf-8")
    (seed / "data" / "probe.sqlite").write_text("probe-v1\n", encoding="utf-8")
    (seed / "verify.py").write_text(
        "from src.lib import LIMIT\n"
        "assert LIMIT == 40\n"
        "with open('data/probe.sqlite', 'r+') as pfh:\n"
        "    assert 'probe' in pfh.read()\n"
        "open('work/argtmp/-dash', 'w').write('self-written\\n')\n"
        "assert open('work/argtmp/-dash').read().strip() == 'self-written'\n"
        "with open('work/rw_tmp.dat', 'r+') as rfh:\n"
        "    rfh.write('modified-self')\n"
        "    rfh.seek(0)\n"
        "    assert 'modified-self' in rfh.read()\n",
        encoding="utf-8",
    )

    with _dual_runner_fuse_env(tmp_path, seed) as env:
        mp: Path = env["mp"]
        rpc_store: Store = env["rpc_store"]
        rpc_runner: ValidationRunner = env["rpc_runner"]

        r1 = _run_shell_in_env(
            env,
            pf_trace_bin,
            f"{shlex.quote(str(pf_bin))} run --check -- {shlex.quote(sys.executable)} verify.py",
        )
        assert r1["exit_code"] == 0, r1
        ti = rpc_store.get_test_inputs(r1["act_id"])
        recorded_inputs = {p for paths in ti.values() for p in paths}
        assert "src/lib.py" in recorded_inputs
        assert "data/probe.sqlite" in recorded_inputs
        assert "work/argtmp/-dash" not in recorded_inputs
        assert "work/rw_tmp.dat" not in recorded_inputs
        assert rpc_runner.check().staleness.stale_tests == ()

        # Editing or deleting self-written temp files must NOT make `verify.py` stale.
        (mp / "work" / "argtmp" / "-dash").write_text("edited-later\n", encoding="utf-8")
        (mp / "work" / "rw_tmp.dat").unlink()
        assert rpc_runner.check().staleness.stale_tests == ()

        # Editing the unchanged `O_RDWR` probe DOES make `verify.py` stale!
        (mp / "data" / "probe.sqlite").write_text("probe-v2\n", encoding="utf-8")
        stale = rpc_runner.check().staleness.stale_tests
        assert [t.nodeid for t in stale] == ["verify.py"]
        assert {d.input_path for d in stale[0].direct_drifts} == {"data/probe.sqlite"}


def test_non_trunk_non_derived_private_drift_ignored_and_deleted_script_pruned(tmp_path: Path) -> None:
    """Private non-derived temp drift is ignored; derived/trunk drift & script deletion pruning work."""
    seed = _make_base_seed(
        tmp_path,
        pf_toml=(
            '[tests]\ninclude = ["probe/w3_*.py"]\n'
            '[derived]\ninclude = ["probe/derived.dat"]\n'
        ),
    )
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="private-drift-unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        _write_via_view(view, "probe/w3_check.py", "# check script\n")
        _write_via_view(view, "probe/scratch.txt", "scratch v1\n")
        _write_via_view(view, "probe/derived.dat", "derived v1\n")
        _write_via_view(view, "src/new_trunk_dir_file.txt", "trunk-dir v1\n")

        s1 = rec.begin_activity("python3 probe/w3_check.py", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=(
                    "src/lib.py",
                    "probe/w3_check.py",
                    "probe/scratch.txt",
                    "probe/derived.dat",
                    "src/new_trunk_dir_file.txt",
                ),
                exec_units=(
                    ExecutionUnitSummary(
                        unit_id=1,
                        exec_path="/usr/bin/python3",
                        argv=("python3", "probe/w3_check.py"),
                        exit_code=0,
                        is_terminal=True,
                        causal_read_paths=(
                            "src/lib.py",
                            "probe/w3_check.py",
                            "probe/scratch.txt",
                            "probe/derived.dat",
                            "src/new_trunk_dir_file.txt",
                        ),
                    ),
                ),
                exit_code=0,
            ),
            exit_code=0,
        )
        assert eng.analyze().stale_tests == ()

        # 1) Edit & delete private non-derived `probe/scratch.txt` -> ignored!
        _write_via_view(view, "probe/scratch.txt", "scratch v2\n")
        assert eng.analyze().stale_tests == ()
        view.unlink("probe/scratch.txt", pid=os.getpid())
        assert eng.analyze().stale_tests == ()

        # 2) Delete unpublished `src/new_trunk_dir_file.txt` -> deleted non-trunk non-derived temp ignored!
        #    (Whereas live edit before delete WAS preserved; test live edit then delete.)
        _write_via_view(view, "src/new_trunk_dir_file.txt", "trunk-dir v2\n")
        rep_td = eng.analyze()
        assert [t.nodeid for t in rep_td.stale_tests] == ["probe/w3_check.py"]
        assert {d.input_path for d in rep_td.stale_tests[0].direct_drifts} == {"src/new_trunk_dir_file.txt"}
        view.unlink("src/new_trunk_dir_file.txt", pid=os.getpid())
        assert eng.analyze().stale_tests == ()

        # 3) Edit tracked derived `probe/derived.dat` -> kept (`probe/w3_check.py` becomes stale)!
        _write_via_view(view, "probe/derived.dat", "derived v2\n")
        rep_der = eng.analyze()
        assert [t.nodeid for t in rep_der.stale_tests] == ["probe/w3_check.py"]
        assert {d.input_path for d in rep_der.stale_tests[0].direct_drifts} == {"probe/derived.dat"}

        # 4) Delete custom script `probe/w3_check.py` -> auto-pruned cleanly via `_is_live_test_case()`!
        view.unlink("probe/w3_check.py", pid=os.getpid())
        _write_via_view(view, "src/lib.py", "LIMIT = 99\n")
        assert eng.analyze().stale_tests == ()
        assert eng.impact(["src/lib.py"]).stale_tests == ()


# ---------------------------------------------------------------------------
# 10: StaleTestRecord Tier A/B scoping, cli_format, and telemetry
# ---------------------------------------------------------------------------


def test_stale_test_tier_b_scoping_cli_status_and_telemetry(tmp_path: Path) -> None:
    """Private subdir `framework == 'script'` folds as Tier B in `pf status` and records 0 telemetry even on `--all`."""
    seed = _make_base_seed(
        tmp_path,
        pf_toml='[tests]\ninclude = ["tests/*.py", "probe/w3_*.py"]\n',
    )
    (seed / "tests" / "w1_e2e.py").write_text("# trunk script\n", encoding="utf-8")
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="tier-b-unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        eng = StalenessEngine(store, "w1")

        _write_via_view(view, "probe/w3_check.py", "# private script\n")
        s_priv = rec.begin_activity("python3 probe/w3_check.py", ".")
        rec.finish_activity(
            s_priv,
            observation=CommandObservation(
                read_paths=("src/lib.py", "probe/w3_check.py"),
                exec_units=(
                    ExecutionUnitSummary(
                        unit_id=1,
                        exec_path="/usr/bin/python3",
                        argv=("python3", "probe/w3_check.py"),
                        exit_code=0,
                        is_terminal=True,
                        causal_read_paths=("src/lib.py", "probe/w3_check.py"),
                    ),
                ),
                exit_code=0,
            ),
            exit_code=0,
        )

        # Mutate `src/lib.py` -> ONLY 1 Tier B stale test (`probe/w3_check.py`).
        _write_via_view(view, "src/lib.py", "LIMIT = 41\n")
        rep_b = eng.analyze()
        assert len(rep_b.stale_tests) == 1
        st_b = rep_b.stale_tests[0]
        assert st_b.framework == "script"
        assert st_b.in_trunk is False
        assert st_b.in_trunk_dir is False
        assert st_b.scope_rank == 3
        assert st_b.tier == "B"
        assert st_b.to_dict()["tier"] == "B"
        assert st_b.to_dict()["scope_rank"] == 3

        cli = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path / "ws", boundary=view))
        r_st = cli.dispatch_request(RpcRequestFrame(argv=("status",), cwd=".", attempt_id="s1"))
        assert r_st.exit_code == 0
        assert "stale_tests: 0 (+1 local)" in r_st.stdout
        assert "STALE TESTS (0): +1 unpublished local stale test(s) outside trunk dirs (pf status --all)" in r_st.stdout
        assert "probe/w3_check.py [" not in r_st.stdout

        r_all = cli.dispatch_request(RpcRequestFrame(argv=("status", "--all"), cwd=".", attempt_id="s2"))
        assert r_all.exit_code == 0
        assert "STALE TESTS: probe/w3_check.py [pass, a1]" in r_all.stdout

        # Zero Tier A stale artifacts and zero Tier A stale tests -> 0 telemetry rows even on `--all`!
        assert store.db.execute("SELECT COUNT(*) FROM pf_stale_notice_events").fetchone()[0] == 0

        # With 1 Tier A stale artifact + 0 Tier A stale tests (+1 Tier B `probe/w3_check.py`),
        # `pf status --all` records a row with `stale_artifacts_count=1` and `stale_tests_count=0`!
        _write_via_view(view, "results/out.npz", b"PK\x03\x04\x00OUT1" * 8)
        s_art = rec.begin_activity("python3 gen_art.py", ".")
        rec.finish_activity(
            s_art,
            observation=CommandObservation(read_paths=("src/lib.py",), write_paths=("results/out.npz",), exit_code=0),
            exit_code=0,
        )
        assert publish(store, "w1", "publish out.npz", ["results/out.npz"], boundary=view).state == "published"
        _write_via_view(view, "src/lib.py", "LIMIT = 415\n")
        r_art_all = cli.dispatch_request(RpcRequestFrame(argv=("status", "--all"), cwd=".", attempt_id="s_art_all"))
        assert r_art_all.exit_code == 0
        assert "STALE TESTS: probe/w3_check.py [pass, a1]" in r_art_all.stdout
        art_rows = store.db.execute(
            "SELECT attempt_id, stale_artifacts_count, stale_tests_count FROM pf_stale_notice_events"
        ).fetchall()
        assert [(r["attempt_id"], int(r["stale_artifacts_count"]), int(r["stale_tests_count"])) for r in art_rows] == [
            ("s_art_all", 1, 0),
        ]
        # Remove `results/out.npz` so Tier A artifacts returns to 0 before mixing Tier A + Tier B tests.
        view.unlink("results/out.npz", pid=os.getpid())

        # Add 1 Tier A trunk script (`tests/w1_e2e.py`) + 1 unpublished structured pytest (`new_tests/test_struct.py`).
        s_tr = rec.begin_activity("python3 tests/w1_e2e.py", ".")
        rec.finish_activity(
            s_tr,
            observation=CommandObservation(
                read_paths=("src/lib.py", "tests/w1_e2e.py"),
                exec_units=(
                    ExecutionUnitSummary(
                        unit_id=1,
                        exec_path="/usr/bin/python3",
                        argv=("python3", "tests/w1_e2e.py"),
                        exit_code=0,
                        is_terminal=True,
                        causal_read_paths=("src/lib.py", "tests/w1_e2e.py"),
                    ),
                ),
                exit_code=0,
            ),
            exit_code=0,
        )
        _write_via_view(view, "new_tests/test_struct.py", "def test_ok(): pass\n")
        s_py = rec.begin_activity("pytest new_tests/test_struct.py", ".")
        rec.finish_activity(
            s_py,
            observation=CommandObservation(read_paths=("src/lib.py", "new_tests/test_struct.py"), exit_code=0),
            exit_code=0,
        )
        store.record_activity_test_cases(
            s_py.act_id,
            TestParseResult(
                act_id=s_py.act_id,
                framework="pytest",
                cases=(
                    TestCaseOutcome(
                        nodeid="new_tests/test_struct.py::test_ok",
                        status=TestCaseStatus.PASS,
                        file_path="new_tests/test_struct.py",
                    ),
                ),
            ),
        )

        _write_via_view(view, "src/lib.py", "LIMIT = 42\n")
        rep_mix = eng.analyze()
        assert [(t.nodeid, t.scope_rank, t.tier) for t in rep_mix.stale_tests] == [
            ("tests/w1_e2e.py", 0, "A"),
            ("new_tests/test_struct.py::test_ok", 2, "A"),
            ("probe/w3_check.py", 3, "B"),
        ]

        r_mix = cli.dispatch_request(RpcRequestFrame(argv=("status",), cwd=".", attempt_id="s3"))
        assert "stale_tests: 2 (+1 local)" in r_mix.stdout
        assert "STALE TESTS (2):" in r_mix.stdout
        assert "tests/w1_e2e.py [pass, " in r_mix.stdout
        assert "new_tests/test_struct.py::test_ok [pass, " in r_mix.stdout
        assert "+1 unpublished local stale test(s) outside trunk dirs (pf status --all)" in r_mix.stdout

        r_mix_all = cli.dispatch_request(RpcRequestFrame(argv=("status", "--all"), cwd=".", attempt_id="s4"))
        assert "STALE TESTS (3):" in r_mix_all.stdout
        assert "probe/w3_check.py [pass, a1]" in r_mix_all.stdout

        rows = store.db.execute(
            "SELECT attempt_id, stale_artifacts_count, stale_tests_count FROM pf_stale_notice_events ORDER BY id ASC"
        ).fetchall()
        assert [(r["attempt_id"], int(r["stale_artifacts_count"]), int(r["stale_tests_count"])) for r in rows] == [
            ("s_art_all", 1, 0),
            ("s3", 0, 2),
            ("s4", 0, 2),
        ]

        # Publishing `probe/w3_check.py` promotes it to Tier A (`in_trunk=True`, `scope_rank == 0`).
        assert publish(store, "w1", "publish w3 check", ["probe/w3_check.py"], boundary=view).state == "published"
        rep_pub = eng.analyze()
        by_nid = {t.nodeid: t for t in rep_pub.stale_tests}
        assert by_nid["probe/w3_check.py"].in_trunk is True
        assert by_nid["probe/w3_check.py"].scope_rank == 0
        assert by_nid["probe/w3_check.py"].tier == "A"


def test_format_status_text_caps_tier_a_tests_at_10_plus_tier_b_footer() -> None:
    drift = InputDrift("src/lib.py", 1, 1, 2, 2)
    tier_a = tuple(
        StaleTestRecord(
            act_id="a1",
            framework="script",
            nodeid=f"tests/t_{i:02d}.py",
            file_path=f"tests/t_{i:02d}.py",
            last_status=TestCaseStatus.PASS,
            direct_drifts=(drift,),
            root_drifts=(drift,),
            in_trunk=True,
            in_trunk_dir=True,
        )
        for i in range(1, 12)
    )
    tier_b = (
        StaleTestRecord(
            act_id="a1",
            framework="script",
            nodeid="probe/priv.py",
            file_path="probe/priv.py",
            last_status=TestCaseStatus.PASS,
            direct_drifts=(drift,),
            root_drifts=(drift,),
            in_trunk=False,
            in_trunk_dir=False,
        ),
    )
    rep = StatusReport(
        session_id="w1",
        basis=1,
        trunk_head=1,
        drafts=(),
        staleness=StalenessReport(session_id="w1", stale_artifacts=(), stale_tests=(*tier_b, *tier_a)),
    )
    txt = format_status_text(rep, show_all=False)
    assert "stale_tests: 11 (+1 local)" in txt
    assert "STALE TESTS (11):" in txt
    assert "... (+1 more; run `pf status --all`)" in txt
    assert "+1 unpublished local stale test(s) outside trunk dirs (pf status --all)" in txt
    assert "probe/priv.py [" not in txt

    txt_all = format_status_text(rep, show_all=True)
    assert "STALE TESTS (12):" in txt_all
    assert "tests/t_11.py [" in txt_all
    assert "probe/priv.py [" in txt_all


# ---------------------------------------------------------------------------
# 11: WP-3 in-flight overlay for `pf run --check` & `[tests]` + temp exclusion
# ---------------------------------------------------------------------------


def test_e2e_wp3_inflight_overlay_pf_run_check_tests_policy_and_temp_exclusion(
    built_native_bins: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    """WP-3 live overlay handles `pf run --check`, `--timeout`, `[tests]` self-written temps, and pre/post edits."""
    pf_bin, pf_trace_bin = built_native_bins
    seed = _make_base_seed(
        tmp_path,
        pf_toml='[tests]\ninclude = ["tests/w1_e2e.py"]\n',
    )
    (seed / "work" / "argtmp").mkdir(parents=True)
    (seed / "data.txt").write_text("v1\n", encoding="utf-8")
    (seed / "gen.py").write_text("print('v2')\n", encoding="utf-8")
    (seed / "verify.py").write_text("from src.lib import LIMIT\nassert LIMIT == 40\n", encoding="utf-8")
    (seed / "verify_data.py").write_text("assert open('data.txt').read().strip() == 'v2'\n", encoding="utf-8")
    (seed / "tests" / "w1_e2e.py").write_text(
        "from src.lib import LIMIT\n"
        "assert LIMIT == 40\n"
        "open('work/argtmp/-dash', 'w').write('tmp-data\\n')\n"
        "assert open('work/argtmp/-dash').read().strip() == 'tmp-data'\n",
        encoding="utf-8",
    )

    with _dual_runner_fuse_env(tmp_path, seed) as env:
        mp: Path = env["mp"]
        rpc_runner: ValidationRunner = env["rpc_runner"]
        spy: _SpyRpcDispatcher = env["spy"]

        # 1) Baseline `pf run --check` -> mutate `src/lib.py` -> stale.
        r1 = _run_shell_in_env(
            env,
            pf_trace_bin,
            f"{shlex.quote(str(pf_bin))} run --check -- {shlex.quote(sys.executable)} verify.py",
        )
        assert r1["exit_code"] == 0, r1
        (mp / "src" / "lib.py").write_text("LIMIT = 40  # v2\n", encoding="utf-8")
        assert [t.nodeid for t in rpc_runner.check().staleness.stale_tests] == ["verify.py"]

        # 2) In-flight compound: `pf run --check -- python3 verify.py && pf check --json`
        #    (`u_pf` is non-terminal; `extract_explicit_check_unit_ids` MUST run on unfiltered exec_units!)
        spy.calls.clear()
        r2 = _run_shell_in_env(
            env,
            pf_trace_bin,
            f"{shlex.quote(str(pf_bin))} run --check -- {shlex.quote(sys.executable)} verify.py && {shlex.quote(str(pf_bin))} check --json",
        )
        assert r2["exit_code"] == 0, r2
        assert len(spy.calls) == 1
        assert spy.calls[0]["db_test_cases_during_rpc"] == 0
        assert spy.calls[0]["db_test_inputs_during_rpc"] == 0
        payload2 = json.loads(spy.calls[0]["stdout"])
        assert payload2["fresh"] is True
        assert payload2["stale_test_count"] == 0

        # 3) Mutate again, then verify `--timeout 10` in-flight overlay.
        (mp / "src" / "lib.py").write_text("LIMIT = 40  # v3\n", encoding="utf-8")
        spy.calls.clear()
        r3 = _run_shell_in_env(
            env,
            pf_trace_bin,
            f"{shlex.quote(str(pf_bin))} run --check --timeout 10 -- {shlex.quote(sys.executable)} verify.py && {shlex.quote(str(pf_bin))} check --json",
        )
        assert r3["exit_code"] == 0, r3
        payload3 = json.loads(spy.calls[0]["stdout"])
        assert payload3["fresh"] is True
        assert payload3["stale_test_count"] == 0

        # 4) `[tests]` self-written temp file created & deleted mid-command stays FRESH during live `pf check`!
        spy.calls.clear()
        r4 = _run_shell_in_env(
            env,
            pf_trace_bin,
            f"{shlex.quote(sys.executable)} tests/w1_e2e.py && rm -f work/argtmp/-dash && {shlex.quote(str(pf_bin))} check --json",
        )
        assert r4["exit_code"] == 0, r4
        payload4 = json.loads(spy.calls[0]["stdout"])
        assert payload4["fresh"] is True
        assert payload4["stale_test_count"] == 0

        # 5) Earlier-step input preserved + post-test mutation detected mid-command:
        #    `gen.py > data.txt && pf run --check -- verify_data.py && pf check --json` -> FRESH at v2;
        #    then `&& <mutate data.txt to v3> && pf check --json` -> STALE (`data.txt@v2 -> @v3`)!
        spy.calls.clear()
        cmd5 = (
            f"{shlex.quote(sys.executable)} gen.py > data.txt "
            f"&& {shlex.quote(str(pf_bin))} run --check -- {shlex.quote(sys.executable)} verify_data.py "
            f"&& {shlex.quote(str(pf_bin))} check --json "
            f"&& {shlex.quote(sys.executable)} -c \"open('data.txt', 'w').write('v3\\\\n')\" "
            f"&& {shlex.quote(str(pf_bin))} check --json"
        )
        r5 = _run_shell_in_env(env, pf_trace_bin, cmd5)
        assert r5["exit_code"] == 0, r5
        assert len(spy.calls) == 2
        payload5_pre = json.loads(spy.calls[0]["stdout"])
        assert payload5_pre["fresh"] is True
        assert payload5_pre["stale_test_count"] == 0

        payload5 = json.loads(spy.calls[1]["stdout"])
        assert payload5["fresh"] is False
        assert payload5["stale_test_count"] == 1
        assert payload5["stale_tests"][0]["nodeid"] == "verify_data.py"
        assert [
            (d["input_path"], d["built_from_version"], d["built_from_is_draft"], d["current_version"], d["is_draft"])
            for d in payload5["stale_tests"][0]["direct_drifts"]
        ] == [("data.txt", None, True, None, True)]
        drift = payload5["stale_tests"][0]["direct_drifts"][0]
        assert drift["built_from_pending"] and drift["pending"] and not drift["deleted"]


def test_self_written_temp_input_excluded_in_overlay_for_synthetic_o_rdwr(tmp_path: Path) -> None:
    """Unit check: `_overlay_in_flight_tests_in_tx` excludes self-written `O_RDWR` temp while keeping probes."""
    seed = _make_base_seed(tmp_path)
    (seed / "work").mkdir()
    (seed / "work" / "tmp.dat").write_text("seed\n", encoding="utf-8")
    (seed / "probe.sqlite").write_text("probe\n", encoding="utf-8")
    (seed / "verify.py").write_text("# check\n", encoding="utf-8")

    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="overlay-unit") as store:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=view)
        scope = rec.begin_activity("pf run --check -- python3 verify.py && pf check", ".")
        _write_via_view(view, "work/tmp.dat", "updated-in-unit\n")
        view.freeze_all()
        t_write = int(
            store.db.execute(
                "SELECT ts_ns FROM events WHERE session = 'w1' AND path = 'work/tmp.dat' ORDER BY id DESC LIMIT 1"
            ).fetchone()[0]
        )
        base_ns = max(scope.started_ns + 1000, t_write - 500_000)
        unit_end_ns = t_write + 1_000

        trace_path = tmp_path / "live.jsonl"
        events = [
            TraceEventFrame(kind=TraceEventKind.CMD_START, ts_ns=base_ns, pid=100, ppid=1, cmd="sh", cwd="/ws"),
            TraceEventFrame(
                kind=TraceEventKind.EXEC,
                ts_ns=base_ns + 10,
                pid=101,
                ppid=100,
                path="/bin/pf",
                cwd="/ws",
                extra={"unit_seq": 1, "argv": ["pf", "run", "--check", "--", "python3", "verify.py"]},
            ),
            TraceEventFrame(
                kind=TraceEventKind.EXEC,
                ts_ns=base_ns + 20,
                pid=101,
                ppid=100,
                path="/usr/bin/python3",
                cwd="/ws",
                extra={"unit_seq": 2, "argv": ["python3", "verify.py"]},
            ),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=base_ns + 30, pid=101, path="/ws/src/lib.py", mode=AccessMode.READ),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=base_ns + 40, pid=101, path="/ws/verify.py", mode=AccessMode.READ),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=base_ns + 50, pid=101, path="/ws/probe.sqlite", mode=AccessMode.READ_WRITE),
            TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=base_ns + 60, pid=101, path="/ws/work/tmp.dat", mode=AccessMode.READ_WRITE),
            TraceEventFrame(kind=TraceEventKind.PROC_EXIT, ts_ns=unit_end_ns, pid=101, exit_code=0),
        ]
        trace_path.write_text(
            "".join(json.dumps(ev.to_dict()) + "\n" for ev in events),
            encoding="utf-8",
        )

        entry = ActiveTraceEntry(
            store_path=db_path,
            session_id="w1",
            act_id=scope.act_id,
            cmd=scope.cmd,
            cwd=".",
            host_trace_path=trace_path,
            host_stdio_path=None,
            workspace_root="/ws",
            pre_snapshot=scope.pre_snapshot,
            started_ns=scope.started_ns,
        )
        rep = StalenessEngine(store, "w1").analyze(active_trace=entry, attempt_id=scope.act_id)
        # `work/tmp.dat` self-write excluded -> fresh; `probe.sqlite` kept at v1!
        assert rep.stale_tests == ()

        # Mutate `probe.sqlite` AFTER unit exited -> `verify.py` immediately becomes stale (`probe.sqlite` was preserved)!
        while time.time_ns() <= unit_end_ns:
            pass
        _write_via_view(view, "probe.sqlite", "probe-v2\n")
        view.freeze_all()
        rep2 = StalenessEngine(store, "w1").analyze(active_trace=entry, attempt_id=scope.act_id)
        assert [t.nodeid for t in rep2.stale_tests] == ["verify.py"]
        assert {d.input_path for d in rep2.stale_tests[0].direct_drifts} == {"probe.sqlite"}
