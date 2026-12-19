"""Unit and real-binary tests for deterministic `--skip-prefix` in C11 `pf-trace` and Python wiring."""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path
from typing import Any

import pytest

from pf_core.contracts import CONTAINER_TRACE_BIN, TraceEventKind
from pf_core.observer import (
    MAX_PF_TRACE_SKIP_PREFIXES,
    CommandObservation,
    ObservedCommandResult,
    RenameRecord,
    TimeoutBudget,
    build_pf_trace_argv,
    normalize_skip_prefixes,
    parse_trace_file,
    run_observed_command,
)
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_runner.host_loop import ContainerToolWorkspace, LocalToolWorkspace

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[2]
NATIVE_DIR = REPO_ROOT / "native"
PF_TRACE_BIN = NATIVE_DIR / "build" / "pf-trace"


@pytest.fixture(scope="module")
def built_pf_trace() -> Path:
    res = subprocess.run(
        ["make", "-C", str(NATIVE_DIR), "all"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"make failed:\nstdout={res.stdout}\nstderr={res.stderr}"
    assert PF_TRACE_BIN.is_file()
    return PF_TRACE_BIN


# ---------------------------------------------------------------------------
# C11 `pf-trace` CLI option validation & real binary behavior
# ---------------------------------------------------------------------------


def test_pf_trace_skip_prefix_cli_validation(built_pf_trace: Path, tmp_path: Path) -> None:
    hlp = subprocess.run([str(built_pf_trace), "--help"], capture_output=True, text=True, check=False)
    assert hlp.returncode == 0
    assert "--skip-prefix" in hlp.stdout

    # Missing argument
    missing = subprocess.run([str(built_pf_trace), "--skip-prefix"], capture_output=True, text=True, check=False)
    assert missing.returncode == 2

    # Relative path rejected
    rel = subprocess.run(
        [str(built_pf_trace), "--out", str(tmp_path / "rel.jsonl"), "--skip-prefix", "node_modules", "--", "true"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert rel.returncode == 2

    # Empty path rejected
    empty = subprocess.run(
        [str(built_pf_trace), "--out", str(tmp_path / "empty.jsonl"), "--skip-prefix", "", "--", "true"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert empty.returncode == 2

    # Up to 32 distinct prefixes (+ duplicates) succeed
    cmd_32: list[str] = [str(built_pf_trace), "--out", str(tmp_path / "max32.jsonl")]
    for idx in range(MAX_PF_TRACE_SKIP_PREFIXES):
        cmd_32.extend(["--skip-prefix", f"/tmp/pf_skip_{idx}/"])
    # Repeat an equivalent normalized prefix to verify deduplication does not exhaust the 32-slot budget
    cmd_32.extend(["--skip-prefix", "/tmp/./pf_skip_0///"])
    cmd_32.extend(["--", "true"])
    ok_32 = subprocess.run(cmd_32, capture_output=True, text=True, check=False)
    assert ok_32.returncode == 0, ok_32.stderr

    # 33rd distinct prefix rejected with exit code 2
    cmd_33: list[str] = [str(built_pf_trace), "--out", str(tmp_path / "max33.jsonl")]
    for idx in range(MAX_PF_TRACE_SKIP_PREFIXES + 1):
        cmd_33.extend(["--skip-prefix", f"/tmp/pf_skip_{idx}"])
    cmd_33.extend(["--", "true"])
    too_many = subprocess.run(cmd_33, capture_output=True, text=True, check=False)
    assert too_many.returncode == 2


def test_pf_trace_skip_prefix_open_unlink_rename_and_boundaries(
    built_pf_trace: Path,
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    nm = ws / "node_modules"
    nm_extra = ws / "node_modules_extra"
    cache = ws / ".cache"
    src = ws / "src"
    dist = ws / "dist"
    for d in (nm / "pkg", nm_extra / "pkg", cache, src, dist):
        d.mkdir(parents=True)

    (nm / "pkg" / "dep.js").write_text("dep\n", encoding="utf-8")
    (nm_extra / "pkg" / "keep.js").write_text("keep\n", encoding="utf-8")
    (src / "in.txt").write_text("hello\n", encoding="utf-8")

    # Executable script inside the skipped prefix: its `exec` and `proc_exit` MUST still be emitted.
    helper_bin = nm / "pkg" / "helper.sh"
    helper_bin.write_text(
        "#!/bin/sh\n"
        "set -eu\n"
        f"cat {nm / 'pkg' / 'dep.js'} > /dev/null\n"
        f"cat {src / 'in.txt'} > {dist / 'out.txt'}\n",
        encoding="utf-8",
    )
    helper_bin.chmod(helper_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    script = "\n".join(
        [
            "set -eu",
            # 1. Open/write/unlink inside skipped prefix -> MUST BE DROPPED
            f"cat {nm / 'pkg' / 'dep.js'} > /dev/null",
            f"echo tmp > {nm / 'pkg' / 'ephemeral.js'}",
            f"rm {nm / 'pkg' / 'ephemeral.js'}",
            # 2. Internal rename inside same skipped prefix -> MUST BE DROPPED
            f"echo a > {nm / 'pkg' / 'r_src.js'}",
            f"mv {nm / 'pkg' / 'r_src.js'} {nm / 'pkg' / 'r_dst.js'}",
            # 3. Rename between two different skipped prefixes -> BOTH match -> MUST BE DROPPED
            f"mv {nm / 'pkg' / 'r_dst.js'} {cache / 'moved_cache.js'}",
            f"rm {cache / 'moved_cache.js'}",
            # 4. Cross-boundary rename: inside -> outside -> MUST BE KEPT
            f"echo from_in > {nm / 'pkg' / 'export.tmp'}",
            f"mv {nm / 'pkg' / 'export.tmp'} {dist / 'exported.txt'}",
            # 5. Cross-boundary rename: outside -> inside -> MUST BE KEPT
            f"echo from_out > {src / 'to_skip.tmp'}",
            f"mv {src / 'to_skip.tmp'} {nm / 'pkg' / 'imported.txt'}",
            # 6. Strict path-boundary check: `/ws/node_modules_extra` MUST NOT match `/ws/node_modules`
            f"cat {nm_extra / 'pkg' / 'keep.js'} > /dev/null",
            f"echo extra > {nm_extra / 'pkg' / 'extra_tmp.js'}",
            f"mv {nm_extra / 'pkg' / 'extra_tmp.js'} {nm_extra / 'pkg' / 'extra_final.js'}",
            f"rm {nm_extra / 'pkg' / 'extra_final.js'}",
            # 7. Relative paths resolved from cwd inside skipped prefix vs escaping via `..`
            f"(cd {nm / 'pkg'} && cat dep.js > /dev/null && cat ../../src/in.txt > /dev/null)",
            # 8. Exec inside skipped prefix -> EXEC + PROC_EXIT MUST BE KEPT and causal lineage intact
            f"{helper_bin}",
        ]
    )

    trace_path = tmp_path / "skip_test.jsonl"
    res = run_observed_command(
        ["/bin/sh", "-c", script],
        host_trace_path=trace_path,
        trace_bin=built_pf_trace,
        attempt_id="att_skip_1",
        budget=TimeoutBudget(command_timeout_sec=20.0),
        workspace_root=ws,
        # Intentionally pass trailing slashes and redundant separators to test normalization
        skip_prefixes=[f"{nm}///", f"{cache}/"],
    )

    assert res.returncode == 0, res.stderr.decode("utf-8", errors="replace")
    assert res.observation.malformed_lines == 0

    events = res.events
    kinds = {ev.kind for ev in events}
    assert TraceEventKind.CMD_START in kinds
    assert TraceEventKind.CMD_END in kinds
    assert TraceEventKind.EXEC in kinds
    assert TraceEventKind.PROC_EXIT in kinds

    nm_str = os.fspath(nm)
    cache_str = os.fspath(cache)

    def _under(path: str | None, prefix: str) -> bool:
        if path is None:
            return False
        return path == prefix or path.startswith(prefix + "/")

    # No OPEN or UNLINK event may be emitted for any path under skipped prefixes
    for ev in events:
        if ev.kind in (TraceEventKind.OPEN, TraceEventKind.UNLINK):
            assert not _under(ev.path, nm_str), f"unexpected {ev.kind} inside node_modules: {ev}"
            assert not _under(ev.path, cache_str), f"unexpected {ev.kind} inside .cache: {ev}"
        elif ev.kind == TraceEventKind.RENAME:
            assert not (
                (_under(ev.path, nm_str) or _under(ev.path, cache_str))
                and (_under(ev.dst_path, nm_str) or _under(ev.dst_path, cache_str))
            ), f"unexpected both-skipped RENAME: {ev}"

    # Cross-boundary renames (both directions) MUST be preserved
    assert RenameRecord("node_modules/pkg/export.tmp", "dist/exported.txt") in res.observation.renamed_paths
    assert RenameRecord("src/to_skip.tmp", "node_modules/pkg/imported.txt") in res.observation.renamed_paths

    # Sibling `/ws/node_modules_extra` MUST NOT be filtered
    assert "node_modules_extra/pkg/keep.js" in res.observation.read_paths
    assert "node_modules_extra/pkg/extra_tmp.js" in res.observation.write_paths
    assert (
        RenameRecord("node_modules_extra/pkg/extra_tmp.js", "node_modules_extra/pkg/extra_final.js")
        in res.observation.renamed_paths
    )
    assert "node_modules_extra/pkg/extra_final.js" in res.observation.unlinked_paths

    # EXEC inside skipped prefix MUST be kept and exact causal lineage must connect src/in.txt -> dist/out.txt
    assert "node_modules/pkg/helper.sh" in res.observation.exec_paths
    assert "src/in.txt" in res.observation.read_paths
    assert "dist/out.txt" in res.observation.write_paths
    assert "src/in.txt" in res.observation.artifact_causal_inputs_map.get("dist/out.txt", ())


def test_pf_trace_skip_prefix_root_keeps_lifecycle_and_exec(
    built_pf_trace: Path,
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws_root"
    ws.mkdir()
    target = ws / "file.txt"
    trace_path = tmp_path / "skip_root.jsonl"

    proc = subprocess.run(
        [
            str(built_pf_trace),
            "--out",
            str(trace_path),
            "--attempt-id",
            "att_skip_root",
            "--skip-prefix",
            "///",
            "--",
            "/bin/sh",
            "-c",
            f"echo hi > {target} && mv {target} {ws / 'moved.txt'} && rm {ws / 'moved.txt'}",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    parsed = parse_trace_file(trace_path)
    assert parsed.malformed_lines == 0
    kinds = {ev.kind for ev in parsed.events}
    assert TraceEventKind.CMD_START in kinds
    assert TraceEventKind.CMD_END in kinds
    assert TraceEventKind.EXEC in kinds
    assert TraceEventKind.PROC_EXIT in kinds
    assert TraceEventKind.OPEN not in kinds
    assert TraceEventKind.RENAME not in kinds
    assert TraceEventKind.UNLINK not in kinds


# ---------------------------------------------------------------------------
# Python wiring tests: observer.py, validation.py, host_loop.py
# ---------------------------------------------------------------------------


def test_normalize_skip_prefixes_and_build_pf_trace_argv() -> None:
    assert normalize_skip_prefixes(()) == ()
    assert normalize_skip_prefixes(None) == ()
    assert normalize_skip_prefixes(
        [
            "/app/node_modules/",
            "/app/node_modules///",
            "/app/./node_modules",
            "//app/.venv/",
            "///",
            Path("/app/build/"),
        ]
    ) == ("/app/node_modules", "/app/.venv", "/", "/app/build")

    # Reject single string / Path to prevent accidental char-by-char iteration
    with pytest.raises(TypeError):
        normalize_skip_prefixes("/app/node_modules")
    with pytest.raises(TypeError):
        normalize_skip_prefixes(Path("/app/node_modules"))  # type: ignore[arg-type]

    # Reject relative, empty, NUL, or >32 distinct prefixes
    with pytest.raises(ValueError):
        normalize_skip_prefixes(["node_modules"])
    with pytest.raises(ValueError):
        normalize_skip_prefixes([""])
    with pytest.raises(ValueError):
        normalize_skip_prefixes(["/app/bad\x00dir"])
    with pytest.raises(ValueError):
        normalize_skip_prefixes([f"/tmp/p{i}" for i in range(MAX_PF_TRACE_SKIP_PREFIXES + 1)])

    # Backwards-compatible default emits no --skip-prefix flags
    default_argv = build_pf_trace_argv(["/bin/sh", "-c", "true"], out_path="/tmp/t.jsonl")
    assert "--skip-prefix" not in default_argv

    argv = build_pf_trace_argv(
        ["/bin/sh", "-c", "npm test"],
        out_path="/tmp/t.jsonl",
        attempt_id="att_py",
        skip_prefixes=["/app/node_modules/", "/app/.venv///", "/app/node_modules"],
    )
    assert argv == [
        CONTAINER_TRACE_BIN,
        "--out",
        "/tmp/t.jsonl",
        "--attempt-id",
        "att_py",
        "--skip-prefix",
        "/app/node_modules",
        "--skip-prefix",
        "/app/.venv",
        "--",
        "/bin/sh",
        "-c",
        "npm test",
    ]


def test_validation_runner_forwards_trace_skip_prefixes(
    built_pf_trace: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    (ws / "node_modules").mkdir(parents=True)
    (ws / "src").mkdir(parents=True)
    (ws / "node_modules" / "skip.js").write_text("skip\n", encoding="utf-8")
    (ws / "src" / "keep.py").write_text("keep\n", encoding="utf-8")

    with Store.initialize(tmp_path / "state" / "store.sqlite3", ws, origin="unit") as store:
        store.dispatch("s1", worker_id="w1")
        store.dispatch("s_mock", worker_id="w2")
        store.dispatch("s_real", worker_id="w3")

        with pytest.raises(ValueError):
            ValidationRunner(store, "s1", ws, trace_skip_prefixes=["relative/path"])

        # Default is empty tuple (100% backwards compatible)
        runner_default = ValidationRunner(store, "s1", ws, trace_bin=built_pf_trace)
        assert runner_default.trace_skip_prefixes == ()

        # 1. Verify exact kwarg forwarding to run_observed_command
        captured: dict[str, Any] = {}

        def _fake_run_observed(*args: Any, **kwargs: Any) -> ObservedCommandResult:
            captured["args"] = args
            captured["kwargs"] = kwargs
            return ObservedCommandResult(
                returncode=0,
                stdout=b"ok\n",
                stderr=b"",
                observation=CommandObservation(attempt_id=kwargs.get("attempt_id"), exit_code=0, duration_ms=1),
                events=(),
            )

        runner_mock = ValidationRunner(
            store,
            "s_mock",
            ws,
            trace_bin=built_pf_trace,
            trace_skip_prefixes=[f"{ws / 'node_modules'}/", f"{ws / '.cache'}///"],
        )
        assert runner_mock.trace_skip_prefixes == (os.fspath(ws / "node_modules"), os.fspath(ws / ".cache"))
        monkeypatch.setattr("pf_core.validation.run_observed_command", _fake_run_observed)
        res_mock = runner_mock.run("echo ok")
        assert res_mock.returncode == 0
        assert captured["kwargs"]["skip_prefixes"] == (os.fspath(ws / "node_modules"), os.fspath(ws / ".cache"))

        # 2. End-to-end real pf-trace execution via ValidationRunner
        monkeypatch.undo()
        runner_real = ValidationRunner(
            store,
            "s_real",
            ws,
            trace_bin=built_pf_trace,
            trace_skip_prefixes=[ws / "node_modules"],
        )
        res_real = runner_real.run(
            f"cat {ws / 'node_modules' / 'skip.js'} > /dev/null && cat {ws / 'src' / 'keep.py'}"
        )
        assert res_real.returncode == 0
        read_paths = {r.path for r in res_real.activity.reads}
        assert "src/keep.py" in read_paths
        assert "node_modules/skip.js" not in read_paths


def test_host_loop_container_and_local_workspace_forward_trace_skip_prefixes(
    built_pf_trace: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. ContainerToolWorkspace argv forwarding (mocking docker inspect + shell probe + run_observed_command)
    fake_inspect = json.dumps(
        [
            {
                "Id": "cid1234567890",
                "State": {"Running": True},
                "HostConfig": {"Privileged": False},
                "Config": {"Env": [], "User": "root"},
                "Mounts": [],
            }
        ]
    ).encode("utf-8")

    def _fake_subprocess_run(argv: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        if argv[:3] == ["docker", "inspect", "--type=container"]:
            return subprocess.CompletedProcess(argv, 0, stdout=fake_inspect, stderr=b"")
        return subprocess.CompletedProcess(argv, 0, stdout="/bin/sh\n", stderr="")

    monkeypatch.setattr("pf_runner.host_loop.subprocess.run", _fake_subprocess_run)

    with pytest.raises(ValueError):
        ContainerToolWorkspace(
            "test-container",
            workdir="/workspace",
            host_trace_dir=tmp_path / "traces",
            trace_skip_prefixes=["relative/dir"],
        )

    cws = ContainerToolWorkspace(
        "test-container",
        workdir="/workspace",
        host_trace_dir=tmp_path / "traces",
        trace_skip_prefixes=["/workspace/node_modules/", "/workspace/.venv///"],
    )

    captured_container: dict[str, Any] = {}

    def _fake_obs(*args: Any, **kwargs: Any) -> ObservedCommandResult:
        captured_container["args"] = args
        captured_container["kwargs"] = kwargs
        return ObservedCommandResult(
            returncode=0,
            stdout=b"container-ok\n",
            stderr=b"",
            observation=CommandObservation(attempt_id=kwargs.get("attempt_id"), exit_code=0, duration_ms=5),
            events=(),
        )

    monkeypatch.setattr("pf_runner.host_loop.run_observed_command", _fake_obs)
    out = cws.call("bash", {"command": "echo container-ok"})
    assert out["exit_code"] == 0
    assert captured_container["kwargs"]["skip_prefixes"] == ("/workspace/node_modules", "/workspace/.venv")

    # Verify run_observed_command wires skip_prefixes all the way into Popen full_argv
    captured_popen_argv: list[str] = []

    class _FakePopen:
        def __init__(self, argv: list[str], **kwargs: Any) -> None:
            captured_popen_argv.extend(argv)
            self.stdout = open(os.devnull, "rb")  # noqa: SIM115
            self.stderr = open(os.devnull, "rb")  # noqa: SIM115
            self.stdin = None
            self.returncode = 0

        def poll(self) -> int:
            return 0

        def wait(self, timeout: float | None = None) -> int:
            return 0

    monkeypatch.setattr("pf_core.observer.subprocess.Popen", _FakePopen)
    run_observed_command(
        ["/bin/sh", "-c", "true"],
        host_trace_path=tmp_path / "obs_argv.jsonl",
        container_trace_path="/e2e_workspace/pf-trace/obs_argv.jsonl",
        exec_prefix=["docker", "exec", "-i", "cid123"],
        skip_prefixes=["/workspace/node_modules/", "/workspace/.cache"],
    )
    assert "--skip-prefix" in captured_popen_argv
    skip_idx = captured_popen_argv.index("--skip-prefix")
    assert captured_popen_argv[skip_idx : skip_idx + 4] == [
        "--skip-prefix",
        "/workspace/node_modules",
        "--skip-prefix",
        "/workspace/.cache",
    ]

    # 2. LocalToolWorkspace real pf-trace execution
    monkeypatch.undo()
    ws = tmp_path / "local_ws"
    (ws / "node_modules").mkdir(parents=True)
    (ws / "src").mkdir(parents=True)
    (ws / "node_modules" / "ignored.js").write_text("ignored\n", encoding="utf-8")
    (ws / "src" / "kept.py").write_text("kept\n", encoding="utf-8")
    local_trace_dir = tmp_path / "local_traces"

    with pytest.raises(ValueError):
        LocalToolWorkspace(ws, trace_bin=built_pf_trace, trace_dir=local_trace_dir, trace_skip_prefixes=["bad"])

    lws = LocalToolWorkspace(
        ws,
        trace_bin=built_pf_trace,
        trace_dir=local_trace_dir,
        trace_skip_prefixes=[f"{ws / 'node_modules'}/"],
    )
    local_res = lws.call("bash", {"command": "cat node_modules/ignored.js > /dev/null && cat src/kept.py"})
    assert local_res["exit_code"] == 0
    assert "kept" in local_res["output"]

    trace_files = list(local_trace_dir.glob("*.jsonl"))
    assert len(trace_files) == 1
    parsed = parse_trace_file(trace_files[0])
    open_paths = {ev.path for ev in parsed.events if ev.kind == TraceEventKind.OPEN}
    assert os.fspath(ws / "src" / "kept.py") in open_paths
    assert os.fspath(ws / "node_modules" / "ignored.js") not in open_paths
