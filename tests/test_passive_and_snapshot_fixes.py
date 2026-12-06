"""Unit and integration tests for Tier-2 compaction snapshot callbacks and PF `bash` passive notices."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import threading
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from pf_core.activity import ActivityRecorder
from pf_core.cli import PFCliDispatcher
from pf_core.contracts import PassiveNoticeKind, RpcRequestFrame
from pf_core.dead_ends import discard
from pf_core.observer import CommandObservation
from pf_core.publication import publish
from pf_core.queries import FileQueries, is_pure_control_plane_command
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_core.view import View
from pf_runner.board import BoardService
from pf_runner.compaction import COMPACTION_SECTION_TITLES, compact_tier2
from pf_runner.git_runtime import GitRuntime
from pf_runner.host_archive import archive, encode
from pf_runner.host_provider import Provider
from pf_runner.pf_runtime import PFAnnotatedToolWorkspace, PFRuntime, PFWorkerHandle, _LockedDispatcher


def _make_store(tmp_path: Path, files: dict[str, str | bytes]) -> tuple[Store, Path]:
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
    store = Store.initialize(db_path, seed, origin="test:passive-and-snapshot")
    return store, db_path


def _write_via_view(view: View, rel: str, content: str | bytes) -> None:
    raw = content.encode("utf-8") if isinstance(content, str) else content
    pid = os.getpid()
    try:
        view.node(rel)
        exists = True
    except OSError:
        exists = False
    if not exists:
        parts = rel.split("/")[:-1]
        cur = ""
        for p in parts:
            cur = f"{cur}/{p}" if cur else p
            try:
                view.node(cur)
            except OSError:
                view.create(cur, stat.S_IFDIR | 0o755, pid)
        fh = view.create(rel, stat.S_IFREG | 0o644, pid)
    else:
        fh = view.open(rel, os.O_WRONLY | os.O_TRUNC, pid)
    view.write(fh, raw, 0, pid)
    view.release(fh, pid)


def _mock_compaction_summary() -> str:
    return "\n\n".join(
        [
            "## 当前目标与子单\n- Complete biped walk controller",
            "## 关键发现与已验证进展\n- submission/biped_core.py passes smoke check",
            "## 已排除的死胡同与失败路径\n- Euler dt=0.05 diverged",
            "## 文件变更与关键版本句柄\n- submission/biped_core.py@v2",
            "## 下一步行动计划\n- Run integration verification",
        ]
    )


def _mock_transport(_prov: Provider, _sid: str, _body: str, observed: dict[str, Any]) -> dict[str, Any]:
    observed["http_status"] = 200
    observed["done"] = True
    observed["finish"] = "stop"
    observed["usage"] = {
        "prompt_tokens": 1200,
        "completion_tokens": 200,
        "prompt_tokens_details": {"cached_tokens": 0},
    }
    return {"role": "assistant", "content": _mock_compaction_summary()}


def _make_sample_messages() -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": "SYSTEM_PROMPT"},
        {"role": "user", "content": "Solve task"},
        {
            "role": "assistant",
            "content": "Checking workspace",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "bash", "arguments": json.dumps({"command": "ls"})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": encode({"exit_code": 0, "output": "submission\n"})},
    ]


class _FakeTracedInnerWorkspace:
    """In-process stand-in for `ContainerToolWorkspace` backed by a real PF `ActivityRecorder` + `View`."""

    def __init__(self, store: Store, session_id: str, view: View, workdir: str = "/app") -> None:
        self.identity = {"container": f"fake-{session_id}", "workdir": workdir}
        self._store = store
        self._session_id = session_id
        self._view = view
        self._workdir = workdir
        self._recorder = ActivityRecorder(store, session_id, boundary=view)
        self._planned: list[dict[str, Any]] = []

    def queue_bash(
        self,
        *,
        reads: tuple[str, ...] = (),
        writes: dict[str, str | bytes] | None = None,
        exit_code: int = 0,
        stdout: str = "",
        stderr: str = "",
        timeout: bool = False,
        error: str | None = None,
    ) -> None:
        self._planned.append(
            {
                "reads": reads,
                "writes": writes or {},
                "exit_code": exit_code,
                "stdout": stdout,
                "stderr": stderr,
                "timeout": timeout,
                "error": error,
            }
        )

    def compaction_status(self) -> str:
        return ""

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name != "bash":
            return {"ok": True}
        plan = self._planned.pop(0) if self._planned else {"reads": (), "writes": {}, "exit_code": 0}
        if plan.get("error"):
            return {"error": plan["error"]}
        cmd = str(arguments.get("command") or "")
        scope = self._recorder.begin_activity(cmd, ".")
        for rel, content in plan.get("writes", {}).items():
            _write_via_view(self._view, rel, content)
        obs = CommandObservation(
            attempt_id=scope.act_id,
            cmd=cmd,
            read_paths=tuple(plan.get("reads", ())),
            write_paths=tuple(plan.get("writes", {}).keys()),
            exit_code=int(plan.get("exit_code", 0)),
            duration_ms=12,
        )
        self._recorder.finish_activity(
            scope,
            observation=obs,
            exit_code=int(plan.get("exit_code", 0)),
            duration_ms=12,
            workspace_root=self._workdir,
            stdout=str(plan.get("stdout", "")),
            stderr=str(plan.get("stderr", "")),
        )
        receipt: dict[str, Any] = {
            "exit_code": int(plan.get("exit_code", 0)),
            "output": str(plan.get("stdout", "")) + str(plan.get("stderr", "")),
            "bytes": len(str(plan.get("stdout", "")) + str(plan.get("stderr", ""))),
            "truncated": False,
            "duration_ms": 12,
            "act_id": scope.act_id,
        }
        if plan.get("timeout"):
            receipt["timeout"] = True
        return receipt


# ---------------------------------------------------------------------------
# Issue 1: Tier-2 Compaction Workspace Snapshot Callbacks (Git & PF Arms)
# ---------------------------------------------------------------------------


def test_git_runtime_compaction_snapshot_and_tier2_end_to_end(tmp_path: Path) -> None:
    wt_root = tmp_path / "git-state" / "worktrees"
    wt = wt_root / "w1"
    wt.mkdir(parents=True)

    subprocess.run(["git", "init", "-q", "-b", "worker/w1"], cwd=wt, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=wt, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=wt, check=True)
    (wt / "biped_core.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "biped_core.py"], cwd=wt, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "seed"], cwd=wt, check=True)

    # Create tracked modification + untracked file to appear in `git status -s`.
    (wt / "biped_core.py").write_text("x = 2\n", encoding="utf-8")
    (wt / "gen_walk.py").write_text("def walk(): pass\n", encoding="utf-8")

    board = BoardService(tmp_path / "board.sqlite3")
    task, _ = board.post_task("Implement gait generator", worker_id="w1")
    board.claim_task(task.id, worker_id="w1")

    git_rt = GitRuntime.__new__(GitRuntime)
    git_rt.worktrees_root = wt_root
    git_rt.board = board

    snap = git_rt.compaction_snapshot("w1")
    assert "[Arm: git]" in snap
    assert "### git status -s" in snap
    assert "biped_core.py" in snap
    assert "gen_walk.py" in snap
    assert "### board list" in snap
    assert "Implement gait generator" in snap
    assert "callback failed" not in snap
    assert "TypeError" not in snap

    # Verify end-to-end inside `compact_tier2`!
    provider = Provider.opencode_deepseek_v41_flash(compact_threshold_tokens=64_000)
    with archive(tmp_path / "sess_git") as db_git:
        res = compact_tier2(
            _make_sample_messages(),
            provider,
            session_id="w1-git",
            db=db_git,
            snapshot_callback=lambda: git_rt.compaction_snapshot("w1"),
            transport=_mock_transport,
        )

    assert "[Arm: git]" in res.workspace_snapshot
    assert "### git status -s" in res.workspace_snapshot
    assert "biped_core.py" in res.workspace_snapshot
    assert "### board list" in res.workspace_snapshot
    assert "Implement gait generator" in res.workspace_snapshot
    assert "workspace snapshot callback failed" not in res.workspace_snapshot
    assert res.workspace_snapshot in res.messages[1]["content"]
    for title in COMPACTION_SECTION_TITLES:
        assert f"## {title}" in res.messages[1]["content"]


def test_pf_runtime_compaction_snapshot_thread_safety_bounding_and_tier2_end_to_end(tmp_path: Path) -> None:
    store, db_path = _make_store(
        tmp_path,
        {
            "submission/biped_core.py": "def step(x):\n    return x + 1\n",
            "submission/gen_walk.py": "def walk():\n    return 0\n",
        },
    )
    rpc_store = Store(db_path)
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")

        # Create a draft in w1 and a peer update from w2 so `pf status` has rich content.
        v1 = View(store, "w1")
        _write_via_view(v1, "submission/biped_core.py", "def step(x):\n    return x + 42\n")

        v2 = View(store, "w2")
        _write_via_view(v2, "submission/gen_walk.py", "def walk():\n    return 99\n")
        assert publish(store, "w2", "Tune walk gain", ["submission/gen_walk.py"]).state == "published"

        ws_dir = tmp_path / "ws-w1"
        ws_dir.mkdir()
        rpc_runner = ValidationRunner(rpc_store, "w1", ws_dir, boundary=v1)
        dispatcher = _LockedDispatcher(PFCliDispatcher(rpc_runner))

        board = BoardService(tmp_path / "board.sqlite3")
        task, _ = board.post_task("Verify contact dynamics", worker_id="w1")
        board.claim_task(task.id, worker_id="w1")

        pf_rt = PFRuntime.__new__(PFRuntime)
        pf_rt._lock = threading.RLock()
        pf_rt.board = board
        pf_rt._workers = {
            "w1": PFWorkerHandle(
                worker_id="w1",
                session_id="w1",
                mountpoint=ws_dir,
                mounted=MagicMock(),
                container=MagicMock(),
                container_name="c-pf-w1",
                workspace=MagicMock(),
                compaction_snapshot=lambda: pf_rt.compaction_snapshot("w1"),
                tool_store=store,
                rpc_store=rpc_store,
                rpc_runner=rpc_runner,
                rpc_lock=dispatcher.lock,
            )
        }

        snap = pf_rt.compaction_snapshot("w1")
        assert "[Arm: pf]" in snap
        assert "### pf status" in snap
        assert "session: w1" in snap
        assert "submission/biped_core.py@v2" in snap
        assert "### board list" in snap
        assert "Verify contact dynamics" in snap
        assert "callback failed" not in snap
        assert "TypeError" not in snap

        # Verify thread safety: concurrent `compaction_snapshot` + `_LockedDispatcher` RPC calls on `rpc_store`.
        errors: list[BaseException] = []

        def _rpc_loop() -> None:
            try:
                for _ in range(15):
                    resp = dispatcher.dispatch_request(RpcRequestFrame(argv=("status",), cwd=".", session_id="w1"))
                    assert resp.exit_code == 0
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        def _snap_loop() -> None:
            try:
                for _ in range(15):
                    out = pf_rt.compaction_snapshot("w1")
                    assert "[Arm: pf]" in out
                    assert "session: w1" in out
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        t_rpc = threading.Thread(target=_rpc_loop)
        t_snap = threading.Thread(target=_snap_loop)
        t_rpc.start()
        t_snap.start()
        t_rpc.join(timeout=15.0)
        t_snap.join(timeout=15.0)
        assert not errors

        # Verify end-to-end inside `compact_tier2`!
        provider = Provider.opencode_deepseek_v41_flash(compact_threshold_tokens=64_000)
        with archive(tmp_path / "sess_pf") as db_pf:
            res = compact_tier2(
                _make_sample_messages(),
                provider,
                session_id="w1-pf",
                db=db_pf,
                snapshot_callback=pf_rt._workers["w1"].compaction_snapshot,
                transport=_mock_transport,
            )

        assert "[Arm: pf]" in res.workspace_snapshot
        assert "### pf status" in res.workspace_snapshot
        assert "submission/biped_core.py@v2" in res.workspace_snapshot
        assert "### board list" in res.workspace_snapshot
        assert "Verify contact dynamics" in res.workspace_snapshot
        assert "workspace snapshot callback failed" not in res.workspace_snapshot

        # Verify large status output is cleanly bounded and never crashes.
        big_runner = MagicMock()
        big_report = MagicMock()
        big_report.session_id = "w1"
        big_report.basis = 1
        big_report.trunk_head = 1
        big_report.behind_trunk = False
        big_report.drafts = ()
        big_report.conflicts = ()
        big_report.peer_updates = ()
        big_report.other_peer_updates_count = 0
        big_report.in_flight_peers = ()
        big_report.recent_dead_ends = ()
        big_report.draft_evolution = {}
        big_report.staleness = MagicMock(stale_artifacts=(), stale_commands=(), stale_tests=())
        big_report.recent_activities = ()
        big_runner.status.return_value = big_report
        pf_rt._workers["w1"].rpc_runner = big_runner

        # Simulate oversized board list output -> bounded output.
        for i in range(250):
            board.post_task(f"Bulk task #{i} " + ("x" * 60), worker_id="w1")
        bounded_snap = pf_rt.compaction_snapshot("w1")
        assert "[Arm: pf]" in bounded_snap
        assert "[truncated " in bounded_snap
        assert len(bounded_snap) < 18_000
    finally:
        rpc_store.close()
        store.close()


# ---------------------------------------------------------------------------
# Issue 2: PF Passive Notices (`pf_context`) for Traced `bash` Tool Calls
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cmd", "expected"),
    [
        ("", True),
        ("   ", True),
        ("pf", True),
        ("pf status", True),
        ("pf status --json", True),
        ("pf sync", True),
        ("pf publish submission/biped_core.py -m 'add core'", True),
        ("pf discard submission/solve.py -m 'Euler diverged'", True),
        ("pf log submission/biped_core.py --dead-ends", True),
        ("pf show d1", True),
        ("pf diff submission/biped_core.py", True),
        ("pf impact", True),
        ("pf check", True),
        ("pf note submission/biped_core.py 'line1\nline2'", True),
        ("board list", True),
        ("board claim t1", True),
        ("board done t1", True),
        ("board note t1 '>50% done; passing'", True),
        ("cd /app && pf sync && board list", True),
        ("pf status 2>&1", True),
        ("pf sync >/dev/null 2>&1", True),
        ("PF_SESSION_ID=w2 /e2e_workspace/bin/pf sync", True),
        ("env PF_SESSION_ID=w2 pf status", True),
        ("pf sync\nboard list", True),
        # Non-control-plane / workspace-touching commands MUST NOT be skipped:
        ("cat submission/biped_core.py", False),
        ("python3 submission/solve.py", False),
        ("cat > submission/foo.py <<'EOF'\nprint(1)\nEOF", False),
        ("pf sync && cat submission/biped_core.py", False),
        ("cat submission/biped_core.py && pf status", False),
        ("pf sync\npython3 submission/solve.py", False),
        ("pf show submission/biped_core.py@v1 > submission/copy.py", False),
        ("pf run python3 submission/solve.py", False),
        ("pf run -- pytest", False),
        ("pf publish $(cat files.txt) -m 'x'", False),
        ("pf status | tee status.txt", False),
        ("cd /app", False),
    ],
)
def test_is_pure_control_plane_command(cmd: str, expected: bool) -> None:
    assert is_pure_control_plane_command(cmd) is expected


def test_pf_annotated_bash_delivers_all_four_passive_channels_once_per_target(tmp_path: Path) -> None:
    store, _ = _make_store(
        tmp_path,
        {
            "submission/biped_core.py": "def step(x):\n    return x + 1\n",
            "submission/gen_walk.py": "def generate_walk():\n    return [0.0]\n",
            "submission/solve.py": "def solve(dt):\n    return 1.0 / dt\n",
            "submission/in_flight.py": "def draft_fn():\n    return 1\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        q1 = FileQueries(store, "w1")

        # 1. Peer update on `submission/biped_core.py` (published by w1 with explicit note).
        _write_via_view(v1, "submission/biped_core.py", "def step(x):\n    return x + 42\n")
        q1.note("submission/biped_core.py", "Keep step offset at +42")
        assert publish(store, "w1", "Update step offset", ["submission/biped_core.py"]).state == "published"

        # 2. Explicit `file_note` on baseline version of `submission/gen_walk.py` (no new pub).
        q1.note("submission/gen_walk.py", "Walk cycle must stay 200Hz")

        # 3. Noted `dead_end` on `submission/solve.py` (and a silent discard that must NOT fire).
        _write_via_view(v1, "submission/solve.py", "def solve(dt):\n    return 0\n")
        assert discard(store, "w1", ["submission/solve.py"], note="").discarded is True
        _write_via_view(v1, "submission/solve.py", "def solve(dt):\n    return 1.0 / 0.0\n")
        d_noted = discard(store, "w1", ["submission/solve.py"], note="RK4 exploded at dt=0.05")
        assert d_noted.discarded is True and d_noted.record is not None

        # 4. Read-only `in_flight` edit by w1 on `submission/in_flight.py` (must NOT leak draft secret!).
        secret = "TOP_SECRET_UNPUBLISHED_DRAFT_9911"
        _write_via_view(v1, "submission/in_flight.py", f"def draft_fn():\n    # {secret}\n    return 777\n")

        inner_w2 = _FakeTracedInnerWorkspace(store, "w2", v2, workdir="/app")
        ws_w2 = PFAnnotatedToolWorkspace(inner_w2, store, "w2", "/app")

        # Pure control-plane bash commands must be skipped and MUST NOT consume deliveries.
        inner_w2.queue_bash(reads=("submission/biped_core.py",))
        r_ctrl = ws_w2.call("bash", {"command": "pf status"})
        assert "pf_context" not in r_ctrl

        inner_w2.queue_bash(reads=("submission/biped_core.py",))
        r_board = ws_w2.call("bash", {"command": "board list"})
        assert "pf_context" not in r_board

        # Channel 1a: `peer_update` delivered on `bash` read (`cat submission/biped_core.py`).
        inner_w2.queue_bash(reads=("submission/biped_core.py",), stdout="def step(x):\n")
        r_peer_1 = ws_w2.call("bash", {"command": "cat submission/biped_core.py"})
        assert "pf_context" in r_peer_1
        assert list(r_peer_1.keys())[0] == "pf_context"
        assert "! peer update: submission/biped_core.py@v2" in r_peer_1["pf_context"]
        assert "Keep step offset at +42" in r_peer_1["pf_context"]

        # Repeat `bash` command on same file -> strict once-per-target deduplication (ZERO duplicate firing!).
        inner_w2.queue_bash(reads=("submission/biped_core.py",), stdout="def step(x):\n")
        r_peer_2 = ws_w2.call("bash", {"command": "cat submission/biped_core.py"})
        assert "pf_context" not in r_peer_2

        # Channel 1b: `file_note` delivered on `bash` write (`cat > submission/gen_walk.py ...`).
        inner_w2.queue_bash(
            writes={"submission/gen_walk.py": "def generate_walk():\n    return [1.0]\n"},
        )
        r_note_1 = ws_w2.call("bash", {"command": "cat > submission/gen_walk.py <<'EOF'\ndef generate_walk():\n    return [1.0]\nEOF"})
        assert "pf_context" in r_note_1
        assert "note: submission/gen_walk.py@v1" in r_note_1["pf_context"]
        assert "Walk cycle must stay 200Hz" in r_note_1["pf_context"]

        # Repeat `bash` read/write -> ZERO duplicate firing!
        inner_w2.queue_bash(reads=("submission/gen_walk.py",))
        r_note_2 = ws_w2.call("bash", {"command": "python3 submission/gen_walk.py"})
        assert "pf_context" not in r_note_2

        # Channel 2: `dead_end` delivered even when `bash` command exits non-zero (`exit_code=1`)!
        inner_w2.queue_bash(
            reads=("submission/solve.py",),
            exit_code=1,
            stderr="ZeroDivisionError\n",
        )
        r_de_1 = ws_w2.call("bash", {"command": "python3 submission/solve.py"})
        assert r_de_1["exit_code"] == 1
        assert "pf_context" in r_de_1
        assert f"! dead-end {d_noted.record.dead_end_id}" in r_de_1["pf_context"]
        assert "RK4 exploded at dt=0.05" in r_de_1["pf_context"]
        assert "d1" not in r_de_1["pf_context"]  # Silent discard d1 never triggers!

        # Repeat failing `bash` command -> ZERO duplicate firing!
        inner_w2.queue_bash(reads=("submission/solve.py",), exit_code=1, stderr="ZeroDivisionError\n")
        r_de_2 = ws_w2.call("bash", {"command": "python3 submission/solve.py"})
        assert "pf_context" not in r_de_2

        # Channel 3: `in_flight` delivered on `bash` read with ZERO draft content leak!
        inner_w2.queue_bash(reads=("submission/in_flight.py",))
        r_inf_1 = ws_w2.call("bash", {"command": "cat submission/in_flight.py"})
        assert "pf_context" in r_inf_1
        assert "in-flight:" in r_inf_1["pf_context"]
        assert "w1" in r_inf_1["pf_context"]
        assert "submission/in_flight.py" in r_inf_1["pf_context"]
        assert secret not in r_inf_1["pf_context"]
        assert "777" not in r_inf_1["pf_context"]

        # Repeat `bash` write on same file -> ZERO duplicate firing!
        inner_w2.queue_bash(writes={"submission/in_flight.py": "def draft_fn():\n    return 2\n"})
        r_inf_2 = ws_w2.call("bash", {"command": "cat > submission/in_flight.py <<'EOF'\ndef draft_fn():\n    return 2\nEOF"})
        assert "pf_context" not in r_inf_2

        # Confirm all 4 notice kinds are recorded in `pf_notice_deliveries` for w2!
        delivered_kinds = {
            row["kind"]
            for row in store.db.execute(
                "SELECT kind FROM pf_notice_deliveries WHERE session = ?", ("w2",)
            ).fetchall()
        }
        assert delivered_kinds == {
            str(PassiveNoticeKind.PEER_UPDATE),
            str(PassiveNoticeKind.FILE_NOTE),
            str(PassiveNoticeKind.DEAD_END),
            str(PassiveNoticeKind.IN_FLIGHT),
        }
    finally:
        store.close()


def test_pf_bash_compound_command_peer_new_file_and_edge_cases(tmp_path: Path) -> None:
    store, _ = _make_store(
        tmp_path,
        {
            "README.md": "# task\n",
            "submission/core.py": "VAL = 1\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        store.dispatch("w3", worker_id="w3")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        v3 = View(store, "w3")

        # w1 updates an existing file AND publishes a brand-new file `submission/new_helper.py`.
        _write_via_view(v1, "submission/core.py", "VAL = 2\n")
        _write_via_view(v1, "submission/new_helper.py", "def helper():\n    return 10\n")
        assert publish(store, "w1", "Add new_helper and bump core", ["submission/core.py", "submission/new_helper.py"]).state == "published"

        inner_w2 = _FakeTracedInnerWorkspace(store, "w2", v2, workdir="/app")
        ws_w2 = PFAnnotatedToolWorkspace(inner_w2, store, "w2", "/app")

        # Compound command `pf sync && cat submission/core.py` is NOT pure control-plane -> MUST deliver!
        inner_w2.queue_bash(reads=("submission/core.py",))
        r_comp = ws_w2.call("bash", {"command": "pf sync && cat submission/core.py"})
        assert "pf_context" in r_comp
        assert "submission/core.py@v2" in r_comp["pf_context"]

        # w2 writes `submission/new_helper.py` via bash without having synced -> peer_update notice fires!
        inner_w2.queue_bash(writes={"submission/new_helper.py": "def helper():\n    return 99\n"})
        r_new = ws_w2.call("bash", {"command": "python3 -c \"open('submission/new_helper.py', 'w').write('def helper(): return 99')\""})
        assert "pf_context" in r_new
        assert "submission/new_helper.py@v1" in r_new["pf_context"]
        assert "Add new_helper and bump core" in r_new["pf_context"]

        # Timed-out or error receipts do NOT inject passive notices.
        inner_w2.queue_bash(reads=("README.md",), timeout=True)
        r_to = ws_w2.call("bash", {"command": "sleep 60"})
        assert "pf_context" not in r_to

        inner_w2.queue_bash(error="container exec failed")
        r_err = ws_w2.call("bash", {"command": "cat README.md"})
        assert "pf_context" not in r_err

        # `passive_context_for_activity` ignores unknown act_id and cross-session act_id.
        q1 = FileQueries(store, "w1")
        q2 = FileQueries(store, "w2")
        assert q2.passive_context_for_activity("").is_empty
        assert q2.passive_context_for_activity("a99999").is_empty
        assert q1.passive_context_for_activity(r_comp["act_id"]).is_empty

        # Pure control-plane activity recorded in DB is skipped by default, unless `skip_control_plane=False`.
        rec3 = ActivityRecorder(store, "w3", boundary=v3)
        sc = rec3.begin_activity("pf status", ".")
        rec3.finish_activity(
            sc,
            observation=CommandObservation(
                attempt_id=sc.act_id,
                cmd="pf status",
                read_paths=("submission/core.py",),
                exit_code=0,
                duration_ms=5,
            ),
            exit_code=0,
            duration_ms=5,
            workspace_root="/app",
        )
        q3 = FileQueries(store, "w3")
        assert q3.passive_context_for_activity(sc.act_id).is_empty
        assert not q3.passive_context_for_activity(sc.act_id, skip_control_plane=False).is_empty

        # Verify Tier-3 scratch files written via bash never trigger spurious notices.
        inner_w2.queue_bash(writes={"__pycache__/tmp.pyc": b"\x00\x01\x02"})
        r_scratch = ws_w2.call("bash", {"command": "python3 -m py_compile submission/core.py"})
        assert "pf_context" not in r_scratch
    finally:
        store.close()
