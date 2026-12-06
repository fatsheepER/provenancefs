"""Regression tests for TB4-R2-2.2:
- `pf sync --theirs [PATH...]` & `pf sync --ours [PATH...]` + fixed sync conflict hints
- Binary/artifact conflict upstream input freshness comparison (`pf_artifact_inputs` + fallback)
- Canary fingerprint cleanup & PF vs Git workspace prompt symmetry (< 60 chars)
- Frozen orchestration constants (2 midrun constants) & zero-countdown `[INTEGRATION]` topology hint
"""

from __future__ import annotations

import json
import os
import re
import stat
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pf_core.cli import PFCliDispatcher
from pf_core.publication import publish, sync
from pf_core.reconcile import lineage
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_core.view import View
from pf_runner import orchestrator as orch_mod
from pf_runner.board import (
    INTEGRATION_TOPOLOGY_HINT,
    BoardService,
    build_worker1_kickoff_prompt,
    dispatch_board_cli,
)
from pf_runner.contracts import Arm
from pf_runner.git_runtime import build_git_workspace_prompt
from pf_runner.host_provider import Provider
from pf_runner.orchestrator import (
    DEFAULT_COLD_START_BARRIER_TIMEOUT_SEC,
    DEFAULT_COLD_START_PLANNING_MAX_TURNS,
    DEFAULT_COLD_START_SETTLE_SEC,
    DEFAULT_COLD_START_STALL_TIMEOUT_SEC,
    DEFAULT_HOLD_REMINDER_AGE_SEC,
    DEFAULT_HOLD_REMINDER_COOLDOWN_SEC,
    DEFAULT_MAX_MIDRUN_IDLE_PROBES,
    DEFAULT_MIDRUN_IDLE_WAKE_SEC,
    DEFAULT_OFFBOARD_BASH_THRESHOLD,
    DEFAULT_OFFBOARD_REMINDER_COOLDOWN_SEC,
    DEFAULT_SHUTDOWN_GRACE_SEC,
    FROZEN_ORCHESTRATION_CONSTANTS,
    MultiWorkerOrchestrator,
    RunConfig,
    _build_midrun_idle_wake_prompt,
    _build_worker_initial_prompt,
)
from pf_runner.pf_runtime import build_pf_workspace_prompt


def _make_store(tmp_path: Path, files: dict[str, str | bytes]) -> Store:
    seed = tmp_path / "seed"
    seed.mkdir()
    for rel, content in files.items():
        p = seed / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            p.write_bytes(content)
        else:
            p.write_text(content, encoding="utf-8")
    return Store.initialize(tmp_path / "store.sqlite3", seed)


def _write_via_view(view: View, relpath: str, data: str | bytes) -> None:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    pid = os.getpid()
    try:
        view.node(relpath)
        exists = True
    except OSError:
        exists = False
    if not exists:
        parts = relpath.split("/")[:-1]
        cur = ""
        for p in parts:
            cur = f"{cur}/{p}" if cur else p
            try:
                view.node(cur)
            except OSError:
                view.create(cur, stat.S_IFDIR | 0o755, pid)
        fh = view.create(relpath, stat.S_IFREG | 0o644, pid)
    else:
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, pid)
    view.write(fh, raw, 0, pid)
    view.release(fh, pid)
    view.freeze_all()


def _live_vid(store: Store, session: str, relpath: str) -> int:
    row = store.db.execute(
        "SELECT version FROM nodes WHERE session = ? AND path = ?",
        (session, relpath),
    ).fetchone()
    assert row is not None, f"missing node for {session}:{relpath}"
    return int(row["version"])


def _record_activity(
    store: Store,
    session: str,
    cmd: str,
    *,
    exit_code: int = 0,
    reads: tuple[str, ...] = (),
    writes: tuple[str, ...] = (),
    exact_inputs: dict[str, tuple[str, ...]] | None = None,
) -> str:
    now = time.time_ns()
    with store.transaction():
        cnt = store.db.execute("SELECT COUNT(*) FROM activities").fetchone()[0]
        act_id = f"a{int(cnt) + 1}"
        store.db.execute(
            """
            INSERT INTO activities(act_id, session_id, cmd, cwd, exit_code, duration_ms, started_ns, ended_ns)
            VALUES(?, ?, ?, '.', ?, 15, ?, ?)
            """,
            (act_id, session, cmd, exit_code, now - 10_000_000, now),
        )
        for rp in reads:
            vid = _live_vid(store, session, rp)
            store.db.execute(
                "INSERT OR REPLACE INTO pf_activity_reads(act_id, path, version, first_read_ns) VALUES(?, ?, ?, ?)",
                (act_id, rp, vid, now - 8_000_000),
            )
        for wp in writes:
            vid = _live_vid(store, session, wp)
            exact_flag = 1 if (exact_inputs is not None and wp in exact_inputs) else 0
            store.db.execute(
                """
                INSERT OR REPLACE INTO pf_activity_writes(act_id, path, version, write_done_ns, exact_causal)
                VALUES(?, ?, ?, ?, ?)
                """,
                (act_id, wp, vid, now - 2_000_000, exact_flag),
            )
            if exact_inputs is not None and wp in exact_inputs:
                for ip in exact_inputs[wp]:
                    ivid = _live_vid(store, session, ip)
                    store.db.execute(
                        """
                        INSERT OR REPLACE INTO pf_artifact_inputs(
                            act_id, artifact_path, artifact_version, input_path, input_version
                        ) VALUES(?, ?, ?, ?, ?)
                        """,
                        (act_id, wp, vid, ip, ivid),
                    )
    return act_id


def test_dual_session_binary_conflict_freshness_comparison_and_sync_theirs_ours(tmp_path: Path) -> None:
    """Dual-session concurrent `.so`/`.npz` modification proves:
    1) `pf sync` conflict states objective upstream freshness, producer cmd, and validation for BOTH sides
       without auto-overwriting, and presents `pf sync --theirs`, `pf sync --ours`, or rebuild (never `pf publish --ours`);
    2) `pf sync --theirs <path>` selectively adopts peer artifact in one step with `sync_theirs` provenance record;
    3) `pf sync --ours <path>` symmetrically keeps local artifact with dual-parent DAG lineage.
    """
    base_so = b"\x7fELF\x02\x01\x01\x00" + b"BASE_SO" * 128
    base_npz = b"PK\x03\x04\x00" + b"BASE_NPZ" * 128
    store = _make_store(
        tmp_path,
        {
            "src/kernel.c": "int step(int x) { return x + 1; }\n",
            "src/config.py": "SCALE = 1\n",
            "build/libkernel.so": base_so,
            "results/model.npz": base_npz,
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        store.dispatch("w3", worker_id="w3")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        v3 = View(store, "w3")

        # W1 updates src/kernel.c -> rebuilds .so & .npz from fresh v2 -> validates -> publishes pub #2.
        _write_via_view(v1, "src/kernel.c", "int step(int x) { return x + 2; }\n")
        w1_so = b"\x7fELF\x02\x01\x01\x00" + b"W1_FRESH_SO" * 128
        w1_npz = b"PK\x03\x04\x00" + b"W1_FRESH_NPZ" * 128
        _write_via_view(v1, "build/libkernel.so", w1_so)
        _record_activity(
            store,
            "w1",
            "gcc -shared -O2 src/kernel.c -o build/libkernel.so",
            exit_code=0,
            reads=("src/kernel.c",),
            writes=("build/libkernel.so",),
            exact_inputs={"build/libkernel.so": ("src/kernel.c",)},
        )
        _write_via_view(v1, "results/model.npz", w1_npz)
        _record_activity(
            store,
            "w1",
            "python3 scripts/build_model.py",
            exit_code=0,
            reads=("src/kernel.c", "src/config.py"),
            writes=("results/model.npz",),
            exact_inputs={"results/model.npz": ("src/kernel.c", "src/config.py")},
        )
        _record_activity(
            store,
            "w1",
            "pytest tests/test_model.py",
            exit_code=0,
            reads=("build/libkernel.so", "results/model.npz"),
        )
        pub_w1 = publish(store, "w1", "Update kernel and rebuild .so/.npz", boundary=v1)
        assert pub_w1.state == "published"

        # W2 (still on basis #1, src/kernel.c@v1) concurrently rebuilds .so and .npz.
        w2_so = b"\x7fELF\x02\x01\x01\x00" + b"W2_STALE_SO" * 128
        w2_npz = b"PK\x03\x04\x00" + b"W2_STALE_NPZ" * 128
        _write_via_view(v2, "build/libkernel.so", w2_so)
        _record_activity(
            store,
            "w2",
            "gcc -shared -O1 src/kernel.c -o build/libkernel.so",
            exit_code=0,
            reads=("src/kernel.c",),
            writes=("build/libkernel.so",),
            exact_inputs={"build/libkernel.so": ("src/kernel.c",)},
        )
        _write_via_view(v2, "results/model.npz", w2_npz)
        _record_activity(
            store,
            "w2",
            "python3 scripts/build_model.py --fast",
            exit_code=0,
            reads=("src/kernel.c", "src/config.py"),
            writes=("results/model.npz",),
            exact_inputs={"results/model.npz": ("src/kernel.c", "src/config.py")},
        )
        _record_activity(
            store,
            "w2",
            "pytest tests/test_model.py -k smoke",
            exit_code=1,
            reads=("results/model.npz",),
        )

        disp_w2 = PFCliDispatcher(ValidationRunner(store, "w2", tmp_path, boundary=v2))

        # 1. `pf sync` detects conflicts on BOTH .so and .npz, never auto-overwrites, and prints factual freshness.
        r_sync = disp_w2.dispatch(["sync"])
        assert r_sync.exit_code == 1
        assert "sync: conflict (2 path(s))" in r_sync.stdout
        assert "pf publish --ours" not in r_sync.stdout
        assert "pf sync --theirs build/libkernel.so" in r_sync.stdout
        assert "pf sync --ours build/libkernel.so" in r_sync.stdout
        assert "rebuild `build/libkernel.so`" in r_sync.stdout
        assert "pf sync --theirs results/model.npz" in r_sync.stdout
        assert "ours freshness: stale vs trunk #2" in r_sync.stdout
        assert "src/kernel.c@v1 -> src/kernel.c@v2" in r_sync.stdout
        assert "peer freshness: fresh vs trunk #2" in r_sync.stdout
        assert "ours validation: failed" in r_sync.stdout
        assert "peer validation: passed" in r_sync.stdout
        # Bytes in W2 must NOT be overwritten or corrupted.
        assert store.live_content("w2", "build/libkernel.so") == w2_so
        assert store.live_content("w2", "results/model.npz") == w2_npz

        # JSON output carries structured freshness comparison for both sides.
        r_sync_json = disp_w2.dispatch(["sync", "--json"])
        assert r_sync_json.exit_code == 1
        payload = json.loads(r_sync_json.stdout)
        by_path = {c["path"]: c for c in payload["conflicts"]}
        so_conf = by_path["build/libkernel.so"]
        assert so_conf["op"] == "sync"
        assert so_conf["freshness_comparison"]["ours"]["status"] == "stale"
        assert so_conf["freshness_comparison"]["ours"]["source"] == "pf_artifact_inputs"
        assert so_conf["freshness_comparison"]["peer"]["status"] == "fresh"
        assert so_conf["freshness_comparison"]["peer"]["source"] == "pf_artifact_inputs"
        assert so_conf["ours_producer"]["cmd"] == "gcc -shared -O1 src/kernel.c -o build/libkernel.so"
        assert so_conf["peer_producer"]["cmd"] == "gcc -shared -O2 src/kernel.c -o build/libkernel.so"
        assert so_conf["peer_producer"]["verification"]["status"] == "passed"
        assert by_path["results/model.npz"]["ours_producer"]["verification"]["status"] == "failed"

        # 2. Usage error guards on `pf sync`.
        assert disp_w2.dispatch(["sync", "--ours", "--theirs"]).exit_code == 2
        assert disp_w2.dispatch(["sync", "build/libkernel.so"]).exit_code == 2
        assert disp_w2.dispatch(["sync", "--theirs", "does/not/exist.bin"]).exit_code == 1

        # 3. Selective `pf sync --theirs build/libkernel.so` adopts ONLY .so in one step, leaving .npz conflicted!
        r_theirs_so = disp_w2.dispatch(["sync", "--theirs", "build/libkernel.so"])
        assert r_theirs_so.exit_code == 1  # results/model.npz is still conflicted
        assert "build/libkernel.so" in r_theirs_so.stdout
        assert "adopt-theirs" in r_theirs_so.stdout
        assert store.live_content("w2", "build/libkernel.so") == w1_so
        assert store.live_content("w2", "results/model.npz") == w2_npz

        # Provenance event recorded in `events` for `build/libkernel.so`.
        ev_so = store.db.execute(
            "SELECT op, path, version, basis FROM events WHERE session='w2' AND op='sync_theirs' AND path='build/libkernel.so'"
        ).fetchall()
        assert len(ev_so) == 1
        assert int(ev_so[0]["version"]) == _live_vid(store, "w1", "build/libkernel.so")

        # 4. Now adopt `results/model.npz` via `pf sync --theirs results/model.npz` -> exits 0, clean session!
        r_theirs_npz = disp_w2.dispatch(["sync", "--theirs", "results/model.npz"])
        assert r_theirs_npz.exit_code == 0, r_theirs_npz.stdout
        assert "synced:" in r_theirs_npz.stdout
        assert "adopt-theirs" in r_theirs_npz.stdout
        assert store.live_content("w2", "results/model.npz") == w1_npz
        assert store.drafts("w2") == []
        assert store.db.execute("SELECT COUNT(*) FROM pf_conflicts WHERE session='w2'").fetchone()[0] == 0
        sync_ev = store.db.execute(
            "SELECT state, pulled_count, conflict_count FROM pf_sync_events WHERE session_id='w2' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        assert sync_ev["state"] == "synced"
        assert int(sync_ev["pulled_count"]) == 1
        assert int(sync_ev["conflict_count"]) == 0

        # 5. Symmetrically verify `pf sync --ours <path>` on W3 keeps W3's bytes with dual-parent DAG lineage!
        w3_so = b"\x7fELF\x02\x01\x01\x00" + b"W3_CUSTOM_SO" * 128
        _write_via_view(v3, "build/libkernel.so", w3_so)
        _record_activity(
            store,
            "w3",
            "gcc -shared -O3 src/kernel.c -o build/libkernel.so",
            exit_code=0,
            reads=("src/kernel.c",),
            writes=("build/libkernel.so",),
            exact_inputs={"build/libkernel.so": ("src/kernel.c",)},
        )
        disp_w3 = PFCliDispatcher(ValidationRunner(store, "w3", tmp_path, boundary=v3))
        assert disp_w3.dispatch(["sync"]).exit_code == 1
        r_ours = disp_w3.dispatch(["sync", "--ours", "build/libkernel.so"])
        assert r_ours.exit_code == 0, r_ours.stdout
        assert "synced:" in r_ours.stdout
        assert store.live_content("w3", "build/libkernel.so") == w3_so
        w3_vid = _live_vid(store, "w3", "build/libkernel.so")
        assert {p["role"] for p in lineage(store, w3_vid)} == {"draft", "public"}
    finally:
        store.close()


def test_binary_conflict_freshness_fallback_without_pf_artifact_inputs_table(tmp_path: Path) -> None:
    """When `pf_artifact_inputs` table is absent (legacy v2 DB), freshness falls back cleanly to `pf_activity_reads`."""
    store = _make_store(
        tmp_path,
        {
            "src/app.py": "VAL = 1\n",
            "out/data.npz": b"PK\x03\x04\x00" + b"BASE" * 64,
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")

        _write_via_view(v1, "src/app.py", "VAL = 2\n")
        _write_via_view(v1, "out/data.npz", b"PK\x03\x04\x00" + b"W1" * 64)
        _record_activity(
            store,
            "w1",
            "python3 gen.py",
            exit_code=0,
            reads=("src/app.py",),
            writes=("out/data.npz",),
        )
        assert publish(store, "w1", "w1 rebuild", boundary=v1).state == "published"

        _write_via_view(v2, "out/data.npz", b"PK\x03\x04\x00" + b"W2" * 64)
        _record_activity(
            store,
            "w2",
            "python3 gen.py --old",
            exit_code=0,
            reads=("src/app.py",),
            writes=("out/data.npz",),
        )

        # Drop `pf_artifact_inputs` to simulate a pre-Stage-1.3 legacy database.
        with store.transaction():
            store.db.execute("DROP TABLE IF EXISTS pf_artifact_inputs")

        res = sync(store, "w2", boundary=v2)
        assert res.state == "conflict"
        conf = res.conflicts[0]
        assert conf["freshness_comparison"]["ours"]["source"] == "activity_reads"
        assert conf["freshness_comparison"]["ours"]["status"] == "stale"
        assert conf["freshness_comparison"]["peer"]["source"] == "activity_reads"
        assert conf["freshness_comparison"]["peer"]["status"] == "fresh"
    finally:
        store.close()


def test_canary_cleanup_prompt_symmetry_and_zero_countdown_copy(tmp_path: Path) -> None:
    """Verify zero Canary fingerprints, prompt char delta < 60, and zero countdown copy."""
    pf_ws = build_pf_workspace_prompt()
    git_ws = build_git_workspace_prompt()
    delta = abs(len(pf_ws) - len(git_ws))
    assert delta < 60, f"Expected PF vs Git workspace prompt delta < 60 chars, got {delta} (pf={len(pf_ws)}, git={len(git_ws)})"
    assert "unlike" not in pf_ws.lower()
    assert "scrolls off" not in pf_ws.lower()

    # CLI help text has zero Canary examples and documents `--theirs`.
    store = _make_store(tmp_path, {"README.md": "hi\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        disp = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path))
        top_help = disp.dispatch(["--help"]).stdout
        sync_help = disp.dispatch(["sync", "--help"]).stdout
        run_help = disp.dispatch(["run", "--help"]).stdout
        for text in (top_help, sync_help, run_help):
            for banned in ("solve.py", "RK4", "Euler", "biped_core"):
                assert banned not in text
        assert "--theirs" in sync_help
    finally:
        store.close()

    # Worker 1 kickoff prompt is deduplicated and Canary-clean.
    spec = SimpleNamespace(
        slug="generic-task",
        task_dir=tmp_path,
        instruction_text="Build the module.",
        workdir="/app",
        artifacts=(),
    )
    k1 = build_worker1_kickoff_prompt(workers_count=3)
    w1_full = _build_worker_initial_prompt(spec, worker_index=1, workers_count=3, workspace_prompt=git_ws)
    assert k1 in w1_full
    assert w1_full.count("3-6 concrete, independent subtasks") == 1
    for banned in ("deep mathematical derivation", "hidden-config stress test", "solve.py", "biped_core"):
        assert banned not in w1_full.lower()

    # Midrun wake prompt has Option 1 = silent wait, no Canary wording, and pure topology hint.
    wake = _build_midrun_idle_wake_prompt("summary: 2 total")
    assert "1. Stay silent / wait" in wake
    assert "all core deliverables are already covered" in wake
    assert "ONLY for a missing core deliverable or a real blocking defect" in wake
    assert INTEGRATION_TOPOLOGY_HINT in wake
    assert "hidden-config stress test" not in wake.lower()
    assert not re.search(r"\b(countdown|seconds? left|minutes? left|steps? left|turns? left)\b", wake, re.I)


def test_frozen_orchestration_constants_and_zero_countdown_topology_guidance(tmp_path: Path) -> None:
    """Verify TB4-R2 frozen constants (2 midrun constants) and pure topology guidance on board post/list/hold_reminder."""
    assert DEFAULT_MIDRUN_IDLE_WAKE_SEC == 240.0
    assert DEFAULT_MAX_MIDRUN_IDLE_PROBES == 1
    assert not hasattr(orch_mod, "DEFAULT_MIDRUN_IDLE_EARLY_SEC")
    assert not hasattr(orch_mod, "DEFAULT_MIDRUN_IDLE_STAGGER_SEC")
    assert not hasattr(RunConfig, "midrun_idle_early_sec")
    assert not hasattr(RunConfig, "midrun_idle_stagger_sec")
    assert FROZEN_ORCHESTRATION_CONSTANTS == {
        "cold_start_barrier_timeout_sec": DEFAULT_COLD_START_BARRIER_TIMEOUT_SEC,
        "cold_start_stall_timeout_sec": DEFAULT_COLD_START_STALL_TIMEOUT_SEC,
        "cold_start_settle_sec": DEFAULT_COLD_START_SETTLE_SEC,
        "cold_start_planning_max_turns": DEFAULT_COLD_START_PLANNING_MAX_TURNS,
        "shutdown_grace_sec": DEFAULT_SHUTDOWN_GRACE_SEC,
        "idle_wake_sec": 240.0,
        "max_idle_probes": 1,
        "hold_reminder_age_sec": DEFAULT_HOLD_REMINDER_AGE_SEC,
        "hold_reminder_cooldown_sec": DEFAULT_HOLD_REMINDER_COOLDOWN_SEC,
        "offboard_bash_threshold": DEFAULT_OFFBOARD_BASH_THRESHOLD,
        "offboard_reminder_cooldown_sec": DEFAULT_OFFBOARD_REMINDER_COOLDOWN_SEC,
    }

    expected_topology = (
        "[INTEGRATION] unlocks only when all open/in_progress normal tasks close; "
        "avoid spawning non-essential polish tasks"
    )
    assert expected_topology == INTEGRATION_TOPOLOGY_HINT

    with BoardService(tmp_path / "board.sqlite3") as board:
        # 1. `board list` includes pure topology hint while integration is pending.
        lst_empty = dispatch_board_cli(board, ["list"], worker_id="w1")
        assert expected_topology in lst_empty.stdout

        # 2. `board post` includes pure topology hint (text & JSON).
        posted = dispatch_board_cli(board, ["post", "Implement parser", "--desc", "Core parser"], worker_id="w1")
        assert posted.exit_code == 0
        assert expected_topology in posted.stdout

        posted_json = dispatch_board_cli(
            board, ["post", "Implement tests", "--claim", "--json"], worker_id="w2"
        )
        assert posted_json.exit_code == 0
        assert json.loads(posted_json.stdout)["integration_topology_hint"] == expected_topology

        lst_active = dispatch_board_cli(board, ["list"], worker_id="w1")
        assert expected_topology in lst_active.stdout

        # 3. `hold_reminder` (both board CLI and orchestrator) includes pure topology hint with zero countdowns.
        board.claim_task("t1", worker_id="w1")
        old_ts = (datetime.now(UTC) - timedelta(minutes=30)).isoformat().replace("+00:00", "Z")
        board._conn.execute("UPDATE tasks SET claimed_at=?, updated_at=? WHERE id='t1'", (old_ts, old_ts))
        cli_hold = board.build_hold_age_reminder("w1")
        assert cli_hold is not None
        assert expected_topology in cli_hold
        assert "split remaining polish" not in cli_hold

        task_dir = tmp_path / "task"
        task_dir.mkdir()
        (task_dir / "task.toml").write_text('version = "1.0"\n', encoding="utf-8")
        (task_dir / "instruction.md").write_text("Solve task.\n", encoding="utf-8")
        spec = SimpleNamespace(
            slug="synthetic",
            task_dir=task_dir,
            instruction_text="Solve task.",
            workdir="/app",
            artifacts=(),
        )
        fake_adapter = SimpleNamespace(load_task=lambda _p: spec)
        orch = MultiWorkerOrchestrator(
            RunConfig(
                task_dir=task_dir,
                arm=Arm.PF,
                run_dir=tmp_path / "run",
                run_id="TB4-R2-2.2-PF-001",
                provider=Provider(
                    provider="mock",
                    endpoint="http://127.0.0.1:1/v1",
                    model="mock-model",
                    api_key_env="PF_TEST_API_KEY",
                    protocol="chat_completions",
                    allow_insecure_local=True,
                ),
                workers_count=2,
                hold_reminder_age_sec=60.0,
            ),
            adapter=fake_adapter,  # type: ignore[arg-type]
        )
        orch._board = board
        orch._enter_idle_parked("w2", now_mono=10.0)
        orch._maybe_enqueue_hold_reminders(now_mono=100.0)
        notices = board.consume_worker_notices("w1")
        assert len(notices) == 1
        assert notices[0]["kind"] == "hold_reminder"
        assert expected_topology in notices[0]["message"]
        assert "split remaining polish" not in notices[0]["message"]

        for text in (lst_empty.stdout, posted.stdout, lst_active.stdout, cli_hold, notices[0]["message"]):
            assert not re.search(r"\b(countdown|seconds? left|minutes? left|steps? left|turns? left)\b", text, re.I)


@pytest.mark.parametrize("arm_fn", [build_git_workspace_prompt, build_pf_workspace_prompt])
def test_workspace_prompts_contain_zero_countdown_copy(arm_fn: Any) -> None:
    text = arm_fn()
    assert not re.search(r"\b(countdown|seconds? left|minutes? left|steps? left|turns? left)\b", text, re.I)
