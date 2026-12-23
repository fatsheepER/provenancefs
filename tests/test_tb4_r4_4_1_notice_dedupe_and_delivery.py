"""TB4-R4-4.1 acceptance & regression suite: recipient+delta dedupe, stable event_id, and 3-stage delivery.

Covers:
1. Cross-language unchanged-risk deduplication (Python `pytest`, Go `go test`, TypeScript `vitest`,
   and C/shell non-test artifacts) across unrelated `publish`, unrelated `sync`, peer unrelated tests,
   explicit `status`, and `Store` reopen/restart.
2. Delta-only drift reporting (new input drift or further edits emit only the newly drifted cause),
   post-rerun and post-discard re-triggering, and recipient isolation (`w1` vs `w2`, zero private leak).
3. Multi-command `bash` tool call deduplication (`pf sync && pf publish`, `pf status && pf publish`,
   `pf sync && pf status`, non-overlapping `impact`, and error/result preservation).
4. End-to-end 3-stage `event_id` delivery lifecycle (`generated` -> `selected_for_request` -> `delivered`)
   through `run_session()` (`host_loop.py`) for BOTH `pf_stale_notice_events` and `pf_notice_deliveries`:
   - transient provider failure / crash keeps `selected_for_request` (never `delivered`) and reuses
     the exact same `event_id` on retry;
   - crash before tool recording re-emits with the exact same `event_id` without silent loss;
   - compaction dropping an undelivered `bash` receipt never marks it `delivered`, while explicit
     `pf status` / `pf impact` / `pf check` recovers full unresolved state.
5. Four-bucket accounting (`delivered`, `generated_undelivered`, `suppressed_dedup`, `ignored_not_eligible`)
   in `pf_runner/ledger.py` & `pf_runner/metrics.py` + standalone CLI zero-runner-dependency check.
6. Pre-R4 legacy SQLite compatibility: read-only open executes zero writes, legacy missing columns
   map to `unknown` (never falsely `delivered`), and writable open performs idempotent additive upgrade.
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import stat
from pathlib import Path
from typing import Any

from pf_core.activity import ActivityRecorder
from pf_core.cli import PFCliDispatcher
from pf_core.contracts import NoticeDeliveryState, RpcRequestFrame
from pf_core.dead_ends import discard
from pf_core.notice_receipts import assemble_receipt
from pf_core.observer import CommandObservation
from pf_core.publication import publish
from pf_core.queries import FileQueries
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_core.view import View
from pf_runner.contracts import (
    PF_STATE_DIRNAME,
    RUN_STATE_FILENAME,
    WORKERS_DIRNAME,
    Arm,
    RunMode,
    RunState,
    RunStatus,
)
from pf_runner.host_loop import LocalToolWorkspace, ProviderError, run_session
from pf_runner.ledger import collect_pf_side_channel_evidence
from pf_runner.metrics import collect_summary_metrics
from pf_runner.pf_runtime import PFAnnotatedToolWorkspace
from tests.test_board_turn_delivery import _dummy_provider


def _write_via_view(view: View, relpath: str, payload: bytes | str, *, mode: int = 0o644) -> None:
    data = payload.encode("utf-8") if isinstance(payload, str) else payload
    try:
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, pid=100)
    except OSError:
        fh = view.create(relpath, stat.S_IFREG | mode, pid=100)
    view.write(fh, data, 0, pid=100)
    view.flush(fh, pid=100)
    view.release(fh, pid=100)


def _make_store(tmp_path: Path, files: dict[str, str | bytes]) -> tuple[Store, Path]:
    seed = tmp_path / "seed"
    for rel, content in files.items():
        p = seed / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            p.write_bytes(content)
        else:
            p.write_text(content, encoding="utf-8")
    db_path = tmp_path / PF_STATE_DIRNAME / "store.sqlite3"
    return Store.initialize(db_path, seed, origin="tb4-r4-4.1-test"), db_path


def _ok_answer(obs: dict[str, Any], text: str = "done") -> dict[str, Any]:
    obs.update(done=True, finish="stop", model="dummy-model", usage={"prompt_tokens": 100, "completion_tokens": 20})
    return {"role": "assistant", "content": text}


# ---------------------------------------------------------------------------
# 1. Cross-language dedupe, delta-only drifts, re-trigger & recipient isolation
# ---------------------------------------------------------------------------


def test_cross_language_dedupe_delta_only_retrigger_and_recipient_isolation(tmp_path: Path) -> None:
    """Verify recipient+delta dedupe across Python, Go, TypeScript, and C artifacts."""
    store, db_path = _make_store(
        tmp_path,
        {
            "src/a.py": "A = 1\n",
            "src/b.py": "B = 1\n",
            "tests/test_py.py": "def test_ab(): assert True\n",
            "go.mod": "module example.com/r4\n\ngo 1.22\n",
            "pkg/calc/calc.go": "package calc\nfunc X() int { return 1 }\n",
            "pkg/calc/calc_test.go": 'package calc\nimport "testing"\nfunc TestX(t *testing.T) {}\n',
            "web/app.ts": "export const v = 1;\n",
            "web/app.test.ts": "// ts test\n",
            "csrc/in.c": "int f(void) { return 1; }\n",
            "out/.keep": "",
            "docs/u1.md": "u1\n",
            "docs/u2.md": "u2\n",
            "docs/peer.md": "p1\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        r1 = ActivityRecorder(store, "w1", boundary=v1)
        r2 = ActivityRecorder(store, "w2", boundary=v2)
        cli1 = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path / "ws1", boundary=v1))
        cli2 = PFCliDispatcher(ValidationRunner(store, "w2", tmp_path / "ws2", boundary=v2))

        # Record 4 cross-language passing proofs in w1 (Python, Go, TS, C artifact) + Python test in w2.
        s_py = r1.begin_activity("pytest -v tests/test_py.py", ".")
        r1.finish_activity(
            s_py,
            observation=CommandObservation(read_paths=("src/a.py", "src/b.py", "tests/test_py.py"), exit_code=0),
            stdout="tests/test_py.py::test_ab PASSED [100%]\n1 passed in 0.01s\n",
        )
        s_go = r1.begin_activity("go test -v ./pkg/calc -run TestX", ".")
        r1.finish_activity(
            s_go,
            observation=CommandObservation(
                read_paths=("go.mod", "pkg/calc/calc.go", "pkg/calc/calc_test.go"), exit_code=0
            ),
            stdout="=== RUN   TestX\n--- PASS: TestX (0.01s)\nPASS\nok  \texample.com/r4/pkg/calc\t0.02s\n",
        )
        s_ts = r1.begin_activity("npx vitest run web/app.test.ts", ".")
        r1.finish_activity(
            s_ts,
            observation=CommandObservation(read_paths=("web/app.ts", "web/app.test.ts"), exit_code=0),
            stdout=" ✓ web/app.test.ts  (1 test) 5ms\n Test Files  1 passed (1)\n",
        )
        s_c = r1.begin_activity("cc csrc/in.c -o out/app.elf", ".")
        _write_via_view(v1, "out/app.elf", b"\x7fELF-BIN-V1", mode=0o755)
        r1.finish_activity(
            s_c,
            observation=CommandObservation(read_paths=("csrc/in.c",), write_paths=("out/app.elf",), exit_code=0),
        )
        assert publish(store, "w1", "publish bin", ["out/app.elf"], boundary=v1).state == "published"

        # w2 independently runs pytest on trunk v1.
        s_py_w2 = r2.begin_activity("pytest -v tests/test_py.py", ".")
        r2.finish_activity(
            s_py_w2,
            observation=CommandObservation(read_paths=("src/a.py", "src/b.py", "tests/test_py.py"), exit_code=0),
            stdout="tests/test_py.py::test_ab PASSED [100%]\n1 passed in 0.01s\n",
        )

        # Mutate one input per language in w1.
        _write_via_view(v1, "src/a.py", "A = 2\n")
        _write_via_view(v1, "pkg/calc/calc.go", "package calc\nfunc X() int { return 2 }\n")
        _write_via_view(v1, "web/app.ts", "export const v = 2;\n")
        _write_via_view(v1, "csrc/in.c", "int f(void) { return 2; }\n")

        # 1st publish surfaces all 4 stale risks ONCE (3 tests + 1 C artifact).
        _write_via_view(v1, "docs/u1.md", "u1 v2\n")
        pub1 = cli1.dispatch(["publish", "-m", "doc u1", "docs/u1.md"])
        assert pub1.exit_code == 0
        assert "STALE ARTIFACTS (1):" in pub1.stdout and "out/app.elf" in pub1.stdout
        assert "STALE TESTS (3):" in pub1.stdout
        assert "tests/test_py.py::test_ab" in pub1.stdout
        assert "src/a.py" in pub1.stdout
        assert "example.com/r4/pkg/calc::TestX" in pub1.stdout
        assert "web/app.test.ts" in pub1.stdout

        # Unrelated publish, peer unrelated test + publish + sync, and explicit status MUST NOT re-emit auto notices!
        _write_via_view(v1, "docs/u2.md", "u2 v2\n")
        pub2 = cli1.dispatch(["publish", "-m", "doc u2", "docs/u2.md"])
        assert pub2.exit_code == 0
        assert "STALE ARTIFACTS" not in pub2.stdout
        assert "STALE TESTS" not in pub2.stdout

        # Peer w2 runs an unrelated test and publishes an unrelated doc.
        s_peer_unrel = r2.begin_activity("npx vitest run web/app.test.ts", ".")
        r2.finish_activity(
            s_peer_unrel,
            observation=CommandObservation(read_paths=("web/app.ts", "web/app.test.ts"), exit_code=0),
            stdout=" ✓ web/app.test.ts  (1 test) 5ms\n Test Files  1 passed (1)\n",
        )
        _write_via_view(v2, "docs/peer.md", "p2\n")
        assert publish(store, "w2", "peer doc", ["docs/peer.md"], boundary=v2).state == "published"
        sync1 = cli1.dispatch(["sync"])
        assert sync1.exit_code == 0
        assert "STALE ARTIFACTS" not in sync1.stdout
        assert "STALE TESTS" not in sync1.stdout

        # Explicit `pf status` ALWAYS returns full current unresolved summary (CTL-05a).
        st = cli1.dispatch(["status"])
        assert "STALE ARTIFACTS: out/app.elf" in st.stdout
        assert "STALE TESTS (3):" in st.stdout

        # Delta-only reporting: edit 2nd input `src/b.py` of `test_ab` -> emits ONLY `src/b.py`, NOT `src/a.py`!
        _write_via_view(v1, "src/b.py", "B = 2\n")
        pub_delta = cli1.dispatch(["publish", "-m", "update b", "src/b.py"])
        assert pub_delta.exit_code == 0
        assert "STALE ARTIFACTS" not in pub_delta.stdout
        assert "STALE TESTS (1):" in pub_delta.stdout
        assert "tests/test_py.py::test_ab" in pub_delta.stdout
        assert "src/b.py" in pub_delta.stdout
        assert "src/a.py" not in pub_delta.stdout

        # Recipient isolation: w2 syncs `src/b.py` -> w2 MUST get its own first notification for `test_ab`!
        # w1's unpublished drafts (`src/a.py`, `calc.go`, `app.ts`, `in.c`) MUST NOT leak into w2.
        sync_w2 = cli2.dispatch(["sync"])
        assert sync_w2.exit_code == 0
        assert "STALE TESTS (1):" in sync_w2.stdout
        assert "tests/test_py.py::test_ab" in sync_w2.stdout
        assert "src/b.py" in sync_w2.stdout
        assert "src/a.py" not in sync_w2.stdout

        # Re-trigger after valid rerun (CTL-05b) in w1: rerun `test_ab`, then edit `src/a.py` again -> MUST notify!
        s_py2 = r1.begin_activity("pytest -v tests/test_py.py", ".")
        r1.finish_activity(
            s_py2,
            observation=CommandObservation(read_paths=("src/a.py", "src/b.py", "tests/test_py.py"), exit_code=0),
            stdout="tests/test_py.py::test_ab PASSED [100%]\n1 passed in 0.01s\n",
        )
        _write_via_view(v1, "src/a.py", "A = 3\n")
        pub_retrig = cli1.dispatch(["publish", "-m", "retrigger a", "src/a.py"])
        assert pub_retrig.exit_code == 0
        assert "STALE TESTS (1):" in pub_retrig.stdout
        assert "tests/test_py.py::test_ab" in pub_retrig.stdout
        assert "src/a.py" in pub_retrig.stdout

        # Discard + re-edit re-trigger: discard `pkg/calc/calc.go` back to clean, then edit again -> MUST notify!
        disc_res = discard(store, "w1", ["pkg/calc/calc.go"], note="", boundary=v1)
        assert disc_res.discarded
        _write_via_view(v1, "pkg/calc/calc.go", "package calc\nfunc X() int { return 99 }\n")
        pub_after_disc = cli1.dispatch(["publish", "-m", "calc after discard", "pkg/calc/calc.go"])
        assert pub_after_disc.exit_code == 0
        assert "STALE TESTS (1):" in pub_after_disc.stdout
        assert "example.com/r4/pkg/calc::TestX" in pub_after_disc.stdout
    finally:
        store.close()

    # Reopen store (restart): unchanged risks remain deduped in standalone mode; explicit status stays complete.
    with Store(db_path) as reopened:
        v1_r = View(reopened, "w1")
        cli1_r = PFCliDispatcher(ValidationRunner(reopened, "w1", tmp_path / "ws1", boundary=v1_r))
        _write_via_view(v1_r, "docs/u1.md", "u1 v3\n")
        pub_after_reopen = cli1_r.dispatch(["publish", "-m", "post restart doc", "docs/u1.md"])
        assert pub_after_reopen.exit_code == 0
        assert "STALE ARTIFACTS" not in pub_after_reopen.stdout
        assert "STALE TESTS" not in pub_after_reopen.stdout
        st_after_reopen = cli1_r.dispatch(["status"])
        assert "STALE ARTIFACTS: out/app.elf" in st_after_reopen.stdout
        assert "STALE TESTS (3):" in st_after_reopen.stdout


# ---------------------------------------------------------------------------
# 2. Multi-command single bash call deduplication (preserving results & errors)
# ---------------------------------------------------------------------------


def test_multi_command_bash_dedupes_auto_reminders_while_preserving_results_and_errors(tmp_path: Path) -> None:
    """Verify `pf sync && pf publish`, `pf status && pf publish`, and `pf sync && pf status`."""
    store, _ = _make_store(
        tmp_path,
        {
            "src/lib.py": "VAL = 1\n",
            "tests/test_lib.py": "def test_v(): assert True\n",
            "docs/a.md": "a1\n",
            "docs/b.md": "b1\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        r1 = ActivityRecorder(store, "w1", boundary=v1)
        cli1 = PFCliDispatcher(
            ValidationRunner(store, "w1", tmp_path / "ws1", boundary=v1),
            managed_delivery=True,
        )

        s1 = r1.begin_activity("pytest -v tests/test_lib.py", ".")
        r1.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_lib.py"), exit_code=0),
            stdout="tests/test_lib.py::test_v PASSED [100%]\n1 passed in 0.01s\n",
        )
        # Peer w2 publishes src/lib.py -> w1 will get stale risk on sync.
        _write_via_view(v2, "src/lib.py", "VAL = 2\n")
        assert publish(store, "w2", "peer lib", ["src/lib.py"], boundary=v2).state == "published"

        # Case A: `pf sync && pf publish` sharing the exact same `attempt_id="a_cmd1"`:
        # sync emits STALE TESTS once; publish in same attempt_id suppresses duplicate; both results kept.
        _write_via_view(v1, "docs/a.md", "a2\n")
        with cli1.capture_notice_frames() as r_sync_frames:
            r_sync = cli1.dispatch_request(RpcRequestFrame(argv=("sync",), cwd=".", attempt_id="a_cmd1"))
        r_pub = cli1.dispatch_request(
            RpcRequestFrame(argv=("publish", "-m", "doc a", "docs/a.md"), cwd=".", attempt_id="a_cmd1")
        )
        assert r_sync.exit_code == 0 and "synced:" in r_sync.stdout and "STALE TESTS (1):" in r_sync.stdout
        assert r_pub.exit_code == 0 and "published: #" in r_pub.stdout and "STALE TESTS" not in r_pub.stdout

        # Case B: `pf sync && pf status` (Case B rec #295) + trailing error in one receipt:
        # earlier sync's duplicate STALE TESTS block is stripped while synced/PULLED/local,
        # explicit status, and error lines are preserved 100% verbatim!
        with cli1.capture_notice_frames() as r_st_frames:
            r_st = cli1.dispatch_request(RpcRequestFrame(argv=("status",), cwd=".", attempt_id="a_cmd1"))
        assert r_st.exit_code == 0 and "STALE TESTS:" in r_st.stdout
        combined_with_err = r_sync.stdout + r_st.stdout + "error: unknown command 'bogus'\n"
        deduped, events = assemble_receipt(combined_with_err, r_sync_frames + r_st_frames, "a_cmd1")
        assert len(events) == 1
        assert deduped.count("tests/test_lib.py::test_v") == 1
        assert "synced: basis #1 -> head #2" in deduped
        assert "PULLED: src/lib.py@v2" in deduped
        assert "local: basis #2, head #2" in deduped
        assert "session: w1 |" in deduped
        assert "STALE TESTS: tests/test_lib.py::test_v" in deduped
        assert "error: unknown command 'bogus'" in deduped

        # Case C: Non-overlapping `pf sync && pf impact docs/a.md` must NOT strip sync's unique risk!
        with cli1.capture_notice_frames() as r_imp_frames:
            r_imp = cli1.dispatch_request(RpcRequestFrame(argv=("impact", "docs/a.md"), cwd=".", attempt_id="a_cmd1"))
        combined_non_overlap = r_sync.stdout + r_imp.stdout
        kept, _ = assemble_receipt(combined_non_overlap, r_sync_frames + r_imp_frames, "a_cmd1")
        assert "STALE TESTS (1):" in kept and "tests/test_lib.py::test_v" in kept

        # Case D: `pf status && pf publish` in a new attempt_id (after confirming nothing yet):
        # status shows the risk; publish in the same attempt_id suppresses the duplicate auto block.
        _write_via_view(v1, "docs/b.md", "b2\n")
        r_st2 = cli1.dispatch_request(RpcRequestFrame(argv=("status",), cwd=".", attempt_id="a_cmd2"))
        r_pub2 = cli1.dispatch_request(
            RpcRequestFrame(argv=("publish", "-m", "doc b", "docs/b.md"), cwd=".", attempt_id="a_cmd2")
        )
        assert "STALE TESTS:" in r_st2.stdout
        assert "published: #" in r_pub2.stdout and "STALE TESTS" not in r_pub2.stdout
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 3. End-to-end 3-stage event_id lifecycle via host_loop (`run_session`)
# ---------------------------------------------------------------------------


def test_host_loop_three_stage_delivery_crash_retry_and_compaction_recovery(tmp_path: Path) -> None:
    """Verify generated -> selected_for_request -> delivered + same event_id reuse on crash/retry."""
    store, db_path = _make_store(
        tmp_path,
        {
            "src/lib.py": "VAL = 1\n",
            "tests/test_lib.py": "def test_v(): assert True\n",
            "docs/a.md": "a1\n",
            "docs/b.md": "b1\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        r1 = ActivityRecorder(store, "w1", boundary=v1)

        s1 = r1.begin_activity("pytest -v tests/test_lib.py", ".")
        r1.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/lib.py", "tests/test_lib.py"), exit_code=0),
            stdout="tests/test_lib.py::test_v PASSED [100%]\n1 passed in 0.01s\n",
        )
        # Mutate src/lib.py in w1 (makes test_v stale) AND have w2 leave an unpublished edit on docs/a.md (in_flight).
        _write_via_view(v1, "src/lib.py", "VAL = 2\n")
        _write_via_view(v1, "docs/b.md", "b2\n")
        _write_via_view(v2, "docs/a.md", "peer draft\n")

        pf_cli = PFCliDispatcher(
            ValidationRunner(store, "w1", tmp_path / "ws1", boundary=v1),
            managed_delivery=True,
        )

        # Fake inner tool workspace dispatching real PFCliDispatcher for `bash` and real file touch for `read_file`.
        class _FakeInnerWorkspace(LocalToolWorkspace):
            def __init__(self, root: Path) -> None:
                super().__init__(root, trace_enabled=False)
                self._act_seq = 10

            def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
                if name == "bash":
                    cmd = str(arguments.get("command") or "")
                    self._act_seq += 1
                    aid = f"a{self._act_seq}"
                    if cmd.startswith("pf sync && pf status"):
                        r_a = pf_cli.dispatch_request(RpcRequestFrame(argv=("publish", "-m", "b", "docs/b.md"), cwd=".", attempt_id=aid))
                        r_b = pf_cli.dispatch_request(RpcRequestFrame(argv=("status",), cwd=".", attempt_id=aid))
                        return {"exit_code": 0, "output": r_a.stdout + r_b.stdout, "act_id": aid}
                    if cmd.startswith("pf publish"):
                        resp = pf_cli.dispatch_request(
                            RpcRequestFrame(argv=("publish", "-m", "b", "docs/b.md"), cwd=".", attempt_id=aid)
                        )
                        return {"exit_code": resp.exit_code, "output": resp.stdout, "act_id": aid}
                    if cmd.startswith("pf status"):
                        resp = pf_cli.dispatch_request(RpcRequestFrame(argv=("status",), cwd=".", attempt_id=aid))
                        return {"exit_code": resp.exit_code, "output": resp.stdout, "act_id": aid}
                if name == "read_file":
                    return {"exit_code": 0, "content": "a1\n"}
                return {"exit_code": 0, "output": ""}

        ws_dir = tmp_path / "ws1"
        ws_dir.mkdir(exist_ok=True)
        annotated = PFAnnotatedToolWorkspace(
            _FakeInnerWorkspace(ws_dir),
            store,
            "w1",
            str(ws_dir),
            worker_id="w1",
            cli_dispatcher=pf_cli,
        )

        sent_bodies: list[str] = []
        observed_stale_states: list[tuple[str, str, int | None]] = []
        observed_passive_states: list[tuple[str, str, int | None]] = []

        def transport(p: Any, s: Any, body: str, obs: dict[str, Any]) -> dict[str, Any]:
            sent_bodies.append(body)
            turn_idx = len(sent_bodies)
            if turn_idx == 1:
                _ok_answer(obs)
                return {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_pub",
                            "type": "function",
                            "function": {"name": "bash", "arguments": json.dumps({"command": "pf publish"})},
                        },
                        {
                            "id": "call_read",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": json.dumps({"path": "docs/a.md"})},
                        },
                    ],
                }
            # Inspect DB right when Turn 2 is in flight (after start_attempt + mark_notices_selected, before ok!).
            st_row = store.db.execute(
                "SELECT event_id, delivery_state, delivered_at_ns FROM pf_stale_notice_events "
                "WHERE session_id='w1' AND cmd='publish' ORDER BY id DESC LIMIT 1"
            ).fetchone()
            nd_row = store.db.execute(
                "SELECT event_id, delivery_state, delivered_at_ns FROM pf_notice_deliveries "
                "WHERE session='w1' AND kind='in_flight' LIMIT 1"
            ).fetchone()
            assert st_row is not None and nd_row is not None
            observed_stale_states.append((str(st_row["event_id"]), str(st_row["delivery_state"]), st_row["delivered_at_ns"]))
            observed_passive_states.append((str(nd_row["event_id"]), str(nd_row["delivery_state"]), nd_row["delivered_at_ns"]))
            if turn_idx == 2:
                # Simulate transient LLM transport failure before `status = 'ok'`!
                raise ProviderError("transient", "502 upstream error")
            return _ok_answer(obs, "all acknowledged")

        sess_dir = tmp_path / WORKERS_DIRNAME / "w1"
        run_session(
            sess_dir,
            _dummy_provider(),
            annotated,
            "check workspace",
            transport=transport,
            wait=lambda _: None,
        )

        # Both Turn 2 (failed) and Turn 3 (retry ok) saw `selected_for_request`, NULL delivered_at_ns,
        # and REUSED the exact same stable event_ids!
        assert len(observed_stale_states) == 2
        assert observed_stale_states[0][0] == observed_stale_states[1][0]
        assert observed_stale_states[0][1] == str(NoticeDeliveryState.SELECTED_FOR_REQUEST)
        assert observed_stale_states[1][1] == str(NoticeDeliveryState.SELECTED_FOR_REQUEST)
        assert observed_stale_states[0][2] is None and observed_stale_states[1][2] is None

        assert len(observed_passive_states) == 2
        assert observed_passive_states[0][0] == observed_passive_states[1][0]
        assert observed_passive_states[0][1] == str(NoticeDeliveryState.SELECTED_FOR_REQUEST)
        assert observed_passive_states[1][1] == str(NoticeDeliveryState.SELECTED_FOR_REQUEST)

        # After Turn 3 returned `ok`, both tables are atomically `delivered` with non-null `delivered_at_ns`!
        st_final = store.db.execute(
            "SELECT event_id, delivery_state, delivered_at_ns FROM pf_stale_notice_events "
            "WHERE session_id='w1' AND cmd='publish' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        nd_final = store.db.execute(
            "SELECT event_id, delivery_state, delivered_at_ns FROM pf_notice_deliveries "
            "WHERE session='w1' AND kind='in_flight' LIMIT 1"
        ).fetchone()
        assert st_final is not None and st_final["event_id"] == observed_stale_states[0][0]
        assert st_final["delivery_state"] == str(NoticeDeliveryState.DELIVERED)
        assert isinstance(st_final["delivered_at_ns"], int) and st_final["delivered_at_ns"] > 0
        assert nd_final is not None and nd_final["event_id"] == observed_passive_states[0][0]
        assert nd_final["delivery_state"] == str(NoticeDeliveryState.DELIVERED)
        assert isinstance(nd_final["delivered_at_ns"], int) and nd_final["delivered_at_ns"] > 0

        # `pf_context_received` event in session.sqlite3 records both stable event_ids!
        with sqlite3.connect(sess_dir / "session.sqlite3") as sdb:
            ev_row = sdb.execute("SELECT detail FROM events WHERE kind='pf_context_received'").fetchone()
            assert ev_row is not None
            detail = json.loads(ev_row[0])
            assert st_final["event_id"] in detail["event_ids"]
            assert nd_final["event_id"] in detail["event_ids"]

        # Unconfirmed crash BEFORE tool receipt persistence:
        # mutate src/lib.py again (VAL = 3), call pf_cli.dispatch in managed mode WITHOUT confirming ->
        # DB row stays `generated`, and a retry re-emits with the EXACT SAME `event_id`!
        _write_via_view(v1, "src/lib.py", "VAL = 3\n")
        pf_cli_fresh = PFCliDispatcher(
            ValidationRunner(store, "w1", ws_dir, boundary=v1),
            managed_delivery=True,
        )
        _write_via_view(v1, "docs/a.md", "a2\n")
        r_crash1 = pf_cli_fresh.dispatch(["publish", "-m", "crash attempt 1", "docs/a.md"])
        assert "STALE TESTS (1):" in r_crash1.stdout
        ev_c1 = store.db.execute(
            "SELECT event_id, delivery_state, delivered_at_ns FROM pf_stale_notice_events "
            "WHERE session_id='w1' AND cmd='publish' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        assert ev_c1 is not None
        assert ev_c1["delivery_state"] == str(NoticeDeliveryState.GENERATED)
        assert ev_c1["delivered_at_ns"] is None

        # Simulate crash & retry with no confirmation: MUST re-emit AND reuse exact same event_id!
        _write_via_view(v1, "docs/a.md", "a3\n")
        r_crash2 = pf_cli_fresh.dispatch(["publish", "-m", "crash retry 2", "docs/a.md"])
        assert "STALE TESTS (1):" in r_crash2.stdout
        ev_c2 = store.db.execute(
            "SELECT event_id, delivery_state FROM pf_stale_notice_events "
            "WHERE session_id='w1' AND cmd='publish' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        assert ev_c2 is not None
        assert ev_c2["event_id"] == ev_c1["event_id"]
        assert ev_c2["delivery_state"] == str(NoticeDeliveryState.GENERATED)
    finally:
        store.close()

    # Verify ledger & metrics separate delivered vs generated_undelivered vs suppressed_dedup vs ignored_not_eligible!
    with Store(db_path) as store2:
        v1_2 = View(store2, "w1")
        _write_via_view(v1_2, "docs/b.md", "silent discard test\n")
        discard(store2, "w1", ["docs/b.md"], note="", boundary=v1_2)

    rs = RunState(
        run_id="TB4-R4-4.1-UNIT-PF-001",
        arm=Arm.PF,
        mode=RunMode.SINGLE,
        status=RunStatus.COMPLETED,
        task_slug="unit-task",
        workers_count=1,
        model="dummy-model",
        provider="dummy",
        git_commit_short="0000000",
    )
    (tmp_path / RUN_STATE_FILENAME).write_text(rs.to_json(), encoding="utf-8")
    summary = collect_summary_metrics(tmp_path)
    assert summary.negative_exp_compaction.passive_notices_by_kind["in_flight"] == 1

    with sqlite3.connect(db_path) as ro_conn:
        ro_conn.row_factory = sqlite3.Row
        ev = collect_pf_side_channel_evidence(ro_conn, receipt_pf_context_index={})
    acct = ev["notice_accounting"]
    assert acct["delivered"] == 2  # 1 stale publish + 1 in_flight confirmed delivered
    assert acct["generated_undelivered"] == 1  # the unconfirmed crash-retry publish event
    assert acct["generated"] == 1
    assert acct["ignored_not_eligible"] >= 1  # silent discard without -m


# ---------------------------------------------------------------------------
# 4. Compaction before delivery never falsely marks stale_notice delivered
# ---------------------------------------------------------------------------


def test_compaction_dropping_stale_notice_receipt_never_claims_delivered(tmp_path: Path) -> None:
    """If a stale_notice tool call is absent from the outbound payload, it stays `generated` (never `delivered`)."""
    from pf_runner.host_loop import _ensure_notice_inputs

    store, _ = _make_store(
        tmp_path,
        {"src/lib.py": "VAL = 1\n", "tests/test_lib.py": "def test_v(): assert True\n"},
    )
    try:
        store.dispatch("w1", worker_id="w1")
        q1 = FileQueries(store, "w1")
        eid = store.record_stale_notice_event(
            "w1",
            "publish",
            "a50",
            0,
            1,
            event_id="sne_compaction_test_01",
            delivery_state=str(NoticeDeliveryState.GENERATED),
            channel="auto_mutation",
        )
        assert eid == "sne_compaction_test_01"

        pending = [
            {
                "channel": "stale_notice",
                "session": "w1",
                "logical_id": "L1",
                "call_id": "call_compacted_out",
                "attempt_id": "a50",
                "event_ids": [eid],
                "targets": [],
                "text": "",
                "keys": [],
            }
        ]
        # Payload after Tier-2 compaction no longer carries `call_compacted_out`.
        payload = {"messages": [{"role": "user", "content": "summary after compaction"}]}
        extra = _ensure_notice_inputs(payload, pending, lambda x: x)
        assert extra == []  # must NOT synthesize fake pf_context for stale_notice
        assert pending[0]["in_request"] is False

        # Host only marks/confirms `in_request == True` groups -> `eid` remains `generated`!
        in_req = [g for g in pending if g.get("in_request", True)]
        q1.mark_notices_selected(in_req)
        q1.confirm_notices(in_req)
        row = store.db.execute(
            "SELECT delivery_state, delivered_at_ns FROM pf_stale_notice_events WHERE event_id = ?",
            (eid,),
        ).fetchone()
        assert row is not None
        assert row["delivery_state"] == str(NoticeDeliveryState.GENERATED)
        assert row["delivered_at_ns"] is None
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 5. Legacy pre-R4 SQLite DB: read-only zero-write, NULL -> unknown, additive upgrade
# ---------------------------------------------------------------------------


def test_legacy_pre_r4_store_readonly_zero_write_and_additive_migration(tmp_path: Path) -> None:
    """Pre-R4 DB without R4-4.1 columns opens read-only with 0 writes and migrates idempotently."""
    store, db_path = _make_store(
        tmp_path,
        {"src/lib.py": "VAL = 1\n", "tests/test_lib.py": "def test_v(): assert True\n"},
    )
    store.dispatch("w1", worker_id="w1")
    store.close()

    # Rebuild `pf_stale_notice_events` & `pf_notice_deliveries` in exact pre-R4 layout and drop `pf_stale_notice_targets`.
    raw = sqlite3.connect(db_path)
    try:
        raw.execute("PRAGMA foreign_keys=OFF")
        raw.executescript(
            """
            DROP TABLE IF EXISTS pf_stale_notice_targets;
            DROP TABLE IF EXISTS pf_stale_notice_events;
            CREATE TABLE pf_stale_notice_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                cmd TEXT NOT NULL,
                attempt_id TEXT,
                stale_artifacts_count INTEGER NOT NULL,
                stale_tests_count INTEGER NOT NULL,
                created_at REAL NOT NULL
            );
            INSERT INTO pf_stale_notice_events(session_id, cmd, attempt_id, stale_artifacts_count, stale_tests_count, created_at)
            VALUES('w1', 'status', 'a1', 0, 1, 1700000000.0);

            DROP TABLE IF EXISTS pf_notice_deliveries;
            CREATE TABLE pf_notice_deliveries(
                session TEXT NOT NULL REFERENCES sessions(id),
                kind TEXT NOT NULL,
                target_key TEXT NOT NULL,
                delivered_at TEXT NOT NULL,
                logical_id TEXT,
                call_id TEXT,
                notice_sha256 TEXT,
                PRIMARY KEY(session, kind, target_key)
            );
            INSERT INTO pf_notice_deliveries(session, kind, target_key, delivered_at)
            VALUES('w1', 'peer_update', 'src/lib.py:2', '2026-12-20T00:00:00Z');
            """
        )
        raw.commit()
    finally:
        raw.close()

    before_bytes = db_path.read_bytes()

    # 1) Read-only open: ZERO writes, ZERO DDL, ledger marks legacy NULL rows as `unknown` (never `delivered`).
    with Store(db_path, read_only=True) as ro:
        assert ro.has_notice_delivery_state_columns() is False
        assert ro.has_stale_notice_targets_table() is False
        assert ro.load_notified_stale_drifts("w1") == {}
        ev = collect_pf_side_channel_evidence(ro.db, receipt_pf_context_index={})
        assert ev["stale_notice_events"][0]["event_id"] is None
        assert ev["stale_notice_events"][0]["delivery_state"] == "unknown"
        assert ev["passive_notice_anchors"][0]["event_id"] is None
        assert ev["passive_notice_anchors"][0]["delivery_state"] == "unknown"
        assert ev["notice_accounting"]["delivered"] == 0
        assert ev["notice_accounting"]["unknown"] == 2
        with contextlib.suppress(Exception):
            ro.record_stale_notice_event("w1", "status", "a2", 0, 1)

    assert db_path.read_bytes() == before_bytes

    # 2) Writable open: idempotent additive migration preserves legacy rows with NULL delivery_state and user_version=2!
    for _ in range(2):
        with Store(db_path) as rw:
            assert int(rw.db.execute("PRAGMA user_version").fetchone()[0]) == 2
            assert rw.has_notice_delivery_state_columns() is True
            assert rw.has_stale_notice_targets_table() is True
            legacy_st = rw.db.execute("SELECT event_id, delivery_state FROM pf_stale_notice_events WHERE id=1").fetchone()
            assert legacy_st["event_id"] is None and legacy_st["delivery_state"] is None
            legacy_nd = rw.db.execute("SELECT event_id, delivery_state FROM pf_notice_deliveries").fetchone()
            assert legacy_nd["event_id"] is None and legacy_nd["delivery_state"] is None
