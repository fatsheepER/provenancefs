"""TB4-R4-4.4 unit & offline verification: English docs, switch boundaries, and checkpoint workflows.

Verifies every requirement from NOTE-613 §三.5, TB4-R4-1.3 §七, and TB4-R4-4.4:
1. Three-way consistency (`pf --help` & subcommand `--help`/usage errors vs real CLI receipts/exit codes
   vs assembled LLM HTTP requests across chat_completions and responses) for all key
   `Features(capture, read, manual, execute)` permutations, both N=1 and N=3.
2. Fresh runs vs legacy resumed runs (missing `workspace_checkpoints` stays all-off, never silently
   upgraded; env override emits `workspace_checkpoints_drift` warning without blocking; `refresh_system=True`
   syncs both live state and frozen retry payloads) and post-Tier-2 compaction preservation.
3. Real CLI receipts for coverage states (`verified_clean`, `stale`, `failed`, `unverified`, `unknown`,
   `ambiguous`), non-blocking stale publish, empty states, actionable failure recovery, and zero
   cross-session existence leakage for unauthorized checkpoint refs.
4. Task-agnostic offline historical workflows (find, single-file read, diff, isolated verification,
   manual-checkpoint execution limit `exact_delivery_required`, and explicit persistent-export boundary).
5. Arm symmetry (equal bullet depth, byte-identical shared task prompt for same N, zero task leakage,
   zero prescriptive or claim-board residue).
"""

from __future__ import annotations

import json
import stat
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pf_core.activity import ActivityRecorder
from pf_core.checkpoints import Access, Checkpoints, Features, Projection
from pf_core.cli import PFCliDispatcher
from pf_core.observer import CommandObservation
from pf_core.publication import publish
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_core.view import View
from pf_plugins.harbor.spec import ArtifactSpec
from pf_runner.compaction import (
    DEFAULT_COMPACT_TAIL_TOKENS,
    build_git_workspace_snapshot,
    build_pf_workspace_snapshot,
    compact_tier2,
)
from pf_runner.contracts import Arm
from pf_runner.delivery_checkpoints import DeliveryCheckpoints, resolve_checkpoint_features
from pf_runner.host_archive import archive, encode
from pf_runner.host_loop import LocalToolWorkspace, run_session
from pf_runner.host_provider import Provider
from pf_runner.level1_prompts import (
    ORIGINAL_TASK_HEADER,
    assemble_group_initial_messages,
    build_level1_system_prompt,
    build_level1_workspace_reference,
    build_pinned_task_context,
)
from pf_runner.single_prompts import build_post_fork_system_prompt, build_single_agent_system_prompt


def _synthetic_spec(tmp_path: Path) -> Any:
    task_dir = tmp_path / "generic-cli-task"
    task_dir.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(
        slug="generic-cli-tool",
        task_dir=task_dir,
        instruction_text="Update the CLI formatter to support structured records and keep unit checks green.",
        workdir="/app",
        artifacts=(ArtifactSpec(source="/app/out/report.txt"),),
    )


def _mock_chat_provider() -> Provider:
    return replace(
        Provider.opencode_deepseek_v41_flash(),
        endpoint="https://example.invalid/v1/chat/completions",
    )


def _mock_responses_provider() -> Provider:
    return replace(
        Provider.openai_gpt_62_sol(),
        endpoint="https://example.invalid/v1/responses",
    )


def _make_store_project(tmp_path: Path) -> SimpleNamespace:
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "app.py").write_text("def value():\n    return 1\n", encoding="utf-8")
    (seed / "helper.py").write_text("SCALE = 2\n", encoding="utf-8")
    (seed / "sub").mkdir()
    (seed / "sub" / "data.txt").write_text("seed-data\n", encoding="utf-8")
    (seed / "link.py").symlink_to("app.py")
    (seed / "pf.toml").write_text('[derived]\ninclude = ["*.out"]\n', encoding="utf-8")

    db_path = tmp_path / "store.sqlite3"
    store = Store.initialize(db_path, seed)
    for wid in ("w1", "w2", "w3"):
        store.dispatch(wid)
    view = View(store, "w1")

    def make_cli(
        session: str = "w1",
        *,
        features: Features | None = None,
        access: Access | None = None,
        at_base_runner: Any = None,
    ) -> PFCliDispatcher:
        eff_access = access if access is not None else Access(first=True)
        runner = ValidationRunner(
            store,
            session,
            tmp_path,
            boundary=view if session == "w1" else None,
            at_base_runner=at_base_runner,
        )
        return PFCliDispatcher(
            runner,
            checkpoints=features,
            checkpoint_context=lambda: eff_access,
        )

    return SimpleNamespace(store=store, view=view, cp=Checkpoints(store), cli=make_cli, db_path=db_path, root=tmp_path)


# ---------------------------------------------------------------------------
# 1. Three-way consistency across all key Features(capture, read, manual, execute)
# ---------------------------------------------------------------------------


_FEATURE_MATRIX = [
    pytest.param(Features(True, True, True, True), id="all-on-fresh-default"),
    pytest.param(Features(False, False, False, False), id="all-off-legacy-resume"),
    pytest.param(Features(True, False, True, True), id="manual-only-exec-blocked-by-no-read"),
    pytest.param(Features(True, True, False, True), id="delivery-read-exec-no-manual"),
    pytest.param(Features(True, True, True, False), id="read-manual-no-exec"),
    pytest.param(Features(False, True, True, True), id="no-capture-read-manual-exec"),
    pytest.param(Features(True, False, False, False), id="capture-only"),
]


@pytest.mark.parametrize("workers_count", [1, 3])
@pytest.mark.parametrize("features", _FEATURE_MATRIX)
def test_three_way_consistency_help_cli_and_assembled_requests(
    tmp_path: Path,
    workers_count: int,
    features: Features,
) -> None:
    """Verify CLI `--help`/usage errors, real CLI receipts, and assembled LLM requests agree 100%."""
    proj = _make_store_project(tmp_path)
    try:
        # Prepare a confirmed delivery checkpoint so `read=True` has something real to list/read.
        digest = proj.cp.prepare("step-1-delivery", publication=1, transform=Projection("publication-export.v1"))
        proj.cp.bind("step-1-delivery", digest=digest, policy="publication-export.v1")
        access = proj.cp.expose(("w1", "w2", "w3"), ["step-1-delivery"])

        recorded_isolated: list[tuple[str, list[str]]] = []

        def _fake_at_base(**kwargs: Any) -> Any:
            recorded_isolated.append((str(kwargs["publication"]), list(kwargs["argv"])))
            return SimpleNamespace(returncode=0, stdout=b"isolated-ok\n", stderr=b"", duration_ms=5, timed_out=False, cancelled=False)

        cli = proj.cli("w1", features=features, access=access, at_base_runner=_fake_at_base)

        # ---- Surface 1: CLI help & feature-aware usage errors ----
        top_help = cli.dispatch(["--help"]).stdout
        cat_help = cli.dispatch(["cat", "--help"]).stdout
        diff_help = cli.dispatch(["diff", "--help"]).stdout
        run_help = cli.dispatch(["run", "--help"]).stdout
        run_bad = cli.dispatch(["run", "--bogus-flag", "--", "true"])
        diff_bad = cli.dispatch(["diff", "--from", "1"])

        assert run_bad.exit_code == 2
        assert diff_bad.exit_code == 2

        can_list = features.read or features.manual
        can_exec_cp = features.read and features.execute

        if features.manual:
            assert "pf checkpoint [-m TEXT]" in top_help
            cp_help = cli.dispatch(["checkpoint", "--help"])
            assert cp_help.exit_code == 0
            assert "cat" in cp_help.stdout and "diff" in cp_help.stdout
        else:
            assert "pf checkpoint [" not in top_help
            assert cli.dispatch(["checkpoint", "--help"]).exit_code == 2
            assert cli.dispatch(["help", "checkpoint"]).exit_code == 2

        if can_list:
            assert "pf checkpoints" in top_help
            cps_help = cli.dispatch(["checkpoints", "--help"])
            assert cps_help.exit_code == 0
            assert "--to REF|current" in diff_help
            assert "--to REF|current" in diff_bad.stdout
            assert "--at REF" in cat_help
            if features.read and not features.manual:
                assert "--event delivery" in cps_help.stdout
                assert "manual" not in cps_help.stdout
            elif features.manual and not features.read:
                assert "--event manual" in cps_help.stdout
                assert "delivery" not in cps_help.stdout
                assert "cp:prev" not in cps_help.stdout
                assert "cp:prev" not in cat_help
                assert "cp:prev" not in diff_help
            else:
                assert "--event manual|delivery" in cps_help.stdout
                assert "cp:prev" in cat_help
        else:
            assert "pf checkpoints" not in top_help
            assert "cp:prev" not in top_help
            assert "cp:prev" not in cat_help
            assert "cp:prev" not in diff_help
            assert "--to REF|current" not in diff_help
            assert "--to REF|current" not in diff_bad.stdout
            assert "--to PUB" in diff_bad.stdout
            assert cli.dispatch(["checkpoints", "--help"]).exit_code == 2
            assert cli.dispatch(["help", "checkpoints"]).exit_code == 2

        if can_exec_cp:
            assert "pf run --at cp:prev" in top_help
            assert "pf run --at cp:prev" in run_help
            assert "--at PUB|cp:prev" in run_bad.stdout
        else:
            assert "pf run --at cp:prev" not in top_help
            assert "pf run --at cp:prev" not in run_help
            assert "cp:prev" not in run_bad.stdout

        # ---- Surface 2: Real CLI receipts & exit codes ----
        r_save = cli.dispatch(["checkpoint", "-m", "snap-1"])
        r_list = cli.dispatch(["checkpoints", "--json"])
        r_diff_cur = cli.dispatch(["diff", "--from", "1", "--to", "current"])
        r_cat_prev = cli.dispatch(["cat", "--at", "cp:prev", "app.py"])
        r_run_prev = cli.dispatch(["run", "--at", "cp:prev", "--", "echo", "ok"])
        r_run_pub = cli.dispatch(["run", "--at", "1", "--", "echo", "ok"])

        assert r_run_pub.exit_code == 0, "Publication isolated run must always work regardless of checkpoint switches"

        if features.manual:
            assert r_save.exit_code == 0 and "cp:1" in r_save.stdout
        else:
            assert r_save.exit_code == 2 and "unknown command" in r_save.stdout

        if can_list:
            assert r_list.exit_code == 0
            listed = json.loads(r_list.stdout)
            refs = {item["ref"] for item in listed.get("checkpoints", ())}
            if features.manual:
                assert "cp:1" in refs
            else:
                assert "cp:1" not in refs
            if features.read:
                assert "cp:t1" in refs
            else:
                assert "cp:t1" not in refs
            assert r_diff_cur.exit_code == 0
        else:
            assert r_list.exit_code == 2 and "unknown command" in r_list.stdout
            assert r_diff_cur.exit_code == 2

        if features.read:
            assert r_cat_prev.exit_code == 0 and "return 1" in r_cat_prev.stdout
        elif features.manual:
            # Read disabled while manual enabled -> cp:prev unavailable, and hint must NOT advertise `--event delivery`!
            assert r_cat_prev.exit_code == 1
            assert "checkpoint_unavailable" in r_cat_prev.stderr
            assert "--event delivery" not in r_cat_prev.stderr
        else:
            assert r_cat_prev.exit_code == 2

        if can_exec_cp:
            assert r_run_prev.exit_code == 0 and "isolated-ok" in r_run_prev.stdout
        else:
            assert r_run_prev.exit_code == 2

        # ---- Surface 3: Real assembled LLM HTTP requests (Chat Completions + Responses) ----
        spec = _synthetic_spec(tmp_path)
        pf_msgs = assemble_group_initial_messages(
            spec, arm=Arm.PF, workers_count=workers_count, checkpoint_features=features
        )
        git_msgs = assemble_group_initial_messages(
            spec, arm=Arm.GIT, workers_count=workers_count, checkpoint_features=features
        )

        # Same-N task prompts stay byte-identical and bullet depth stays equal.
        assert pf_msgs[1]["content"] == git_msgs[1]["content"]
        pf_ref = build_level1_workspace_reference(Arm.PF, workers_count=workers_count, checkpoint_features=features)
        git_ref = build_level1_workspace_reference(Arm.GIT, workers_count=workers_count)
        assert pf_ref.count("\n- ") == git_ref.count("\n- ")

        ws_dir = tmp_path / f"ws-n{workers_count}-{int(features.capture)}{int(features.read)}{int(features.manual)}{int(features.execute)}"
        ws_dir.mkdir(exist_ok=True)
        for proto_name, prov in (("chat", _mock_chat_provider()), ("responses", _mock_responses_provider())):
            seen: list[dict[str, Any]] = []

            def _transport(_p: Provider, _sid: str, body: str, observed: dict[str, Any], _bucket: list[dict[str, Any]] = seen) -> dict[str, Any]:
                _bucket.append(json.loads(body))
                observed["http_status"] = 200
                observed["done"] = True
                observed["finish"] = "stop"
                observed["usage"] = {"prompt_tokens": 120, "completion_tokens": 10}
                return {"role": "assistant", "content": "done"}

            sess_dir = tmp_path / f"sess-{proto_name}-n{workers_count}-{id(features)}"
            run_session(
                sess_dir,
                prov,
                LocalToolWorkspace(ws_dir, trace_enabled=False),
                task=pf_msgs[1]["content"],
                system=pf_msgs[0]["content"],
                pinned_task_context=build_pinned_task_context(pf_msgs[1]["content"]),
                transport=_transport,
                wait=lambda _s: None,
            )
            assert len(seen) == 1
            sys_wire = (
                seen[0]["messages"][0]["content"]
                if proto_name == "chat"
                else seen[0]["input"][0]["content"]
            )
            assert ("pf checkpoint [" in sys_wire) == features.manual
            assert ("pf checkpoints" in sys_wire) == can_list
            assert ("cp:prev" in sys_wire) == features.read
            assert ("pf run --at cp:prev" in sys_wire) == can_exec_cp
            assert ("--to REF|current" in sys_wire) == can_list
            if workers_count == 1:
                assert "cp:tN" not in sys_wire
                assert "peer" not in sys_wire.lower()
            else:
                assert ("cp:tN" in sys_wire) == features.read
    finally:
        proj.view.destroy()
        proj.store.close()


# ---------------------------------------------------------------------------
# 2. Legacy resume inheritance, drift warnings, refresh_system, & compaction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("workers_count", [1, 3])
@pytest.mark.parametrize("proto_name", ["chat", "responses"])
def test_resume_legacy_vs_new_refresh_system_and_post_compaction_consistency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workers_count: int,
    proto_name: str,
) -> None:
    """Verify legacy resume stays all-off, env override warns without blocking, and compaction keeps system verbatim."""
    for key in ("CAPTURE", "READ", "MANUAL", "EXECUTE"):
        monkeypatch.delenv(f"PF_CHECKPOINT_{key}", raising=False)

    # 1. Fresh run defaults all 4 ON; legacy saved config without `workspace_checkpoints` stays all OFF.
    fresh_warnings: list[Any] = []
    assert resolve_checkpoint_features(None, fresh_warnings) == Features(True, True, True, True)
    assert fresh_warnings == []

    legacy_warnings: list[Any] = []
    legacy_features = resolve_checkpoint_features({"arm": "pf", "workers_count": workers_count}, legacy_warnings)
    assert legacy_features == Features(False, False, False, False)
    assert legacy_warnings == []

    # 2. Resuming a new run with PF_CHECKPOINT_EXECUTE=0 warns (drift) without blocking and disables execute.
    monkeypatch.setenv("PF_CHECKPOINT_EXECUTE", "0")
    drift_warnings: list[Any] = []
    drifted = resolve_checkpoint_features(
        {"workspace_checkpoints": {"capture": True, "read": True, "manual": True, "execute": True}},
        drift_warnings,
    )
    assert drifted == Features(True, True, True, False)
    assert [w.code for w in drift_warnings] == ["workspace_checkpoints_drift"]
    monkeypatch.delenv("PF_CHECKPOINT_EXECUTE", raising=False)

    # 3. `refresh_system=True` updates persisted system prompt on resume so disabled features vanish from wire request.
    spec = _synthetic_spec(tmp_path)
    ws_dir = tmp_path / f"ws-resume-n{workers_count}-{proto_name}"
    ws_dir.mkdir(exist_ok=True)
    sess_dir = tmp_path / f"sess-resume-n{workers_count}-{proto_name}"
    prov = _mock_chat_provider() if proto_name == "chat" else _mock_responses_provider()

    all_on_sys = build_level1_system_prompt(
        Arm.PF, workers_count=workers_count, checkpoint_features=Features(True, True, True, True)
    )
    no_exec_sys = build_level1_system_prompt(
        Arm.PF, workers_count=workers_count, checkpoint_features=Features(True, True, True, False)
    )
    all_off_sys = build_level1_system_prompt(
        Arm.PF, workers_count=workers_count, checkpoint_features=Features(False, False, False, False)
    )
    task_prompt = assemble_group_initial_messages(spec, arm=Arm.PF, workers_count=workers_count)[1]["content"]

    seg1_wire: list[dict[str, Any]] = []
    paused_once = False

    def _seg1_transport(_p: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        nonlocal paused_once
        seg1_wire.append(json.loads(body))
        observed["http_status"] = 200
        observed["done"] = True
        observed["finish"] = "tool_calls"
        observed["usage"] = {"prompt_tokens": 100, "completion_tokens": 15}
        paused_once = True
        return {
            "role": "assistant",
            "content": "Checking workspace.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "bash", "arguments": json.dumps({"command": "echo hi"})},
                }
            ],
        }

    st1 = run_session(
        sess_dir,
        prov,
        LocalToolWorkspace(ws_dir, trace_enabled=False),
        task=task_prompt,
        system=all_on_sys,
        pinned_task_context=build_pinned_task_context(task_prompt),
        transport=_seg1_transport,
        pause_requested=lambda: paused_once,
        wait=lambda _s: None,
    )
    assert st1["phase"] != "complete"

    # Resume with execute disabled + refresh_system=True.
    seg2_wire: list[dict[str, Any]] = []

    def _seg2_transport(_p: Provider, _sid: str, body: str, observed: dict[str, Any]) -> dict[str, Any]:
        seg2_wire.append(json.loads(body))
        observed["http_status"] = 200
        observed["done"] = True
        observed["finish"] = "stop"
        observed["usage"] = {"prompt_tokens": 140, "completion_tokens": 12}
        return {"role": "assistant", "content": "Finished."}

    st2 = run_session(
        sess_dir,
        prov,
        LocalToolWorkspace(ws_dir, trace_enabled=False),
        task=None,
        system=no_exec_sys,
        refresh_system=True,
        pinned_task_context=build_pinned_task_context(task_prompt),
        transport=_seg2_transport,
        wait=lambda _s: None,
    )
    assert st2["phase"] == "complete"
    assert len(seg2_wire) == 1
    resumed_sys = seg2_wire[0]["messages"][0]["content"] if proto_name == "chat" else seg2_wire[0]["input"][0]["content"]
    assert resumed_sys == no_exec_sys
    assert "pf run --at cp:prev" not in resumed_sys
    assert "pf checkpoints" in resumed_sys

    # 4. Tier-2 compaction preserves the exact feature-scoped system prompt (including all-off legacy) verbatim.
    history: list[dict[str, Any]] = [
        {"role": "system", "content": all_off_sys},
        {"role": "user", "content": task_prompt},
    ]
    for idx in range(1, 7):
        cid = f"c_{idx}"
        history.append(
            {
                "role": "assistant",
                "content": f"Step {idx}",
                "tool_calls": [{"id": cid, "type": "function", "function": {"name": "bash", "arguments": '{"command":"ls"}'}}],
            }
        )
        history.append({"role": "tool", "tool_call_id": cid, "content": encode({"exit_code": 0, "output": "x" * 6000})})

    def _compact_transport(_p: Provider, _sid: str, _body: str, observed: dict[str, Any]) -> dict[str, Any]:
        observed["http_status"] = 200
        observed["done"] = True
        observed["finish"] = "stop"
        observed["usage"] = {"prompt_tokens": 500, "completion_tokens": 60}
        return {
            "role": "assistant",
            "content": (
                "## 当前目标与进展\n- Progress\n\n"
                "## 已完成改动与产物\n- app.py\n\n"
                "## 已验证通过与失败项\n- none\n\n"
                "## 已排除的死胡同与约束\n- none\n\n"
                "## 未决问题与下一步\n- finish\n"
            ),
        }

    snap_cb = (
        (lambda: build_pf_workspace_snapshot(lambda: "session: w1 | drafts: 0", board_list_fn=None))
        if workers_count == 1
        else (lambda: build_pf_workspace_snapshot(lambda: "session: w1 | drafts: 0", board_status_fn=lambda: "phase: running"))
    )
    with archive(tmp_path / f"compact-legacy-n{workers_count}-{proto_name}") as db:
        compacted = compact_tier2(
            history,
            _mock_chat_provider(),
            session_id="s1",
            db=db,
            snapshot_callback=snap_cb,
            tail_tokens=DEFAULT_COMPACT_TAIL_TOKENS,
            transport=_compact_transport,
            pinned_task_context=build_pinned_task_context(task_prompt),
        )
    assert compacted.messages[0]["content"] == all_off_sys
    assert "pf checkpoint" not in compacted.messages[0]["content"]
    assert "cp:prev" not in compacted.messages[0]["content"]
    assert ORIGINAL_TASK_HEADER in compacted.messages[1]["content"]

    # Post-fork & single-agent helpers forward explicit checkpoint_features cleanly.
    assert "pf checkpoint" not in build_single_agent_system_prompt(Arm.PF, checkpoint_features=Features(False, False, False, False))
    assert "pf checkpoint" not in build_post_fork_system_prompt(Arm.PF, checkpoint_features=Features(False, False, False, False))
    assert "git archive <ref>" in build_single_agent_system_prompt(Arm.GIT)
    assert build_git_workspace_snapshot(lambda: "## main", board_list_fn=None)


# ---------------------------------------------------------------------------
# 3. Coverage states, empty/unknown meanings, failure recovery, & isolation
# ---------------------------------------------------------------------------


def test_documented_coverage_states_empty_meanings_and_failure_recovery(tmp_path: Path) -> None:
    """Verify real CLI receipts match documented coverage states, non-blocking stale publish, and error hints."""
    proj = _make_store_project(tmp_path)
    try:
        # Fresh DeliveryCheckpoints defaults to Access(first=True), so single-step `cp:prev` -> `no_previous_delivery`.
        dc = DeliveryCheckpoints(proj.db_path, "run-1", "generic-cli-tool", session="w1", features=Features())
        cli = proj.cli("w1", features=Features(), access=dc.context())

        # Empty states match docs.
        assert cli.dispatch(["checkpoints"]).stdout == "total: 0\n"
        assert "0" in cli.dispatch(["diff"]).stdout.lower() or "no" in cli.dispatch(["diff"]).stdout.lower()

        # Single-step / step-1 `cp:prev` gives actionable `no_previous_delivery`.
        r_prev = cli.dispatch(["cat", "--at", "cp:prev", "app.py"])
        assert r_prev.exit_code == 1 and not r_prev.stdout
        assert "no_previous_delivery" in r_prev.stderr
        assert "pf checkpoints" in r_prev.stderr

        # Unverified path: empty stale list does NOT mean verified_clean!
        imp_unv = cli.dispatch(["impact", "app.py"])
        chk_unv = cli.dispatch(["check", "app.py"])
        assert imp_unv.exit_code == 0 and chk_unv.exit_code == 0
        assert "coverage: unverified" in imp_unv.stdout
        assert "coverage: unverified" in chk_unv.stdout
        assert "STALE ARTIFACTS: none" in imp_unv.stdout

        # Create sub/test_app.py and record a passing pytest check via ActivityRecorder -> verified_clean!
        fh_t = proj.view.create("sub/test_app.py", stat.S_IFREG | 0o644, 1)
        proj.view.write(fh_t, b"def test_value(): assert True\n", 0, 1)
        proj.view.release(fh_t)
        proj.view.freeze_all()

        rec = ActivityRecorder(proj.store, "w1", boundary=proj.view)
        s_pass = rec.begin_activity("pytest -v sub/test_app.py", ".")
        rec.finish_activity(
            s_pass,
            observation=CommandObservation(read_paths=("app.py", "sub/test_app.py"), exit_code=0),
            stdout="sub/test_app.py::test_value PASSED [100%]\n1 passed in 0.01s\n",
        )
        aid_pass = s_pass.act_id

        # Verified clean before editing app.py.
        imp_clean = cli.dispatch(["impact", "app.py"])
        assert "coverage: verified_clean" in imp_clean.stdout

        # Edit app.py -> stale test, non-blocking publish succeeds!
        fh_a = proj.view.open("app.py", 2, 1)  # O_RDWR
        proj.view.truncate("app.py", 0, 1, fh=fh_a)
        proj.view.write(fh_a, b"def value():\n    return 2\n", 0, 1)
        proj.view.release(fh_a)
        proj.view.freeze_all()

        imp_stale = cli.dispatch(["impact", "app.py"])
        assert "coverage: stale" in imp_stale.stdout
        assert "STALE TESTS:" in imp_stale.stdout
        pub_res = cli.dispatch(["publish", "-m", "update value despite stale test"])
        assert pub_res.exit_code == 0, "Stale tests must NEVER block publish"

        # Record a failing rerun on current app.py -> `failed` coverage shown explicitly.
        s_fail = rec.begin_activity("pytest -v sub/test_app.py", ".")
        rec.finish_activity(
            s_fail,
            observation=CommandObservation(read_paths=("app.py", "sub/test_app.py"), exit_code=1),
            stdout="sub/test_app.py::test_value FAILED [100%]\n1 failed in 0.01s\n",
        )
        imp_fail = cli.dispatch(["impact", "app.py"])
        assert "coverage: failed" in imp_fail.stdout
        assert "FAILED TESTS:" in imp_fail.stdout

        # Expand handle via `pf show aN` and structured `--toon` / `--json`.
        show_act = cli.dispatch(["show", aid_pass])
        assert show_act.exit_code == 0 and aid_pass in show_act.stdout
        imp_toon = cli.dispatch(["impact", "app.py", "--toon"])
        assert imp_toon.exit_code == 0 and "coverage_status" in imp_toon.stdout

        # Save manual checkpoint -> private to w1; unauthorized w2 gets identical response to nonexistent cp:9.
        assert cli.dispatch(["checkpoint", "-m", "before-refactor"]).exit_code == 0
        w2_cli = proj.cli("w2", features=Features(), access=Access(first=True))
        assert w2_cli.dispatch(["checkpoints"]).stdout == "total: 0\n"
        r_unauth = w2_cli.dispatch(["cat", "--at", "cp:1", "app.py"])
        r_missing = w2_cli.dispatch(["cat", "--at", "cp:9", "app.py"])
        assert r_unauth.exit_code == 1 and r_unauth == r_missing

        # Without an at_base_runner -> actionable `isolation_unavailable`; with one -> `exact_delivery_required`.
        r_no_iso = cli.dispatch(["run", "--at", "cp:1", "--", "true"])
        assert r_no_iso.exit_code == 1 and "isolation_unavailable" in r_no_iso.stdout
        cli.runner.at_base_runner = lambda **_: pytest.fail("manual checkpoint must never execute")
        r_manual_exec = cli.dispatch(["run", "--at", "cp:1", "--", "true"])
        assert r_manual_exec.exit_code == 1
        assert "exact_delivery_required" in r_manual_exec.stdout
        assert "manual checkpoints support cat/diff only" in r_manual_exec.stdout

        # Actionable cat/diff error codes and hints.
        for bad_path, expected_code in (
            ("sub", "is_directory"),
            ("link.py", "is_symlink"),
            ("link.py/child", "intermediate_symlink"),
            ("nope.py", "path_missing"),
            ("../outside", "outside_workspace"),
        ):
            r = cli.dispatch(["cat", "--at", "cp:1", bad_path])
            assert r.exit_code != 0 and not r.stdout and expected_code in r.stderr
    finally:
        proj.view.destroy()
        proj.store.close()


# ---------------------------------------------------------------------------
# 4. Offline historical workflow & explicit export-boundary verification
# ---------------------------------------------------------------------------


def test_offline_history_workflow_find_read_compare_reverify_and_export_boundary(tmp_path: Path) -> None:
    """Verify find/read/compare/isolated-reverify on a generic multi-file repo and document export boundary."""
    proj = _make_store_project(tmp_path)
    try:
        # Publish v2 changing app.py.
        fh = proj.view.open("app.py", 2, 1)
        proj.view.truncate("app.py", 0, 1, fh=fh)
        proj.view.write(fh, b"def value():\n    return 42\n", 0, 1)
        proj.view.release(fh)
        proj.view.freeze_all()
        pub2 = publish(proj.store, "w1", "bump value to 42")
        assert pub2.state == "published"

        # Bind confirmed delivery at pub:1 (previous delivery) and save manual draft checkpoint cp:1.
        digest = proj.cp.prepare("del-1", publication=1, transform=Projection("publication-export.v1"))
        proj.cp.bind("del-1", digest=digest, policy="publication-export.v1")
        access = proj.cp.expose(("w1",), ["del-1"])

        # Add an active unpublished draft breaking app.py.
        fh2 = proj.view.open("app.py", 2, 1)
        proj.view.truncate("app.py", 0, 1, fh=fh2)
        proj.view.write(fh2, b"def value():\n    return -1  # draft\n", 0, 1)
        proj.view.release(fh2)
        proj.view.freeze_all()

        seen_isolated_trees: list[dict[str, str]] = []

        def _inspecting_at_base_runner(*, store: Store, publication: int, argv: list[str], **_kw: Any) -> Any:
            rows = store.publication_snapshot(publication)
            files = {}
            for r in rows:
                if stat.S_ISREG(int(r["mode"])) and r["sha256"]:
                    files[r["path"]] = store.read_tier1_bytes(r["sha256"]).decode("utf-8", "replace")
            seen_isolated_trees.append(files)
            return SimpleNamespace(
                returncode=0,
                stdout=f"ran {' '.join(argv)} on {len(files)} files\n".encode(),
                stderr=b"",
                duration_ms=3,
                timed_out=False,
                cancelled=False,
            )

        cli = proj.cli("w1", features=Features(), access=access, at_base_runner=_inspecting_at_base_runner)

        # Save manual checkpoint capturing the draft.
        r_cp = cli.dispatch(["checkpoint", "-m", "draft-snapshot"])
        assert r_cp.exit_code == 0 and "cp:1" in r_cp.stdout

        # 1. Find historical versions & checkpoints.
        assert "bump value to 42" in cli.dispatch(["log"]).stdout
        listed = json.loads(cli.dispatch(["checkpoints", "--json", "--fields", "ref,event,alias,paths"]).stdout)
        by_ref = {item["ref"]: item for item in listed["checkpoints"]}
        assert by_ref["cp:t1"]["alias"] == "cp:prev"
        assert by_ref["cp:1"]["event"] == "manual"
        assert "app.py" in by_ref["cp:t1"]["paths"]

        # 2. Single-file read across pub:1, pub:2, cp:prev, and manual cp:1.
        assert "return 1" in cli.dispatch(["cat", "--at", "1", "app.py"]).stdout
        assert "return 42" in cli.dispatch(["cat", "--at", "2", "app.py"]).stdout
        assert "return 1" in cli.dispatch(["cat", "--at", "cp:prev", "app.py"]).stdout
        assert "return -1" in cli.dispatch(["cat", "--at", "cp:1", "app.py"]).stdout

        # 3. Compare historical trees and current draft.
        assert cli.dispatch(["diff", "--from", "1", "--to", "2", "--name-only"]).stdout == "app.py\n"
        assert cli.dispatch(["diff", "--from", "cp:prev", "--to", "current", "--name-only"]).stdout == "app.py\n"
        assert cli.dispatch(["diff", "--from", "cp:1", "--to", "current", "--name-only"]).stdout == ""

        # 4. Isolated re-verification on pub:1 AND cp:prev without touching active draft.
        r_pub1 = cli.dispatch(["run", "--at", "1", "--", "verify"])
        r_prev = cli.dispatch(["run", "--at", "cp:prev", "--", "verify"])
        assert r_pub1.exit_code == 0 and r_prev.exit_code == 0
        assert len(seen_isolated_trees) == 2
        assert "return 1" in seen_isolated_trees[0]["app.py"]
        assert "return 1" in seen_isolated_trees[1]["app.py"]
        # Active draft remains completely untouched.
        assert "return -1" in cli.dispatch(["cat", "app.py"]).stdout

        # 5. Export boundary evidence:
        #    - Manual checkpoint cannot be executed via `pf run --at` (`exact_delivery_required`).
        #    - No `pf export` / `pf archive` subcommand exists (unknown command, exit 2).
        r_manual_run = cli.dispatch(["run", "--at", "cp:1", "--", "verify"])
        assert r_manual_run.exit_code == 1 and "exact_delivery_required" in r_manual_run.stdout
        r_export = cli.dispatch(["export", "--at", "1", "/tmp/out"])
        assert r_export.exit_code == 2 and "unknown command" in r_export.stdout
    finally:
        proj.view.destroy()
        proj.store.close()
