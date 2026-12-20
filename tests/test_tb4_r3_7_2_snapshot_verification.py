"""TB4-R3-7.2 comprehensive test suite: binding submission snapshots and verification results (R05).

Covers all 4 arms (`{N=1, N=3} × {Git, PF}`) with zero paid LLM calls:
1. Layer 1 (Unit & Primitive Contracts):
   - Unified `pf.manifest.v1` directory digest parity across first export (`snapshot_workspace_clean`),
     resume (`trunk_gate`), ledger (`ledger`), and `step_verification`.
   - Digest stability under relocation, mtime drift, and read-only sealing (`seal_tree_readonly`),
     explicit classification of `readonly_seal_mode_changes` vs tampering (file bytes, exec bits,
     empty directories, relative symlink targets, entry types).
   - Legacy algorithm recognition & verification (`legacy.trunk_gate.v0`, `legacy.harbor_artifacts.v0`).
   - Full `SubmissionIdentity` + `VerifierIdentity` cryptographic binding (including N=3 trunk
     version & acceptance epoch).
   - Isolated verifier execution proving a mutating verifier can NEVER alter sealed artifacts.
   - Offline ledger reconstruction from valid receipts (`rebuild_chain_summary_from_receipts` +
     `collect_summary_metrics`) and rejection/quarantine of tampered receipts.
2. Layer 2 (Full 4-Arm `{N=1, N=3} × {Git, PF}` R05 Matrix):
   - Export interruption (`.submission.tmp.*` cleanup & atomic publish).
   - Verify interruption (intact snapshot reused, prior attempt logs preserved, re-verify only).
   - Receipt written but ledger (`chain_report.json` / `summary.json`) missing (offline rebuild +
     zero-regrade resume reuse).
   - W5 tampering (`out_step1.txt` corrupted after `verification.json`/`current.json`):
     * N=3 Git/PF rebuild from verifiable `git_commit:<sha>` / `pf_publication:pub:<N>` & re-verify.
     * N=1 Git/PF (uncommitted) & N=3 (unresolvable source) quarantine old score, emit Warning,
       mark `verification_pending` with `reward=None` without blocking `--resume`.
   - Verifier config change (re-verify only on intact snapshot, preserve attempt logs, new attempt).
   - Legacy digest resume (`legacy.harbor_artifacts.v0` & `legacy.trunk_gate.v0`, intact reuse &
     tamper detection).
   - No backfill of an earlier submission from a later step's workspace/trunk (Step 1 tampered
     after Step 2 already mutated workspace/trunk).
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest

import pf_runner.orchestrator as orch_mod
from pf_plugins.harbor.artifacts import (
    LEGACY_MANIFEST_ALGORITHM_HARBOR_V0,
    LEGACY_MANIFEST_ALGORITHM_TRUNK_GATE_V0,
    MANIFEST_ALGORITHM_V1,
    build_workspace_manifest,
    classify_permission_change,
    compute_legacy_harbor_manifest_digest,
    compute_legacy_trunk_gate_manifest_digest,
    seal_tree_readonly,
    snapshot_workspace_clean,
    unseal_tree_writable,
    verify_workspace_manifest,
)
from pf_plugins.harbor.artifacts import (
    compute_workspace_manifest_digest as harbor_compute_digest,
)
from pf_plugins.harbor.results import VerificationResult
from pf_runner.contracts import (
    RUN_CONFIG_FILENAME,
    RUN_STATE_FILENAME,
    STEPS_DIRNAME,
    SUMMARY_FILENAME,
    VERIFIER_DIRNAME,
    Arm,
    RunMode,
    RunStatus,
    StepPhase,
)
from pf_runner.ledger import compute_workspace_manifest_digest as ledger_compute_digest
from pf_runner.metrics import _compute_outcome_metrics, collect_summary_metrics
from pf_runner.orchestrator import MultiWorkerOrchestrator, RunConfig
from pf_runner.run_lock import ChainStateStore
from pf_runner.single_agent import SingleAgentConfig, _SingleAgentRunner
from pf_runner.step_verification import (
    ATTEMPTS_DIRNAME,
    CURRENT_POINTER_FILENAME,
    MANIFEST_FILENAME,
    QUARANTINED_DIRNAME,
    RECEIPT_FILENAME,
    SUBMISSION_META_FILENAME,
    SUBMISSION_STAGING_PREFIX,
    SUBMISSIONS_DIRNAME,
    VERIFICATION_JSON_FILENAME,
    VERIFICATION_PENDING_STATUS,
    SubmissionIdentity,
    SubmissionType,
    compute_verifier_identity,
    publish_submission_generation,
    rebuild_chain_summary_from_receipts,
    resolve_or_verify_step_submission,
    rmtree_force,
    run_isolated_verification,
)
from pf_runner.step_verification import (
    compute_workspace_manifest_digest as sv_compute_digest,
)
from pf_runner.trunk_gate import compute_workspace_manifest_digest as trunk_gate_compute_digest
from tests.test_tb4_r3_4_5_multistep_progression import (
    _create_synthetic_3step_harbor_task,
    _dummy_provider,
    _HostOnlyGitRuntime,
    _HostOnlyPFRuntime,
    _install_fake_pf_mounted_session,
    _make_host_only_bin_dir,
    _patch_host_only_image_inspect,
    _seed_tree,
    _synthetic_3step_verifier,
    _SyntheticMultiStepAdapter,
)
from tests.test_tb4_r3_4_6_multistep_resume_watch import (
    _make_n1_scripted_transport,
    _make_n3_scripted_transport_factory,
)


def _create_rich_tree(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "out_step1.txt").write_text("STEP1_OK\n", encoding="utf-8")
    (root / "script.sh").write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    os.chmod(root / "script.sh", 0o755)
    os.chmod(root / "out_step1.txt", 0o644)
    (root / "empty_dir").mkdir()
    (root / "nested").mkdir()
    (root / "nested" / "deep_empty").mkdir()
    (root / "nested" / "data.bin").write_bytes(b"\x00\x01\x02hello\xff")
    os.symlink("out_step1.txt", root / "rel_link.txt")
    os.symlink("../out_step1.txt", root / "nested" / "up_link.txt")
    return root


# ===========================================================================
# LAYER 1 — Unit & Primitive Contracts
# ===========================================================================


def test_l1_unified_manifest_digest_parity_and_sensitivity(tmp_path: Path) -> None:
    """First export, resume, trunk_gate, ledger, and step_verification produce identical v1 digests."""
    src = _create_rich_tree(tmp_path / "src")
    snap_dir = tmp_path / "snap"
    snap = snapshot_workspace_clean(src, snap_dir, exclude_top_level_git=True)

    d_harbor = harbor_compute_digest(snap_dir)
    d_trunk = trunk_gate_compute_digest(snap_dir)
    d_ledger = ledger_compute_digest(snap_dir)
    d_sv = sv_compute_digest(snap_dir)

    assert snap.manifest_algorithm == MANIFEST_ALGORITHM_V1
    assert snap.manifest_digest == d_harbor == d_trunk == d_ledger == d_sv
    assert d_sv.startswith("sha256:") and len(d_sv) == 71

    manifest = build_workspace_manifest(snap_dir)
    assert manifest.algorithm == MANIFEST_ALGORITHM_V1
    assert manifest.manifest_digest == d_sv
    assert manifest.empty_dir_count == 2  # empty_dir & nested/deep_empty
    assert manifest.symlink_count == 2
    by_path = {e.path: e for e in manifest.entries}
    assert by_path["script.sh"].executable is True
    assert by_path["script.sh"].exec_bits == "111"
    assert by_path["out_step1.txt"].executable is False
    assert by_path["empty_dir"].kind == "dir" and by_path["empty_dir"].empty is True
    assert by_path["rel_link.txt"].kind == "symlink" and by_path["rel_link.txt"].target == "out_step1.txt"

    # Read-only sealing (chmod a-w) MUST preserve v1 digest and classify mode changes as readonly_seal!
    seal_tree_readonly(snap_dir)
    try:
        assert sv_compute_digest(snap_dir) == d_sv
        ro_check = verify_workspace_manifest(snap_dir, expected_manifest=manifest)
        assert ro_check.valid is True
        assert ro_check.matched_algorithm == MANIFEST_ALGORITHM_V1
        assert len(ro_check.readonly_seal_mode_changes) > 0
        assert all(c["classification"] == "readonly_seal" for c in ro_check.readonly_seal_mode_changes)
        assert ro_check.unexpected_changes == ()
    finally:
        unseal_tree_writable(snap_dir)

    assert classify_permission_change(0o644, 0o444, is_dir=False) == "readonly_seal"
    assert classify_permission_change(0o755, 0o555, is_dir=False) == "readonly_seal"
    assert classify_permission_change(0o644, 0o755, is_dir=False) == "exec_bit_changed"
    assert classify_permission_change(0o755, 0o644, is_dir=False) == "exec_bit_changed"

    # Every semantic mutation MUST change the digest and fail verification:
    # 1) Executable bit toggle
    c1 = tmp_path / "mut_exec"
    shutil.copytree(src, c1, symlinks=True)
    os.chmod(c1 / "script.sh", 0o644)
    assert sv_compute_digest(c1) != d_sv
    chk_exec = verify_workspace_manifest(c1, expected_manifest=manifest)
    assert chk_exec.valid is False
    assert any(u["diff"] == "exec_bit_changed" for u in chk_exec.unexpected_changes)

    # 2) Empty directory removal
    c2 = tmp_path / "mut_empty_dir"
    shutil.copytree(src, c2, symlinks=True)
    (c2 / "empty_dir").rmdir()
    assert sv_compute_digest(c2) != d_sv
    assert verify_workspace_manifest(c2, expected_manifest=manifest).valid is False

    # 3) Relative symlink target change
    c3 = tmp_path / "mut_symlink"
    shutil.copytree(src, c3, symlinks=True)
    (c3 / "rel_link.txt").unlink()
    os.symlink("script.sh", c3 / "rel_link.txt")
    assert sv_compute_digest(c3) != d_sv
    chk_sl = verify_workspace_manifest(c3, expected_manifest=manifest)
    assert chk_sl.valid is False
    assert any(u["diff"] == "symlink_target_changed" for u in chk_sl.unexpected_changes)

    # 4) File byte tamper
    c4 = tmp_path / "mut_bytes"
    shutil.copytree(src, c4, symlinks=True)
    (c4 / "out_step1.txt").write_text("CORRUPTED\n", encoding="utf-8")
    assert sv_compute_digest(c4) != d_sv
    assert verify_workspace_manifest(c4, expected_manifest=manifest).valid is False


def test_l1_legacy_digest_recognition_and_tamper_rejection(tmp_path: Path) -> None:
    """Both legacy pre-7.2 digest algorithms are recognized when intact and rejected when tampered."""
    tree = _create_rich_tree(tmp_path / "legacy_tree")
    d_v1 = sv_compute_digest(tree)
    d_tg = compute_legacy_trunk_gate_manifest_digest(tree)
    d_hb = compute_legacy_harbor_manifest_digest(tree)
    assert len({d_v1, d_tg, d_hb}) == 3

    r_tg = verify_workspace_manifest(tree, expected_digest=d_tg, expected_algorithm=None)
    assert r_tg.valid is True
    assert r_tg.matched_algorithm == LEGACY_MANIFEST_ALGORITHM_TRUNK_GATE_V0
    assert r_tg.is_legacy_algorithm is True

    r_hb = verify_workspace_manifest(tree, expected_digest=d_hb, expected_algorithm=None)
    assert r_hb.valid is True
    assert r_hb.matched_algorithm == LEGACY_MANIFEST_ALGORITHM_HARBOR_V0
    assert r_hb.is_legacy_algorithm is True

    # Tamper file -> ALL algorithms fail!
    (tree / "out_step1.txt").write_text("TAMPERED\n", encoding="utf-8")
    assert verify_workspace_manifest(tree, expected_digest=d_tg).valid is False
    assert verify_workspace_manifest(tree, expected_digest=d_hb).valid is False
    assert verify_workspace_manifest(tree, expected_digest=d_v1).valid is False


def test_l1_isolated_verifier_copy_never_mutates_sealed_snapshot(tmp_path: Path) -> None:
    """A verifier that writes/deletes files inside its workspace arg NEVER mutates the sealed submission."""
    src = _create_rich_tree(tmp_path / "src")
    step_root = tmp_path / "steps" / "01-init"
    ver_root = step_root / VERIFIER_DIRNAME
    compat_ws = step_root / "workspace"

    pub = publish_submission_generation(
        step_root,
        export_fn=lambda dst: snapshot_workspace_clean(src, dst, exclude_top_level_git=True),
        run_id="TB4-R3-7.2-iso-Git-001",
        task_slug="iso-task",
        step_index=1,
        step_name="01-init",
        submission_type=SubmissionType.OFFICIAL_FINALIZED,
        compat_workspace_path=compat_ws,
        seal_readonly=True,
    )
    assert (pub.submission_dir / MANIFEST_FILENAME).is_file()
    assert (pub.submission_dir / SUBMISSION_META_FILENAME).is_file()
    assert compat_ws.is_symlink()

    task_dir = _create_synthetic_3step_harbor_task(tmp_path)
    adapter = _SyntheticMultiStepAdapter(src)
    spec = adapter.load_task(task_dir)
    ver_id = compute_verifier_identity(spec, step_name="01-init", adapter=adapter)
    ident = SubmissionIdentity(
        run_id="TB4-R3-7.2-iso-Git-001",
        task_slug="iso-task",
        step_index=1,
        step_name="01-init",
        submission_type=str(SubmissionType.OFFICIAL_FINALIZED),
        generation=pub.generation,
        manifest_algorithm=pub.manifest.algorithm,
        manifest_digest=pub.manifest.manifest_digest,
        verifier_image=ver_id.verifier_image,
        verifier_config_digest=ver_id.verifier_config_digest,
    )

    seen_iso_paths: list[Path] = []

    def _mutating_verifier(iso_ws: Path, logs_dir: Path) -> VerificationResult:
        seen_iso_paths.append(iso_ws)
        # Mutate the isolated copy aggressively!
        (iso_ws / "out_step1.txt").write_text("MUTATED_BY_VERIFIER\n", encoding="utf-8")
        (iso_ws / "stray_from_verifier.txt").write_text("stray\n", encoding="utf-8")
        (logs_dir / "verifier.log").write_text("attempt-1-ok\n", encoding="utf-8")
        return VerificationResult(reward=1.0, verified=True, exit_code=0)

    try:
        ver, att_id, rec_path, _ver_path, warns = run_isolated_verification(
            step_root=step_root,
            verifier_root=ver_root,
            sealed_workspace_dir=pub.workspace_dir,
            submission_dir=pub.submission_dir,
            submission_generation=pub.generation,
            manifest_algorithm=pub.manifest.algorithm,
            manifest_digest=pub.manifest.manifest_digest,
            expected_manifest=pub.manifest,
            identity=ident,
            verifier_identity=ver_id,
            verify_fn=_mutating_verifier,
            closure_reason="finalized",
            cap_reached=False,
            step_timeout_reached=False,
            compat_export_dir=compat_ws,
        )
        assert ver is not None and ver.reward == 1.0
        assert att_id == 1 and rec_path is not None and rec_path.is_file()
        assert warns == []
        assert seen_iso_paths[0].resolve() != pub.workspace_dir.resolve()
        # Sealed snapshot is 100% untouched!
        assert (pub.workspace_dir / "out_step1.txt").read_text(encoding="utf-8") == "STEP1_OK\n"
        assert not (pub.workspace_dir / "stray_from_verifier.txt").exists()
        assert sv_compute_digest(pub.workspace_dir) == pub.manifest.manifest_digest
        # Atomic current.json + preserved attempt logs exist
        cur = json.loads((ver_root / CURRENT_POINTER_FILENAME).read_text(encoding="utf-8"))
        assert cur["active_attempt_id"] == 1
        assert cur["identity_digest"] == ident.identity_digest
        assert (ver_root / ATTEMPTS_DIRNAME / "001" / "logs" / "verifier.log").read_text(encoding="utf-8") == "attempt-1-ok\n"
    finally:
        unseal_tree_writable(pub.workspace_dir)


def test_l1_identity_binding_and_offline_ledger_rebuild(tmp_path: Path) -> None:
    """Identity digest changes on any bound field; offline ledger rebuilds from valid receipts and rejects tamper."""
    base = SubmissionIdentity(
        run_id="TB4-R3-7.2-id-PF-001",
        task_slug="demo-task",
        step_index=1,
        step_name="01-init",
        submission_type=str(SubmissionType.OFFICIAL_FINALIZED),
        generation=1,
        manifest_algorithm=MANIFEST_ALGORITHM_V1,
        manifest_digest="sha256:" + "a" * 64,
        verifier_image="pf-harbor-verifier/demo-01-init:111111111111",
        verifier_config_digest="sha256:" + "b" * 64,
        bound_trunk_version="pub:3",
        acceptance_epoch=2,
    )
    field_variants = [
        ("run_id", "TB4-R3-7.2-id-PF-002"),
        ("task_slug", "other-task"),
        ("step_index", 2),
        ("step_name", "02-feature"),
        ("submission_type", str(SubmissionType.OFFICIAL_STEP_TIMEOUT)),
        ("generation", 2),
        ("manifest_algorithm", LEGACY_MANIFEST_ALGORITHM_TRUNK_GATE_V0),
        ("manifest_digest", "sha256:" + "c" * 64),
        ("verifier_image", "pf-harbor-verifier/demo-01-init:222222222222"),
        ("verifier_config_digest", "sha256:" + "d" * 64),
        ("bound_trunk_version", "pub:4"),
        ("acceptance_epoch", 3),
    ]
    for fname, val in field_variants:
        d = base.canonical_payload()
        d[fname] = val
        mutated = SubmissionIdentity.from_dict(d)
        assert mutated.identity_digest != base.identity_digest, f"Changing {fname} must change identity_digest"

    # Build a synthetic step receipt and test offline ledger rebuild (intact vs tampered)
    run_dir = tmp_path / "offline-rebuild"
    s1_root = run_dir / STEPS_DIRNAME / "01-init"
    s1_ver_root = s1_root / VERIFIER_DIRNAME
    s1_ws = s1_root / "workspace"
    src = _create_rich_tree(tmp_path / "src_offline")
    task_dir = _create_synthetic_3step_harbor_task(tmp_path)
    adapter = _SyntheticMultiStepAdapter(src)
    spec = adapter.load_task(task_dir)
    ver_id = compute_verifier_identity(spec, step_name="01-init", adapter=adapter)

    out = resolve_or_verify_step_submission(
        step_root=s1_root,
        verifier_root=s1_ver_root,
        compat_workspace_path=s1_ws,
        run_id="TB4-R3-7.2-off-PF-001",
        task_slug=spec.slug,
        step_index=1,
        step_name="01-init",
        submission_type=SubmissionType.OFFICIAL_FINALIZED,
        verifier_identity=ver_id,
        export_fn=lambda dst: snapshot_workspace_clean(src, dst, exclude_top_level_git=True),
        verify_fn=lambda iso, _logs: VerificationResult(reward=1.0, verified=True, exit_code=0),
        require_trunk_binding=True,
        bound_trunk_version="pub:1",
        acceptance_epoch=1,
    )
    assert out.verification is not None and out.verification.reward == 1.0
    assert not (run_dir / STEPS_DIRNAME / "chain_report.json").exists()

    rebuilt, warns = rebuild_chain_summary_from_receipts(run_dir, total_steps=1, selected_steps=1)
    assert rebuilt is not None
    assert warns == []
    assert rebuilt["verified_steps"] == 1
    assert rebuilt["chain_mean_reward"] == 1.0
    assert rebuilt["steps"][0]["rebuilt_from_receipt"] is True

    # Tamper snapshot -> offline rebuild MUST reject receipt & nullify score!
    (s1_ws / "out_step1.txt").write_text("CORRUPTED\n", encoding="utf-8")
    rebuilt_bad, warns_bad = rebuild_chain_summary_from_receipts(run_dir, total_steps=1, selected_steps=1)
    assert rebuilt_bad is not None
    assert rebuilt_bad["verified_steps"] == 0
    assert rebuilt_bad["chain_mean_reward"] is None
    assert rebuilt_bad["steps"][0]["reward"] is None
    assert rebuilt_bad["steps"][0]["verified"] is False
    assert rebuilt_bad["steps"][0]["score_quarantined"] is True
    assert any(w.code == "ledger_receipt_rejected" for w in warns_bad)


# ===========================================================================
# LAYER 2 — Full 4-Arm (`{N=1, N=3} × {Git, PF}`) R05 End-to-End Matrix
# ===========================================================================


def _setup_4arm_harness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    workers_count: int,
    arm: Arm,
    label: str,
    verifier_fn_override: Any = None,
) -> dict[str, Any]:
    _patch_host_only_image_inspect(monkeypatch)
    if workers_count == 1 and arm == Arm.PF:
        _install_fake_pf_mounted_session(monkeypatch)
    if workers_count == 3:
        monkeypatch.setattr(orch_mod, "GitRuntime", _HostOnlyGitRuntime)
        monkeypatch.setattr(orch_mod, "PFRuntime", _HostOnlyPFRuntime)

    native_bin_dir = _make_host_only_bin_dir(tmp_path)
    task_dir = _create_synthetic_3step_harbor_task(tmp_path)
    seed_dir = _seed_tree(
        tmp_path / f"seed-{label}",
        {"app.py": "V0\n", "handoff.txt": "HANDOFF_V0\n"},
    )
    # Include executable script, empty dir, and relative symlink in seed so every 4-arm test exercises them!
    (seed_dir / "helper.sh").write_text("#!/bin/sh\necho seed\n", encoding="utf-8")
    os.chmod(seed_dir / "helper.sh", 0o755)
    (seed_dir / "empty_seed_dir").mkdir()
    os.symlink("app.py", seed_dir / "app_link.py")

    run_dir = tmp_path / f"r05-{label}-n{workers_count}-{arm.value}"
    arm_tag = "Git" if arm == Arm.GIT else "PF"
    run_id = f"TB4-R3-7.2-{label}-n{workers_count}-{arm_tag}-001"
    adapter = _SyntheticMultiStepAdapter(
        seed_dir,
        step_verifier=(verifier_fn_override or _synthetic_3step_verifier),
    )
    token_costs: dict[int, tuple[int, int, float | None]] = {
        1: (100, 20, 0.005),
        2: (110, 25, 0.006),
        3: (120, 30, 0.007),
    }

    def _run(*, resume: bool, max_steps: int = 2, verifier_allow_internet: bool | None = None) -> Any:
        if workers_count == 1:
            t_fn = _make_n1_scripted_transport(
                fail_on_step2_hold=[False],
                delay_step2_wall_cap=[False],
                token_costs=token_costs,
            )
            cfg = SingleAgentConfig(
                task_dir=task_dir,
                arm=arm,
                run_dir=run_dir,
                run_id=run_id,
                provider=_dummy_provider(),
                wall_timeout_sec=60.0,
                max_steps=max_steps,
                native_bin_dir=native_bin_dir,
                resume=resume,
                acknowledge_uncertain=resume,
                use_local_workspace=True,
                verifier_allow_internet=verifier_allow_internet,
                transport=t_fn,
                wait=lambda _s: None,
            )
            return _SingleAgentRunner(cfg, adapter=adapter).run()

        orch_ref: list[MultiWorkerOrchestrator] = []
        tf = _make_n3_scripted_transport_factory(
            arm,
            orch_ref=orch_ref,
            host_only=True,
            fail_on_step2_hold=[False],
            delay_step2_wall_cap=[False],
            token_costs=token_costs,
        )
        cfg3 = RunConfig(
            run_id=run_id,
            task_dir=task_dir,
            run_dir=run_dir,
            arm=arm,
            provider=_dummy_provider(),
            mode=RunMode.FREE_COLLAB,
            workers_count=3,
            wall_timeout_sec=60.0,
            max_steps=max_steps,
            native_bin_dir=native_bin_dir,
            resume=resume,
            verifier_allow_internet=verifier_allow_internet,
            watchdog_interval_sec=0.02,
            shutdown_grace_sec=5.0,
            transport_factory=tf,
            wait=lambda _s: None,
        )
        orch = MultiWorkerOrchestrator(cfg3, adapter=adapter)
        orch_ref.append(orch)
        return orch.run()

    return {
        "run_dir": run_dir,
        "run_id": run_id,
        "task_dir": task_dir,
        "adapter": adapter,
        "run": _run,
    }


def _reopen_for_w5_resume(run_dir: Path, *, max_steps: int = 2, lifecycle: str = "verified") -> None:
    rs_doc = json.loads((run_dir / RUN_STATE_FILENAME).read_text(encoding="utf-8"))
    rs_doc["status"] = "running"
    rs_doc["ended_at"] = None
    rs_doc["selected_steps"] = max_steps
    (run_dir / RUN_STATE_FILENAME).write_text(json.dumps(rs_doc, indent=2) + "\n", encoding="utf-8")

    rc_doc = json.loads((run_dir / RUN_CONFIG_FILENAME).read_text(encoding="utf-8"))
    rc_doc["max_steps"] = max_steps
    rc_doc["selected_steps"] = max_steps
    (run_dir / RUN_CONFIG_FILENAME).write_text(json.dumps(rc_doc, indent=2) + "\n", encoding="utf-8")

    cs = ChainStateStore(run_dir, total_steps=3, selected_steps=max_steps, resume=True)
    cs.update_step(1, step_name="01-init", lifecycle=lifecycle)
    cs.set_phase(StepPhase.VERIFYING, step_index=1, step_name="01-init")


@pytest.mark.parametrize(("workers_count", "arm"), [(1, Arm.GIT), (1, Arm.PF), (3, Arm.GIT), (3, Arm.PF)])
def test_l2_4arm_r05_export_and_verify_interruptions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workers_count: int,
    arm: Arm,
) -> None:
    """R05a + R05b: Export interruption cleans staging & publishes cleanly; verify interruption preserves logs & re-verifies only."""
    # --- R05a: Export interruption ---
    h_exp = _setup_4arm_harness(tmp_path, monkeypatch, workers_count=workers_count, arm=arm, label="expint")
    run_dir: Path = h_exp["run_dir"]
    adapter: _SyntheticMultiStepAdapter = h_exp["adapter"]
    res1 = h_exp["run"](resume=False, max_steps=1)
    assert res1.run_state.status == RunStatus.COMPLETED

    s1_root = run_dir / STEPS_DIRNAME / "01-init"
    s1_ws = s1_root / "workspace"
    s1_ver_root = s1_root / VERIFIER_DIRNAME
    # Simulate mid-export crash: no completed submissions/001, stale .submission.tmp.* left behind, no receipts/report
    if s1_ws.is_symlink():
        s1_ws.unlink()
    elif s1_ws.exists():
        rmtree_force(s1_ws)
    rmtree_force(s1_root / SUBMISSIONS_DIRNAME)
    rmtree_force(s1_ver_root)
    stale_tmp = s1_root / SUBMISSIONS_DIRNAME / f"{SUBMISSION_STAGING_PREFIX}99999.deadbeef"
    (stale_tmp / "workspace").mkdir(parents=True)
    (stale_tmp / "workspace" / "BROKEN.tmp").write_text("partial", encoding="utf-8")
    (run_dir / STEPS_DIRNAME / "chain_report.json").unlink(missing_ok=True)
    cs = ChainStateStore(run_dir, total_steps=3, selected_steps=2, resume=True)
    cs.update_step(1, step_name="01-init", lifecycle="exporting", export_manifest_digest="", verification_path=None)
    _reopen_for_w5_resume(run_dir, max_steps=2, lifecycle="exporting")

    adapter.verify_calls.clear()
    res_exp = h_exp["run"](resume=True, max_steps=2)
    assert res_exp.run_state.status == RunStatus.COMPLETED
    assert not stale_tmp.exists()
    assert (s1_root / SUBMISSIONS_DIRNAME / "001" / "workspace").is_dir()
    assert (s1_root / SUBMISSIONS_DIRNAME / "001" / MANIFEST_FILENAME).is_file()
    assert s1_ws.is_symlink()
    assert not (s1_ws / "BROKEN.tmp").exists()
    s1_calls = [c for c in adapter.verify_calls if c["step_name"] == "01-init"]
    assert len(s1_calls) == 1
    s1_rec = res_exp.multi_step_summary["steps"][0]
    assert s1_rec["reward"] == 1.0
    assert s1_rec["manifest_algorithm"] == MANIFEST_ALGORITHM_V1
    assert s1_rec["verification_provenance"]["action"] == "verified_fresh"

    # --- R05b: Verify interruption ---
    h_ver = _setup_4arm_harness(tmp_path, monkeypatch, workers_count=workers_count, arm=arm, label="verint")
    run_dir2: Path = h_ver["run_dir"]
    adapter2: _SyntheticMultiStepAdapter = h_ver["adapter"]
    res2 = h_ver["run"](resume=False, max_steps=1)
    assert res2.run_state.status == RunStatus.COMPLETED

    s1_root2 = run_dir2 / STEPS_DIRNAME / "01-init"
    s1_ver_root2 = s1_root2 / VERIFIER_DIRNAME
    # Keep intact submissions/001 and partial logs in attempts/001, remove receipt/current/verification/report!
    att1_logs = s1_ver_root2 / ATTEMPTS_DIRNAME / "001" / "logs"
    att1_logs.mkdir(parents=True, exist_ok=True)
    (att1_logs / "partial_crash.log").write_text("crashed mid verify\n", encoding="utf-8")
    (s1_ver_root2 / ATTEMPTS_DIRNAME / "001" / RECEIPT_FILENAME).unlink(missing_ok=True)
    (s1_ver_root2 / CURRENT_POINTER_FILENAME).unlink(missing_ok=True)
    (s1_ver_root2 / VERIFICATION_JSON_FILENAME).unlink(missing_ok=True)
    (run_dir2 / STEPS_DIRNAME / "chain_report.json").unlink(missing_ok=True)
    _reopen_for_w5_resume(run_dir2, max_steps=2, lifecycle="verifying")

    adapter2.verify_calls.clear()
    res_ver = h_ver["run"](resume=True, max_steps=2)
    assert res_ver.run_state.status == RunStatus.COMPLETED
    # Snapshot NOT re-exported (still generation 001), attempt 001 partial log PRESERVED, new attempt 002 committed!
    assert not (s1_root2 / SUBMISSIONS_DIRNAME / "002").exists()
    assert (att1_logs / "partial_crash.log").read_text(encoding="utf-8") == "crashed mid verify\n"
    assert (s1_ver_root2 / ATTEMPTS_DIRNAME / "002" / RECEIPT_FILENAME).is_file()
    cur2 = json.loads((s1_ver_root2 / CURRENT_POINTER_FILENAME).read_text(encoding="utf-8"))
    assert cur2["active_attempt_id"] == 2
    s1_rec2 = res_ver.multi_step_summary["steps"][0]
    prov2 = s1_rec2["verification_provenance"]
    assert prov2["action"] == "reverified"
    assert prov2["reuse_count"] == 0
    assert prov2["reverify_count"] == 1
    assert prov2["rebuild_count"] == 0
    assert prov2["rebuild_source"] is None
    assert s1_rec2["reward"] == 1.0


@pytest.mark.parametrize(("workers_count", "arm"), [(1, Arm.GIT), (1, Arm.PF), (3, Arm.GIT), (3, Arm.PF)])
def test_l2_4arm_r05_receipt_written_ledger_missing_and_verifier_config_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workers_count: int,
    arm: Arm,
) -> None:
    """R05c + R05e: Receipt-without-ledger rebuilds & reuses cleanly; verifier config change re-verifies only."""
    h = _setup_4arm_harness(tmp_path, monkeypatch, workers_count=workers_count, arm=arm, label="recfg")
    run_dir: Path = h["run_dir"]
    adapter: _SyntheticMultiStepAdapter = h["adapter"]

    res1 = h["run"](resume=False, max_steps=1, verifier_allow_internet=False)
    assert res1.run_state.status == RunStatus.COMPLETED
    s1_root = run_dir / STEPS_DIRNAME / "01-init"
    s1_ver_root = s1_root / VERIFIER_DIRNAME
    assert (s1_ver_root / CURRENT_POINTER_FILENAME).is_file()
    assert (s1_ver_root / ATTEMPTS_DIRNAME / "001" / RECEIPT_FILENAME).is_file()

    # --- R05c: Delete ledger files (`chain_report.json`, `summary.json`, top-level `verifier/verification.json`) ---
    (run_dir / STEPS_DIRNAME / "chain_report.json").unlink(missing_ok=True)
    (run_dir / SUMMARY_FILENAME).unlink(missing_ok=True)
    (run_dir / VERIFIER_DIRNAME / VERIFICATION_JSON_FILENAME).unlink(missing_ok=True)

    # Offline ledger rebuild directly from valid receipt works without re-running verifier!
    offline_summary = collect_summary_metrics(run_dir)
    assert offline_summary.multi_step is not None
    assert offline_summary.multi_step["rebuilt_from_receipts"] is True
    assert offline_summary.multi_step["steps"][0]["reward"] == 1.0
    assert offline_summary.outcome.reward is None  # One scored step is still a prefix.
    assert offline_summary.multi_step["partial_mean_reward"] == 1.0

    # Resume with SAME verifier config -> strict reuse (0 Step 1 verify calls)!
    _reopen_for_w5_resume(run_dir, max_steps=2, lifecycle="verified")
    adapter.verify_calls.clear()
    res_reuse = h["run"](resume=True, max_steps=2, verifier_allow_internet=False)
    assert res_reuse.run_state.status == RunStatus.COMPLETED
    s1_calls = [c for c in adapter.verify_calls if c["step_name"] == "01-init"]
    assert len(s1_calls) == 0
    s1_rec = res_reuse.multi_step_summary["steps"][0]
    assert s1_rec["verification_provenance"]["action"] == "reused"
    assert s1_rec["verification_provenance"]["reuse_count"] == 1
    assert s1_rec["verification_provenance"]["reverify_count"] == 0
    assert s1_rec["reward"] == 1.0

    # --- R05e: Verifier config changed (`verifier_allow_internet` False -> True) ---
    h_cfg = _setup_4arm_harness(tmp_path, monkeypatch, workers_count=workers_count, arm=arm, label="vercfg")
    run_dir_cfg: Path = h_cfg["run_dir"]
    adapter_cfg: _SyntheticMultiStepAdapter = h_cfg["adapter"]
    res_cfg_init = h_cfg["run"](resume=False, max_steps=1, verifier_allow_internet=False)
    assert res_cfg_init.run_state.status == RunStatus.COMPLETED
    s1_root_cfg = run_dir_cfg / STEPS_DIRNAME / "01-init"
    s1_ver_root_cfg = s1_root_cfg / VERIFIER_DIRNAME

    # Drop chain_report.json to re-enter W5 check on Step 1 with altered verifier config!
    (run_dir_cfg / STEPS_DIRNAME / "chain_report.json").unlink(missing_ok=True)
    _reopen_for_w5_resume(run_dir_cfg, max_steps=2, lifecycle="verified")
    # Put a recognizable sentinel log in attempt 001 to verify historical logs are preserved!
    (s1_ver_root_cfg / ATTEMPTS_DIRNAME / "001" / "logs" / "attempt1_sentinel.txt").write_text(
        "keep-me\n", encoding="utf-8"
    )

    adapter_cfg.verify_calls.clear()
    res_cfg = h_cfg["run"](resume=True, max_steps=2, verifier_allow_internet=True)
    assert res_cfg.run_state.status == RunStatus.COMPLETED
    s1_calls_cfg = [c for c in adapter_cfg.verify_calls if c["step_name"] == "01-init"]
    assert len(s1_calls_cfg) == 1
    # Snapshot NOT re-exported (still 001), attempt 001 logs preserved, attempt 002 committed, old receipt quarantined!
    assert not (s1_root_cfg / SUBMISSIONS_DIRNAME / "002").exists()
    assert (
        s1_ver_root_cfg / ATTEMPTS_DIRNAME / "001" / "logs" / "attempt1_sentinel.txt"
    ).read_text(encoding="utf-8") == "keep-me\n"
    assert (s1_ver_root_cfg / ATTEMPTS_DIRNAME / "002" / RECEIPT_FILENAME).is_file()
    assert any((s1_ver_root_cfg / QUARANTINED_DIRNAME).iterdir())
    s1_rec_cfg = res_cfg.multi_step_summary["steps"][0]
    prov_cfg = s1_rec_cfg["verification_provenance"]
    assert prov_cfg["action"] == "reverified"
    assert prov_cfg["reuse_count"] == 0
    assert prov_cfg["reverify_count"] == 1
    assert prov_cfg["rebuild_source"] is None
    assert any(w.code == "verification_receipt_mismatched" for w in res_cfg.run_state.warnings)


@pytest.mark.parametrize(("workers_count", "arm"), [(1, Arm.GIT), (1, Arm.PF), (3, Arm.GIT), (3, Arm.PF)])
def test_l2_4arm_r05_w5_tamper_rebuild_vs_quarantine_null_score(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workers_count: int,
    arm: Arm,
) -> None:
    """R05d: W5 tampering of `out_step1.txt` rebuilds from verifiable source (N=3) or quarantines with null score (unrebuildable)."""
    h = _setup_4arm_harness(tmp_path, monkeypatch, workers_count=workers_count, arm=arm, label="w5tamper")
    run_dir: Path = h["run_dir"]
    adapter: _SyntheticMultiStepAdapter = h["adapter"]

    res1 = h["run"](resume=False, max_steps=1)
    assert res1.run_state.status == RunStatus.COMPLETED
    assert res1.multi_step_summary["steps"][0]["reward"] == 1.0

    s1_root = run_dir / STEPS_DIRNAME / "01-init"
    s1_ws = s1_root / "workspace"
    s1_ver_root = s1_root / VERIFIER_DIRNAME
    orig_digest = res1.multi_step_summary["steps"][0]["manifest_digest"]

    # Tamper `out_step1.txt` in W5 window (direct regrade on corrupted file would be 0.0!)
    (s1_ws / "out_step1.txt").write_text("CORRUPTED_BY_TAMPER\n", encoding="utf-8")
    assert _synthetic_3step_verifier(s1_ws, "01-init").reward == 0.0
    (run_dir / STEPS_DIRNAME / "chain_report.json").unlink(missing_ok=True)
    _reopen_for_w5_resume(run_dir, max_steps=2, lifecycle="verified")

    adapter.verify_calls.clear()
    res2 = h["run"](resume=True, max_steps=2)
    assert res2.run_state.status == RunStatus.COMPLETED  # Operator Sovereignty: NEVER hard-blocks!
    s1_rec = res2.multi_step_summary["steps"][0]
    prov = s1_rec["verification_provenance"]
    assert any(w.code == "submission_snapshot_corrupted" for w in res2.run_state.warnings)
    assert s1_rec["score_quarantined"] is True
    assert s1_rec["quarantine_path"] is not None and Path(s1_rec["quarantine_path"]).is_file()

    if workers_count == 3:
        # N=3 Git & PF have verifiable immutable trunk history (`git_commit:<sha>` / `pf_publication:pub:<N>`).
        expected_prefix = "git_commit:" if arm == Arm.GIT else "pf_publication:pub:"
        assert prov["action"] == "rebuilt_and_reverified"
        assert prov["reuse_count"] == 0
        assert prov["reverify_count"] == 1
        assert prov["rebuild_count"] == 1
        assert isinstance(prov["rebuild_source"], str) and prov["rebuild_source"].startswith(expected_prefix)
        assert (s1_root / SUBMISSIONS_DIRNAME / "002" / "workspace").is_dir()
        assert sv_compute_digest(s1_ws) == orig_digest
        assert s1_rec["reward"] == 1.0
        assert s1_rec["verified"] is True
        assert any(w.code == "submission_snapshot_rebuilt" for w in res2.run_state.warnings)

        # Also prove N=3 unrebuildable case: corrupt BOTH snapshot AND recorded trunk_version -> null score!
        (s1_ws / "out_step1.txt").write_text("CORRUPTED_UNREBUILDABLE\n", encoding="utf-8")
        (run_dir / STEPS_DIRNAME / "chain_report.json").unlink(missing_ok=True)
        # Corrupt trunk_version reference in board & chain_state so source is unverifiable
        cs_u = ChainStateStore(run_dir, total_steps=3, selected_steps=2, resume=True)
        cs_u.update_step(1, step_name="01-init", trunk_version="invalid-nonexistent-ref")
        if arm == Arm.GIT:
            rmtree_force(run_dir / "git-state" / "bare.git")
        else:
            # Remove PF store snapshots by corrupting CAS/store reference in a fresh unrebuildable check
            from pf_runner.board import FreeCollabBoardService

            with FreeCollabBoardService(run_dir / "board.sqlite3", worker_ids=("w1", "w2", "w3")) as b:
                b._conn.execute("UPDATE acceptance_epochs SET bound_trunk_version = 'pub:99999'")
                b._conn.commit()
        _reopen_for_w5_resume(run_dir, max_steps=2, lifecycle="verified")
        # For N=3 board is now at step 2; re-test Step 1 via resolve_or_verify_step_submission directly with no source
        ver_id_u = compute_verifier_identity(
            adapter.load_task(h["task_dir"]),
            step_name="01-init",
            adapter=adapter,
        )
        out_unreb = resolve_or_verify_step_submission(
            step_root=s1_root,
            verifier_root=s1_ver_root,
            compat_workspace_path=s1_ws,
            run_id=h["run_id"],
            task_slug="synth-3step-chain",
            step_index=1,
            step_name="01-init",
            submission_type=SubmissionType.OFFICIAL_FINALIZED,
            verifier_identity=ver_id_u,
            export_fn=None,
            verify_fn=lambda iso, _l: _synthetic_3step_verifier(iso, "01-init"),
            rebuild_source_fn=lambda _dst: None,
            allow_saved_reuse=True,
            allow_fresh_export=False,
            saved_lifecycle="verified",
            saved_export_digest=orig_digest,
            require_trunk_binding=True,
            bound_trunk_version="invalid-nonexistent-ref",
            acceptance_epoch=1,
        )
        assert out_unreb.verification is None
        assert out_unreb.verification_pending is True
        assert out_unreb.score_quarantined is True
        assert any(w.code == "submission_snapshot_unrebuildable" for w in out_unreb.warnings)
    else:
        # N=1 Git & PF (uncommitted live workspace): NO verifiable immutable source -> quarantined + null score!
        assert prov["action"] == "quarantined_unrebuildable"
        assert prov["reuse_count"] == 0
        assert prov["reverify_count"] == 0
        assert prov["rebuild_count"] == 0
        assert prov["rebuild_source"] is None
        assert s1_rec["reward"] is None
        assert s1_rec["verified"] is False
        assert s1_rec["passed"] is False
        assert s1_rec["status"] == VERIFICATION_PENDING_STATUS
        assert res2.multi_step_summary["chain_mean_reward"] is None
        assert res2.multi_step_summary["full_chain_pass"] is not True
        assert any(w.code == "submission_snapshot_unrebuildable" for w in res2.run_state.warnings)
        # Stale `1.0` must NOT remain readable in verification.json or current.json!
        vj = json.loads((s1_ver_root / VERIFICATION_JSON_FILENAME).read_text(encoding="utf-8"))
        assert vj["quarantined"] is True
        assert vj["outcome_metrics"]["reward"] is None
        assert vj["outcome_metrics"]["verified"] is False


@pytest.mark.parametrize(("workers_count", "arm"), [(1, Arm.GIT), (1, Arm.PF), (3, Arm.GIT), (3, Arm.PF)])
def test_l2_4arm_r05_legacy_digest_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workers_count: int,
    arm: Arm,
) -> None:
    """R05f: Pre-7.2 legacy runs (harbor_v0 for N=1, trunk_gate_v0 for N=3) recognize legacy digest & reuse cleanly."""
    h = _setup_4arm_harness(tmp_path, monkeypatch, workers_count=workers_count, arm=arm, label="legacy")
    run_dir: Path = h["run_dir"]
    adapter: _SyntheticMultiStepAdapter = h["adapter"]

    res1 = h["run"](resume=False, max_steps=1)
    assert res1.run_state.status == RunStatus.COMPLETED

    # Rewrite Step 1 on disk into authentic pre-7.2 legacy format:
    # - Real directory at `steps/01-init/workspace` (no `submissions/` dir)
    # - Legacy `verification.json` without `current.json`, `manifest_algorithm`, or `identity`
    s1_root = run_dir / STEPS_DIRNAME / "01-init"
    s1_ws = s1_root / "workspace"
    s1_ver_root = s1_root / VERIFIER_DIRNAME
    tmp_copy = tmp_path / f"legacy-copy-n{workers_count}-{arm.value}"
    shutil.copytree(s1_ws.resolve(), tmp_copy, symlinks=True)
    if s1_ws.is_symlink():
        s1_ws.unlink()
    else:
        rmtree_force(s1_ws)
    rmtree_force(s1_root / SUBMISSIONS_DIRNAME)
    shutil.copytree(tmp_copy, s1_ws, symlinks=True)

    if workers_count == 1:
        legacy_dig = compute_legacy_harbor_manifest_digest(s1_ws)
        expected_alg = LEGACY_MANIFEST_ALGORITHM_HARBOR_V0
    else:
        legacy_dig = compute_legacy_trunk_gate_manifest_digest(s1_ws)
        expected_alg = LEGACY_MANIFEST_ALGORITHM_TRUNK_GATE_V0

    # Preserve existing finalized_meta (for N=3) and verification payload, strip 7.2 fields!
    old_vj = json.loads((s1_ver_root / VERIFICATION_JSON_FILENAME).read_text(encoding="utf-8"))
    legacy_vj: dict[str, Any] = {
        "step_index": 1,
        "step_name": "01-init",
        "manifest_digest": legacy_dig,
        "export_dir": str(s1_ws),
        "verification": old_vj["verification"],
        "outcome_metrics": old_vj["outcome_metrics"],
    }
    if workers_count == 3 and isinstance(old_vj.get("finalized_meta"), dict):
        fm = dict(old_vj["finalized_meta"])
        fm["export_manifest_digest"] = legacy_dig
        fm.pop("manifest_algorithm", None)
        legacy_vj["finalized_meta"] = fm
        # Also set board's review_manifest_digest to legacy_dig to simulate authentic pre-7.2 board DB!
        from pf_runner.board import FreeCollabBoardService

        with FreeCollabBoardService(run_dir / "board.sqlite3", worker_ids=("w1", "w2", "w3")) as b:
            b._conn.execute(
                "UPDATE acceptance_epochs SET review_manifest_digest = ?, export_manifest_digest = ?",
                (legacy_dig, legacy_dig),
            )
            b._conn.commit()

    rmtree_force(s1_ver_root / ATTEMPTS_DIRNAME)
    (s1_ver_root / CURRENT_POINTER_FILENAME).unlink(missing_ok=True)
    (s1_ver_root / VERIFICATION_JSON_FILENAME).write_text(
        json.dumps(legacy_vj, indent=2) + "\n", encoding="utf-8"
    )
    (run_dir / STEPS_DIRNAME / "chain_report.json").unlink(missing_ok=True)
    cs = ChainStateStore(run_dir, total_steps=3, selected_steps=2, resume=True)
    cs.update_step(
        1,
        step_name="01-init",
        lifecycle="verified",
        export_manifest_digest=legacy_dig,
        export_manifest_algorithm=None,
    )
    _reopen_for_w5_resume(run_dir, max_steps=2, lifecycle="verified")

    adapter.verify_calls.clear()
    res_leg = h["run"](resume=True, max_steps=2)
    assert res_leg.run_state.status == RunStatus.COMPLETED
    # Zero Step 1 re-grade! Recognized via legacy algorithm and reused!
    assert [c for c in adapter.verify_calls if c["step_name"] == "01-init"] == []
    s1_rec = res_leg.multi_step_summary["steps"][0]
    prov = s1_rec["verification_provenance"]
    assert prov["action"] == "reused"
    assert prov["reuse_count"] == 1
    assert prov["reverify_count"] == 0
    assert prov["legacy_digest_recognized"] is True
    assert prov["manifest_algorithm"] == expected_alg
    assert s1_rec["reward"] == 1.0


@pytest.mark.parametrize(("workers_count", "arm"), [(1, Arm.GIT), (1, Arm.PF), (3, Arm.GIT), (3, Arm.PF)])
def test_l2_4arm_r05_never_backfill_earlier_submission_from_later_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workers_count: int,
    arm: Arm,
) -> None:
    """R05g: Tampering Step 1 AFTER Step 2 ran NEVER backfills Step 1 from Step 2's live workspace/trunk."""
    h = _setup_4arm_harness(tmp_path, monkeypatch, workers_count=workers_count, arm=arm, label="nobackfill")
    run_dir: Path = h["run_dir"]
    adapter: _SyntheticMultiStepAdapter = h["adapter"]

    # Complete BOTH Step 1 and Step 2 (so live workspace / trunk now has Step 2's `out_step2.txt`!)
    res12 = h["run"](resume=False, max_steps=2)
    assert res12.run_state.status == RunStatus.COMPLETED
    assert len(res12.multi_step_summary["steps"]) == 2
    s1_orig_digest = res12.multi_step_summary["steps"][0]["manifest_digest"]
    s1_ws = run_dir / STEPS_DIRNAME / "01-init" / "workspace"
    s2_ws = run_dir / STEPS_DIRNAME / "02-feature" / "workspace"
    assert not (s1_ws / "out_step2.txt").exists()
    assert (s2_ws / "out_step2.txt").is_file()

    # Now tamper Step 1's sealed snapshot AFTER Step 2 already mutated the live workspace/trunk!
    (s1_ws / "out_step1.txt").write_text("TAMPERED_AFTER_STEP2\n", encoding="utf-8")

    # Resume for Step 3 (audit runs on already-reported Step 1 & Step 2).
    rs_doc = json.loads((run_dir / RUN_STATE_FILENAME).read_text(encoding="utf-8"))
    rs_doc["status"] = "running"
    rs_doc["ended_at"] = None
    rs_doc["selected_steps"] = 3
    (run_dir / RUN_STATE_FILENAME).write_text(json.dumps(rs_doc, indent=2) + "\n", encoding="utf-8")
    rc_doc = json.loads((run_dir / RUN_CONFIG_FILENAME).read_text(encoding="utf-8"))
    rc_doc["max_steps"] = 3
    rc_doc["selected_steps"] = 3
    (run_dir / RUN_CONFIG_FILENAME).write_text(json.dumps(rc_doc, indent=2) + "\n", encoding="utf-8")

    adapter.verify_calls.clear()
    res3 = h["run"](resume=True, max_steps=3)
    assert res3.run_state.status == RunStatus.COMPLETED
    s1_rec = res3.multi_step_summary["steps"][0]

    # CRITICAL INVARIANT: Step 2's file MUST NEVER leak into Step 1's snapshot!
    assert not (s1_ws / "out_step2.txt").exists()

    if workers_count == 3:
        # N=3 rebuilt Step 1 strictly from Step 1's historical commit/pub (NOT Step 2's trunk!)
        assert sv_compute_digest(s1_ws) == s1_orig_digest
        assert s1_rec["verification_provenance"]["action"] == "rebuilt_and_reverified"
        assert s1_rec["reward"] == 1.0
    else:
        # N=1 had no immutable commit/pub for Step 1 -> quarantined with null score, NEVER backfilled from Step 2!
        assert s1_rec["reward"] is None
        assert s1_rec["verified"] is False
        assert s1_rec["status"] == VERIFICATION_PENDING_STATUS
        assert s1_rec["score_quarantined"] is True
        assert any(w.code == "submission_snapshot_unrebuildable" for w in res3.run_state.warnings)


@pytest.mark.parametrize(("workers_count", "arm"), [(1, Arm.GIT), (1, Arm.PF), (3, Arm.GIT), (3, Arm.PF)])
@pytest.mark.parametrize("case", ["pointer", "missing", "clean", "pending"])
def test_w5_current_attempt_recovery(tmp_path, monkeypatch, workers_count, arm, case):
    """W5 must settle the same attempt online and offline before revealing the next step."""
    calls = []

    def grade(ws, name):
        calls.append(name)
        if case == "pending" and len(calls) == 2:
            return VerificationResult(verified=False, reward=None, exit_code=1)
        return _synthetic_3step_verifier(ws, name)

    h = _setup_4arm_harness(
        tmp_path, monkeypatch, workers_count=workers_count, arm=arm, label=case, verifier_fn_override=grade
    )
    root = h["run_dir"]
    h["run"](resume=False, max_steps=1)
    verifier = root / "steps/01-init/verifier"
    current = verifier / "current.json"
    pointer = json.loads(current.read_text())
    old = verifier / "attempts/001/receipt.json"
    original = old.read_bytes()
    if case in ("pointer", "pending"):
        pointer["active_attempt_id"] = 2
        current.write_text(json.dumps(pointer))
    elif case == "missing":
        old.rename(tmp_path / "held-receipt.json")
    _reopen_for_w5_resume(root, max_steps=3)
    before = collect_summary_metrics(root).multi_step
    assert before["completed_steps"] == int(case == "clean")
    assert before["pending_steps"] == int(case != "clean")
    result = h["run"](resume=True, max_steps=3)
    if case == "pending":
        assert calls == ["01-init", "01-init"]
        assert not (root / "steps/02-feature").exists()
        assert result.run_state.completed_steps == 0
        for row in (result.summary.multi_step, collect_summary_metrics(root).multi_step):
            assert row["pending_steps"] == 1
            assert row["steps"][0]["reward"] is None
            assert row["full_chain_pass"] is None
        result = h["run"](resume=True, max_steps=3)

    attempt = {"clean": 1, "pending": 3}.get(case, 2)
    assert calls == ["01-init"] * attempt + ["02-feature", "03-finalize"]
    first = result.summary.multi_step["steps"][0]["verification_provenance"]
    assert first["action"] == ("reused" if case == "clean" else "reverified")
    assert first["rebuild_count"] == 0
    if case != "missing":
        assert old.read_bytes() == original
    if case != "clean":
        evidence = json.loads((verifier / QUARANTINED_DIRNAME / "quarantine_001.json").read_text())
        assert evidence["old_current"] == pointer
        assert evidence["old_verification_json"]["attempt_id"] == 1
    active = json.loads(current.read_text())
    assert active["active_attempt_id"] == attempt
    assert active["active_receipt_path"] == f"attempts/{attempt:03d}/receipt.json"
    receipt = json.loads((verifier / active["active_receipt_path"]).read_text())
    assert receipt["attempt_id"] == attempt
    assert active["identity"] == receipt["identity"] == pointer["identity"]
    for row in (result.run_state.chain_progress, result.summary.multi_step, collect_summary_metrics(root).multi_step):
        assert row["completed_steps"] == 3
        assert row["pending_steps"] == 0
        assert row["score_integrity"] == "valid"
        assert row["full_chain_pass"] is True


@pytest.mark.parametrize(("field", "bad"), [
    ("active_attempt_id", True),
    ("active_attempt_id", 0),
    ("active_receipt_path", "attempts/001/../001/receipt.json"),
    ("active_receipt_path", "absolute"),
    ("active_receipt_path", "symlink"),
    ("attempt_id", 2),
    ("attempt_id", True),
    ("status", "unknown"),
    ("submission_generation", 2),
    ("submission_generation", 1),
    ("submission_generation", True),
    ("identity_digest", "stale"),
    ("identity", {"step_index": "invalid"}),
    ("workspace_relpath", "workspace"),
    ("post_verify_digest", "other"),
    ("current", None),
])
def test_rejected_attempt_cannot_fall_back_to_compat_score(tmp_path, field, bad):
    src = _create_rich_tree(tmp_path / "src")
    adapter = _SyntheticMultiStepAdapter(src)
    spec = adapter.load_task(_create_synthetic_3step_harbor_task(tmp_path))
    root = tmp_path / "trial"
    verifier = root / "verifier"

    def resolve(resume):
        return resolve_or_verify_step_submission(
            step_root=verifier, verifier_root=verifier, compat_workspace_path=root / "final-workspace",
            run_id="attempt-test", task_slug=spec.slug, step_index=1, step_name="01-init",
            submission_type=SubmissionType.OFFICIAL_FINALIZED,
            verifier_identity=compute_verifier_identity(spec, step_name="01-init", adapter=adapter),
            export_fn=None if resume else lambda dst: snapshot_workspace_clean(src, dst),
            verify_fn=lambda ws, logs: VerificationResult(verified=True, reward=float(not resume), exit_code=0),
            allow_saved_reuse=resume,
        )

    if field == "submission_generation" and bad is not True and bad == 1:
        # A corrupt pointer can name an older, perfectly intact generation.
        resolve(False)
        (src / "new.txt").write_text("second submission")
    initial = resolve(False)
    assert _compute_outcome_metrics(root, verification=None, cap_reached=False).reward == 1.0
    current = verifier / "current.json"
    receipt = initial.receipt_path
    if field == "current":
        current.unlink()
    elif bad == "symlink":
        receipt.rename(verifier / "copy.json")
        receipt.symlink_to(verifier / "copy.json")
    else:
        path = receipt if field in ("attempt_id", "identity", "post_verify_digest") else current
        doc = json.loads(path.read_text())
        doc[field] = str(receipt) if bad == "absolute" else bad
        path.write_text(json.dumps(doc))
    assert _compute_outcome_metrics(root, verification=None, cap_reached=False).reward is None
    repaired = resolve(True)
    assert repaired.action == "reverified"
    assert repaired.attempt_id == initial.attempt_id + 1
    assert repaired.manifest_digest == initial.manifest_digest
    assert repaired.submission_generation == initial.submission_generation
    assert repaired.score_quarantined
    assert _compute_outcome_metrics(root, verification=None, cap_reached=False).reward == 0.0
