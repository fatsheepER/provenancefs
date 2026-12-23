"""TB4-R4-4.3 acceptance & regression suite: AXI 600/1200 budgets, TOON/JSON/all expansion, errors, pagination, and tool truncation.

Covers:
1. Frozen calibration samples A1–A6 from TB4-R4-1.3 (NOTE-617 / `frozen_contract_v4.json`):
   - A1: 130+ char long ASCII paths x 12 drifts (auto <= 600, explicit <= 1200, lossless `--all`/`--json`/`--toon`/`pf show`).
   - A2: Multi-byte UTF-8 CJK paths x 18 drifts (auto <= 600 chars / <= 1800 B, explicit <= 1200 chars / <= 3600 B).
   - A3: Multi-error composite across Go + C artifacts (failed + stale tests + stale/ambiguous artifacts + unknown coverage <= 1200; fail prioritized; every non-empty class retains count + expand entry).
   - A4: `pf_core/queries.py:DEFAULT_MAX_CONTEXT_CHARS == 600` with strict priority (`conflict > in_flight > peer_update/file_note > dead_end`).
   - A5: 10-item multi-byte CJK composite + unknown coverage within 600 / 1200 Unicode chars.
   - A6: Shared 600-char auto-reminder pool across `pf_context` + mutation auto-stale inside `PFAnnotatedToolWorkspace.call("bash", ...)` without touching command results/stdout/errors.
2. Cross-language consistency (Python `pytest`, Go `go test`, TypeScript `vitest`, C/shell artifacts),
   active-query immunity from automatic dedupe (`CTL-05a`), underlying evidence non-filtering, and zero cross-member private leak.
3. Unified `--toon`, `--json`, `--all` (`status`/`impact`/`check`), structured errors & exit code 2 (including `--json --toon` conflict and unknown flags across text/JSON/TOON), and pagination (`log`, `checkpoints`).
4. Multi-command single bash receipt deduplication across differing auto (64-char) vs explicit (96-char) path elision,
   repeated mutation blocks, non-overlapping impact retention, and tool-layer head/tail truncation (`truncate_head_tail` & `truncate_tool_result`).
"""

from __future__ import annotations

import json
import os
import re
import stat
from pathlib import Path
from typing import Any

from pf_core.activity import ActivityRecorder
from pf_core.checkpoints import Features
from pf_core.cli import VALID_COMMANDS, PFCliDispatcher
from pf_core.cli_format import (
    AUTO_REMINDER_MAX_CHARS,
    EXPLICIT_RISK_SUMMARY_MAX_CHARS,
    extract_mutation_auto_stale_blocks,
    format_check_text,
    format_impact_text,
    format_publish_text,
    format_status_text,
)
from pf_core.contracts import CoverageStatus, InputCompleteness, Tier, WorkspaceScope
from pf_core.notice_receipts import assemble_receipt
from pf_core.observer import CommandObservation
from pf_core.plugin_api import TestCaseStatus
from pf_core.publication import PublishResult, publish
from pf_core.queries import DEFAULT_MAX_CONTEXT_CHARS, _cap_pf_context_indices
from pf_core.staleness import (
    AmbiguousArtifactDetail,
    FailedTestRecord,
    ImpactReport,
    InputDrift,
    ProducerCandidate,
    StaleArtifactDetail,
    StalenessEngine,
    StalenessReport,
    StaleTestRecord,
    UnknownCoverageRecord,
)
from pf_core.store import Store
from pf_core.validation import CheckReport, StatusReport, ValidationRunner
from pf_core.view import View
from pf_runner.compaction import truncate_head_tail, truncate_tool_result
from pf_runner.pf_runtime import PFAnnotatedToolWorkspace


def _write_via_view(view: View, relpath: str, payload: bytes | str, *, mode: int = 0o644) -> None:
    data = payload.encode("utf-8") if isinstance(payload, str) else payload
    try:
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, pid=100)
    except OSError:
        fh = view.create(relpath, stat.S_IFREG | mode, pid=100)
    view.write(fh, data, 0, pid=100)
    view.flush(fh, pid=100)
    view.release(fh, pid=100)


def _extract_risk_sections_text(rendered: str) -> str:
    """Extract the 5 explicit risk summary sections from `status` / `impact` / `check` output."""
    risk_headers = (
        "STALE ARTIFACTS",
        "AMBIGUOUS ARTIFACTS",
        "STALE TESTS",
        "FAILED TESTS",
        "UNKNOWN COVERAGE",
    )
    lines = rendered.splitlines()
    blocks: list[str] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        if any(ln.startswith(h + ":") or ln.startswith(h + " (") for h in risk_headers):
            blk = [ln]
            i += 1
            while i < len(lines) and lines[i].startswith("  "):
                blk.append(lines[i])
                i += 1
            blocks.append("\n".join(blk))
        else:
            i += 1
    return "\n".join(blocks)


def _extract_mutation_auto_stale_text(rendered: str) -> str:
    blocks = extract_mutation_auto_stale_blocks(rendered)
    return "\n".join("\n".join(b[3]) for b in blocks)


class _FakeInnerToolWorkspace:
    """Minimal stub wrapping a pre-cooked bash receipt to test `PFAnnotatedToolWorkspace` budget wiring."""

    def __init__(self, receipt: dict[str, Any]) -> None:
        self._receipt = receipt
        self.identity = {"arm": "pf"}

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        _ = (name, arguments)
        return dict(self._receipt)

    def compaction_status(self) -> str:
        return ""


# ---------------------------------------------------------------------------
# 1. Calibration Samples A1 (Long ASCII) & A2 (Multi-byte CJK)
# ---------------------------------------------------------------------------


def test_a1_long_ascii_paths_respect_600_1200_budgets_and_lossless_expansion(tmp_path: Path) -> None:
    """A1: 130+ char ASCII paths x 12 drifts fit 600 auto / 1200 explicit budgets; `--all`/`--json`/`--toon`/`show` stay lossless."""
    seed = tmp_path / "seed_a1"
    long_dir = "services/distributed/coordination/reconciliation/storage/snapshot_verifier_v2/internal"
    (seed / long_dir).mkdir(parents=True)
    long_inputs = []
    for idx in range(12):
        rel = f"{long_dir}/protocol_handshake_recovery_validator_component_{idx:02d}.py"
        (seed / rel).write_text(f"VAL = {idx}\n", encoding="utf-8")
        long_inputs.append(rel)
    long_test = f"{long_dir}/test_protocol_handshake_recovery_under_partition.py"
    (seed / long_test).write_text("def test_handshake_recovery_under_partition(): pass\n", encoding="utf-8")
    (seed / "README.md").write_text("v1\n", encoding="utf-8")
    assert max(len(p) for p in long_inputs) >= 130

    with Store.initialize(tmp_path / "state" / "store.sqlite3", seed, origin="a1") as store:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=v1)
        cli = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path / "ws1", boundary=v1))

        s1 = rec.begin_activity(f"pytest -v {long_test}", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(read_paths=(*long_inputs, long_test), exit_code=0),
            stdout=f"{long_test}::test_handshake_recovery_under_partition PASSED [100%]\n1 passed in 0.02s\n",
        )
        for idx, rel in enumerate(long_inputs):
            _write_via_view(v1, rel, f"VAL = {idx + 100}\n")
        _write_via_view(v1, "README.md", "v2\n")

        # Publish auto-reminder <= 600 chars; command own output preserved; handle + expand hint present.
        pub = cli.dispatch(["publish", "-m", "doc update", "README.md"])
        assert pub.exit_code == 0
        assert "published: #2" in pub.stdout
        assert "CHANGES: README.md@v2" in pub.stdout
        assert "local: basis #2, head #2" in pub.stdout
        pub_auto = _extract_mutation_auto_stale_text(pub.stdout)
        assert pub_auto, "Expected auto STALE TESTS block on first publish"
        assert re.search(r"^STALE TESTS(?:\s*\(\d+\))?:", pub_auto, re.MULTILINE)
        assert len(pub_auto) <= AUTO_REMINDER_MAX_CHARS
        assert f"[pass, {s1.act_id}]" in pub_auto
        assert "(+" in pub_auto and "more)" in pub_auto
        assert f"pf show {s1.act_id}" in pub_auto or "pf status" in pub_auto

        # Explicit default risk summaries (status, impact, check) <= 1,200 chars, NOT swallowed by dedupe!
        for argv, expand_flag in (
            (["status"], "pf status --all"),
            (["impact", long_inputs[0]], "pf impact --all"),
            (["check"], "pf check --all"),
        ):
            resp = cli.dispatch(argv)
            assert resp.exit_code == 0
            risk = _extract_risk_sections_text(resp.stdout)
            assert "STALE TESTS" in risk
            assert len(risk) <= EXPLICIT_RISK_SUMMARY_MAX_CHARS, f"{argv} risk len={len(risk)} > 1200"
            assert f"[pass, {s1.act_id}]" in risk
            assert f"pf show {s1.act_id}" in risk or expand_flag in risk

        # Lossless expansion via `--all`, `--json`, `--toon`, and `pf show a1`.
        for all_argv in (["status", "--all"], ["impact", "--all", long_inputs[0]], ["check", "--all"]):
            r_all = cli.dispatch(all_argv)
            assert r_all.exit_code == 0
            for rel in long_inputs:
                assert rel in r_all.stdout, f"{all_argv} truncated path {rel}"
            assert f"{long_test}::test_handshake_recovery_under_partition" in r_all.stdout

        r_json = cli.dispatch(["status", "--json"])
        r_toon = cli.dispatch(["status", "--toon"])
        assert r_json.exit_code == 0 and r_toon.exit_code == 0
        parsed_json = json.loads(r_json.stdout)
        assert len(parsed_json["stale_tests"][0]["direct_drifts"]) == 12
        for rel in long_inputs:
            assert rel in r_toon.stdout

        r_show = cli.dispatch(["show", s1.act_id, "--json"])
        assert r_show.exit_code == 0
        show_payload = json.loads(r_show.stdout)
        assert len(show_payload["evidence"]["test_evaluations"][0]["direct_drifts"]) == 12

        # Underlying engine retains all 12 drifts untouched by display budgets.
        eng_rep = StalenessEngine(store, "w1").analyze()
        assert len(eng_rep.stale_tests) == 1
        assert len(eng_rep.stale_tests[0].direct_drifts) == 12


def test_a2_and_a5_multibyte_cjk_paths_respect_unicode_and_utf8_bounds(tmp_path: Path) -> None:
    """A2 & A5: Multi-byte UTF-8 CJK paths (18 drifts & 10-item composite) fit 600/1200 chars and <= 1800/3600 UTF-8 bytes."""
    seed = tmp_path / "seed_a2"
    cjk_dir = "核心模块/分布式工作区/血缘追踪校验组件/长路径多字节样例"
    (seed / cjk_dir).mkdir(parents=True)
    cjk_inputs = []
    for idx in range(18):
        rel = f"{cjk_dir}/依赖源文件_校验规则与版本记录_{idx:02d}.py"
        (seed / rel).write_text(f"值 = {idx}\n", encoding="utf-8")
        cjk_inputs.append(rel)
    cjk_test = f"{cjk_dir}/测试_多字节路径与状态一致性校验.py"
    (seed / cjk_test).write_text("def test_中文多字节路径校验(): pass\n", encoding="utf-8")
    (seed / "说明.md").write_text("初版\n", encoding="utf-8")

    with Store.initialize(tmp_path / "state" / "store.sqlite3", seed, origin="a2") as store:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=v1)
        cli = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path / "ws1", boundary=v1))

        s1 = rec.begin_activity(f"pytest -v {cjk_test}", ".")
        rec.finish_activity(
            s1,
            observation=CommandObservation(read_paths=(*cjk_inputs, cjk_test), exit_code=0),
            stdout=f"{cjk_test}::test_中文多字节路径校验 PASSED [100%]\n1 passed in 0.02s\n",
        )
        for idx, rel in enumerate(cjk_inputs):
            _write_via_view(v1, rel, f"值 = {idx + 100}\n")
        _write_via_view(v1, "说明.md", "二版\n")

        pub = cli.dispatch(["publish", "-m", "更新说明", "说明.md"])
        assert pub.exit_code == 0
        pub_auto = _extract_mutation_auto_stale_text(pub.stdout)
        assert pub_auto
        assert len(pub_auto) <= AUTO_REMINDER_MAX_CHARS
        assert len(pub_auto.encode("utf-8")) <= AUTO_REMINDER_MAX_CHARS * 3
        assert f"[pass, {s1.act_id}]" in pub_auto

        st = cli.dispatch(["status"])
        assert st.exit_code == 0
        risk = _extract_risk_sections_text(st.stdout)
        assert len(risk) <= EXPLICIT_RISK_SUMMARY_MAX_CHARS
        assert len(risk.encode("utf-8")) <= EXPLICIT_RISK_SUMMARY_MAX_CHARS * 3
        assert f"[pass, {s1.act_id}]" in risk

        # `--all` & `--toon` keep every CJK path lossless.
        st_all = cli.dispatch(["status", "--all"])
        st_toon = cli.dispatch(["status", "--toon"])
        for rel in cjk_inputs:
            assert rel in st_all.stdout
            assert rel in st_toon.stdout

    # A5: 10-item multi-byte CJK composite + 2 unknown coverage.
    cjk_drifts = tuple(
        InputDrift(f"核心模块/共享配置/版本定义文件_{j:02d}.py", j + 1, j + 1, j + 10, 1, is_draft=True)
        for j in range(5)
    )
    cjk_tests = tuple(
        StaleTestRecord(
            act_id=f"a{i + 30}",
            framework="pytest",
            nodeid=f"核心模块/子系统_{i:02d}/一致性校验测试.py::test_跨节点状态回放_{i:02d}",
            last_status=TestCaseStatus.FAIL if i == 0 else TestCaseStatus.PASS,
            file_path=f"核心模块/子系统_{i:02d}/一致性校验测试.py",
            direct_drifts=cjk_drifts,
            root_drifts=cjk_drifts,
            in_trunk=True,
        )
        for i in range(10)
    )
    cjk_unknown = tuple(
        UnknownCoverageRecord(
            act_id=f"a{i + 60}",
            target_kind="test",
            target_id=f"核心模块/动态生成_{i:02d}::test_未知位置_{i:02d}",
            reason="unknown_definition",
            input_completeness=str(InputCompleteness.OBSERVED),
            last_status=TestCaseStatus.PASS,
        )
        for i in range(2)
    )
    pub_txt = format_publish_text(
        PublishResult(state="published", session_id="w1", publication=2, from_basis=1, head=2, reason="cjk"),
        stale_tests=cjk_tests,
    )
    auto_blk = _extract_mutation_auto_stale_text(pub_txt)
    assert len(auto_blk) <= AUTO_REMINDER_MAX_CHARS
    assert len(auto_blk.encode("utf-8")) <= AUTO_REMINDER_MAX_CHARS * 3
    assert "STALE TESTS (10):" in auto_blk
    assert "[fail, a30]" in auto_blk
    assert "pf status" in auto_blk

    st_rep = StatusReport(
        session_id="w1",
        basis=2,
        trunk_head=2,
        drafts=(),
        staleness=StalenessReport(
            session_id="w1",
            stale_artifacts=(),
            stale_tests=cjk_tests,
            unknown_coverage=cjk_unknown,
        ),
    )
    st_txt = format_status_text(st_rep, show_all=False)
    risk_a5 = _extract_risk_sections_text(st_txt)
    assert len(risk_a5) <= EXPLICIT_RISK_SUMMARY_MAX_CHARS
    assert len(risk_a5.encode("utf-8")) <= EXPLICIT_RISK_SUMMARY_MAX_CHARS * 3
    assert "STALE TESTS (10):" in risk_a5
    assert "UNKNOWN COVERAGE (2):" in risk_a5
    assert "[fail, a30]" in risk_a5


# ---------------------------------------------------------------------------
# 2. Calibration Sample A3: Multi-Error Composite & Risk Priority Ordering
# ---------------------------------------------------------------------------


def test_a3_multi_error_composite_prioritizes_failures_and_fits_1200_across_status_impact_check() -> None:
    """A3: 10 stale tests + 6 stale artifacts + 2 failed + 2 ambiguous + 3 unknown fit <= 1200 chars with fail first."""
    drifts = tuple(
        InputDrift(f"pkg/core/pipeline_dep_{j:02d}.go", j + 1, j + 1, j + 20, 1, is_draft=True)
        for j in range(6)
    )
    # Intentionally put PASS items BEFORE FAIL items to verify fail-first sorting!
    stale_tests = tuple(
        StaleTestRecord(
            act_id=f"a{i + 10}",
            framework="go_test",
            nodeid=f"pkg/mod_{i:02d}/service_test.go::TestPipelineStage_{i:02d}",
            last_status=TestCaseStatus.FAIL if i >= 8 else TestCaseStatus.PASS,
            file_path=f"pkg/mod_{i:02d}/service_test.go",
            direct_drifts=drifts,
            root_drifts=drifts,
            in_trunk=True,
        )
        for i in range(10)
    )
    stale_artifacts = tuple(
        StaleArtifactDetail(
            artifact_path=f"build/stage_{i:02d}/worker_daemon_{i:02d}.elf",
            artifact_version_id=i + 1,
            artifact_version=1,
            artifact_tier=Tier.ARTIFACT,
            producer_act_id=f"a{i + 50}",
            producer_cmd=f"cc -O2 pkg/core/pipeline_dep_00.c -o build/stage_{i:02d}/worker_daemon_{i:02d}.elf",
            producer_exit_code=0,
            direct_drifts=drifts,
            root_drifts=drifts,
            in_trunk=True,
        )
        for i in range(6)
    )
    failed_tests = tuple(
        FailedTestRecord(
            act_id=f"a{i + 70}",
            framework="go_test",
            nodeid=f"pkg/critical/auth_test.go::TestTokenVerify_{i:02d}",
            status=TestCaseStatus.FAIL,
            message_head="assertion failed: expected signature verification error on expired nonce",
            file_path="pkg/critical/auth_test.go",
            in_trunk=True,
            workspace_scope=str(WorkspaceScope.IN_TREE),
        )
        for i in range(2)
    )
    ambig_artifacts = tuple(
        AmbiguousArtifactDetail(
            artifact_path=f"build/shared/libbundle_{i:02d}.a",
            artifact_version_id=100 + i,
            artifact_version=1,
            artifact_tier=Tier.ARTIFACT,
            primary_act_id=f"a{i + 80}",
            candidates=(
                ProducerCandidate(
                    act_id=f"a{i + 80}",
                    session_id="w1",
                    cmd="ar rcs libbundle.a a.o",
                    exit_code=0,
                    input_paths=("src/a.c",),
                    is_primary=True,
                    direct_drifts=(drifts[0],),
                ),
                ProducerCandidate(
                    act_id=f"a{i + 90}",
                    session_id="w1",
                    cmd="ar rcs libbundle.a b.o",
                    exit_code=0,
                    input_paths=("src/b.c",),
                    is_primary=False,
                ),
            ),
            in_trunk=True,
        )
        for i in range(2)
    )
    unknown_cov = tuple(
        UnknownCoverageRecord(
            act_id=f"a{i + 110}",
            target_kind="test",
            target_id=f"pkg/dynamic/gen_{i:02d}::TestGenerated_{i:02d}",
            reason="unknown_definition",
            input_completeness=str(InputCompleteness.UNOBSERVED),
            last_status=TestCaseStatus.PASS,
        )
        for i in range(3)
    )

    staleness = StalenessReport(
        session_id="w1",
        stale_artifacts=stale_artifacts,
        stale_tests=stale_tests,
        failed_tests=failed_tests,
        ambiguous_artifacts=ambig_artifacts,
        unknown_coverage=unknown_cov,
        coverage_status=str(CoverageStatus.FAILED),
    )

    # Check status, impact, and check default outputs all stay <= 1200 chars & preserve every risk class.
    st_txt = format_status_text(StatusReport(session_id="w1", basis=1, trunk_head=1, drafts=(), staleness=staleness))
    imp_txt = format_impact_text(
        ImpactReport(
            session_id="w1",
            target_paths=("pkg/core/pipeline_dep_00.go",),
            stale_artifacts=stale_artifacts,
            stale_tests=stale_tests,
            failed_tests=failed_tests,
            ambiguous_artifacts=ambig_artifacts,
            unknown_coverage=unknown_cov,
        )
    )
    chk_txt = format_check_text(
        CheckReport(
            session_id="w1",
            basis=1,
            trunk_head=1,
            target_paths=(),
            drafts=(),
            staleness=staleness,
            recent_activities=(),
        )
    )

    for label, txt, expand_cmd in (
        ("status", st_txt, "pf status --all"),
        ("impact", imp_txt, "pf impact --all"),
        ("check", chk_txt, "pf check --all"),
    ):
        risk = _extract_risk_sections_text(txt)
        assert len(risk) <= EXPLICIT_RISK_SUMMARY_MAX_CHARS, f"{label} risk={len(risk)} > 1200:\n{risk}"
        assert "STALE ARTIFACTS (6):" in risk
        assert "AMBIGUOUS ARTIFACTS (2):" in risk
        assert "STALE TESTS (10):" in risk
        assert "FAILED TESTS (2):" in risk
        assert "UNKNOWN COVERAGE (3):" in risk
        # Failing stale tests (a18/a19) MUST appear before passing stale tests!
        assert "[fail, a18]" in risk
        assert "[fail, a70]" in risk
        assert expand_cmd in risk

    # `--all` views are 100% lossless!
    for txt_all in (
        format_status_text(
            StatusReport(session_id="w1", basis=1, trunk_head=1, drafts=(), staleness=staleness), show_all=True
        ),
        format_impact_text(
            ImpactReport(
                session_id="w1",
                target_paths=("pkg/core/pipeline_dep_00.go",),
                stale_artifacts=stale_artifacts,
                stale_tests=stale_tests,
                failed_tests=failed_tests,
                ambiguous_artifacts=ambig_artifacts,
                unknown_coverage=unknown_cov,
            ),
            show_all=True,
        ),
        format_check_text(
            CheckReport(
                session_id="w1",
                basis=1,
                trunk_head=1,
                target_paths=(),
                drafts=(),
                staleness=staleness,
                recent_activities=(),
            ),
            show_all=True,
        ),
    ):
        assert "... (+" not in txt_all
        for i in range(10):
            assert f"TestPipelineStage_{i:02d}" in txt_all
        for i in range(6):
            assert f"worker_daemon_{i:02d}.elf" in txt_all
        for i in range(3):
            assert f"TestGenerated_{i:02d}" in txt_all

    # Mutation auto-reminder combining stale artifacts + stale tests stays <= 600 chars.
    pub_txt = format_publish_text(
        PublishResult(state="published", session_id="w1", publication=2, from_basis=1, head=2, reason="multi"),
        stale_artifacts=stale_artifacts,
        stale_tests=stale_tests,
    )
    auto_blk = _extract_mutation_auto_stale_text(pub_txt)
    assert len(auto_blk) <= AUTO_REMINDER_MAX_CHARS
    assert "STALE ARTIFACTS (6):" in auto_blk
    assert "STALE TESTS (10):" in auto_blk
    assert "[fail, a18]" in auto_blk
    assert "pf status" in auto_blk


# ---------------------------------------------------------------------------
# 3. Calibration Samples A4 (`pf_context` 600 cap) & A6 (Shared 600 Pool)
# ---------------------------------------------------------------------------


def test_a4_and_a6_shared_600_auto_reminder_pool_preserves_priority_and_command_output(tmp_path: Path) -> None:
    """A4 & A6: `DEFAULT_MAX_CONTEXT_CHARS == 600`; `pf_context` + mutation auto-stale share 600-char pool."""
    assert DEFAULT_MAX_CONTEXT_CHARS == 600

    # A4: 5 cross-channel lines cap cleanly at <= 600 chars with overflow footer when > 600.
    long_ctx_lines = [
        "! conflict: src/core/engine.py [text] draft=src/core/engine.py@~3 vs public=src/core/engine.py@v5 [w2] (pf status)",
        "! in-flight: w2 editing pkg/storage/wal_checkpoint_manager.go (+Commit, ~Flush) [both_writing; unpublished]",
        '! peer update: pkg/storage/manifest_v2.go@v4 [w3, pub #12] +24/-8 | "switched manifest checksum to sha256" (pf diff)',
        '! dead-end d4 [w2] pkg/storage/wal_checkpoint_manager.go exit=1: "direct mmap lock deadlocked on fsync" (pf show d4)',
        "! in-flight: w3 editing pkg/api/server_handler.go (~ServeHTTP) [read_then_peer_write; unpublished]",
        '! peer update: pkg/api/router.go@v9 [w3, pub #14] +80/-12 | "added streaming backpressure handler" (pf diff)',
    ]
    kept, capped = _cap_pf_context_indices(long_ctx_lines)
    assert len(capped) <= 600
    assert 0 in kept and 1 in kept
    assert "(+" in capped and "more PF notice(s); run `pf status`)" in capped

    # Single oversized first line (> 600 chars) + remaining lines still stays <= 600 and preserves footer!
    oversized = ["! conflict: " + ("x" * 700), "! in-flight: w2 editing a.py"]
    _, capped_ov = _cap_pf_context_indices(oversized)
    assert len(capped_ov) <= 600
    assert "(+1 more PF notice(s); run `pf status`)" in capped_ov

    # A6 end-to-end via PFAnnotatedToolWorkspace.call("bash", ...):
    seed = tmp_path / "seed_a6"
    (seed / "src").mkdir(parents=True)
    (seed / "tests").mkdir(parents=True)
    (seed / "docs").mkdir(parents=True)
    (seed / "src" / "engine.py").write_text("X = 1\n", encoding="utf-8")
    (seed / "src" / "manifest.py").write_text("M = 1\n", encoding="utf-8")
    for idx in range(6):
        (seed / "src" / f"dep_{idx:02d}.py").write_text(f"D = {idx}\n", encoding="utf-8")
    (seed / "tests" / "test_suite.py").write_text("def test_0(): pass\n", encoding="utf-8")
    (seed / "docs" / "note.md").write_text("v1\n", encoding="utf-8")

    with Store.initialize(tmp_path / "state" / "store.sqlite3", seed, origin="a6") as store:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        r1 = ActivityRecorder(store, "w1", boundary=v1)
        cli1 = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path / "ws1", boundary=v1))

        # Peer w2 publishes manifest.py (peer update) and opens unpublished draft on engine.py (in-flight).
        _write_via_view(v2, "src/manifest.py", "M = 2\n")
        assert publish(store, "w2", "peer manifest update", ["src/manifest.py"], boundary=v2).state == "published"
        _write_via_view(v2, "src/engine.py", "X = 99\n")

        # w1 runs 5 tests depending on src/dep_*.py, then mutates them.
        s_test = r1.begin_activity("pytest -v tests/test_suite.py", ".")
        r1.finish_activity(
            s_test,
            observation=CommandObservation(
                read_paths=(*(f"src/dep_{i:02d}.py" for i in range(6)), "tests/test_suite.py"),
                exit_code=0,
            ),
            stdout="\n".join(f"tests/test_suite.py::test_case_{i:02d} PASSED" for i in range(5)) + "\n5 passed\n",
        )
        for idx in range(6):
            _write_via_view(v1, f"src/dep_{idx:02d}.py", f"D = {idx + 100}\n")

        # w1 runs a compound bash command that reads engine.py + manifest.py AND runs `pf publish docs/note.md`.
        _write_via_view(v1, "docs/note.md", "v2\n")

        s_bash = r1.begin_activity("cat src/engine.py src/manifest.py && pf publish -m 'doc update' docs/note.md", ".")
        r1.finish_activity(
            s_bash,
            observation=CommandObservation(read_paths=("src/engine.py", "src/manifest.py"), exit_code=0),
        )

        class Publisher(_FakeInnerToolWorkspace):
            def call(self, name, arguments):
                response = cli1.dispatch(["publish", "-m", "doc update", "docs/note.md"], attempt_id=s_bash.act_id)
                assert response.exit_code == 0
                # Peer w2 publishes a newer manifest.py (unsynced peer update) while keeping unpublished draft on engine.py (in-flight).
                _write_via_view(v2, "src/manifest.py", "M = 3\n")
                assert publish(store, "w2", "peer manifest v3", ["src/manifest.py"], boundary=v2).state == "published"
                return {"exit_code": 0, "output": "X = 1\nM = 1\n" + response.stdout, "act_id": s_bash.act_id}

        wrapped = PFAnnotatedToolWorkspace(Publisher({}), store, "w1", "/app", cli_dispatcher=cli1)  # type: ignore[arg-type]
        final_receipt = wrapped.call(
            "bash",
            {"command": "cat src/engine.py src/manifest.py && pf publish -m 'doc update' docs/note.md"},
        )

        pf_ctx = str(final_receipt.get("pf_context") or "")
        out_txt = str(final_receipt.get("output") or "")
        auto_stale = _extract_mutation_auto_stale_text(out_txt)
        assert pf_ctx, "Expected pf_context (in-flight + peer update)"
        assert "in-flight" in pf_ctx and "peer update" in pf_ctx
        # Combined auto-reminders across pf_context + mutation auto-stale <= 600!
        sep = 2 if (pf_ctx and auto_stale) else 0
        assert len(pf_ctx) + sep + len(auto_stale) <= AUTO_REMINDER_MAX_CHARS
        # Command's own stdout and publish result lines are NEVER truncated!
        assert "X = 1\nM = 1\n" in out_txt
        assert "published: #" in out_txt
        assert "CHANGES: docs/note.md@v" in out_txt
        assert "local: basis #" in out_txt


# ---------------------------------------------------------------------------
# 4. Unified `--toon`, `--json`, `--all`, Structured Errors (Exit 2), Pagination & Privacy
# ---------------------------------------------------------------------------


def test_toon_json_all_errors_pagination_and_privacy_isolation(tmp_path: Path) -> None:
    """Verify `--toon` / `--json` / `--all` completeness, exit code 2 errors, pagination, and zero peer leak."""
    seed = tmp_path / "seed_cli"
    (seed / "src").mkdir(parents=True)
    (seed / "tests").mkdir(parents=True)
    (seed / "src" / "app.ts").write_text("export const v = 1;\n", encoding="utf-8")
    (seed / "tests" / "app.test.ts").write_text("// ts test\n", encoding="utf-8")

    with Store.initialize(tmp_path / "state" / "store.sqlite3", seed, origin="cli") as store:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        r1 = ActivityRecorder(store, "w1", boundary=v1)
        cli1 = PFCliDispatcher(
            ValidationRunner(store, "w1", tmp_path / "ws1", boundary=v1),
            checkpoints=Features(capture=True, read=True, manual=True, execute=True),
        )
        cli2 = PFCliDispatcher(
            ValidationRunner(store, "w2", tmp_path / "ws2", boundary=v2),
            checkpoints=Features(capture=True, read=True, manual=True, execute=True),
        )

        # Vitest run + w1 private draft that must NEVER leak into w2 even under --all / --json / --toon.
        s1 = r1.begin_activity("npx vitest run tests/app.test.ts", ".")
        r1.finish_activity(
            s1,
            observation=CommandObservation(read_paths=("src/app.ts", "tests/app.test.ts"), exit_code=0),
            stdout=" ✓ tests/app.test.ts  (1 test) 4ms\n Test Files  1 passed (1)\n",
        )
        _write_via_view(v1, "src/app.ts", "export const v = 2;\n")
        _write_via_view(v1, "src/private_secret.ts", "export const SECRET = 'TOP_SECRET_W1_ONLY';\n")

        # Save 3 manual checkpoints for pagination test.
        for idx in range(3):
            cp = cli1.dispatch(["checkpoint", "-m", f"cp-{idx}"])
            assert cp.exit_code == 0

        # Publish 3 trunk versions of src/app.ts to test `pf log` pagination.
        for idx in range(3):
            _write_via_view(v1, "src/app.ts", f"export const v = {idx + 10};\n")
            pub = cli1.dispatch(["publish", "-m", f"pub-{idx}", "src/app.ts"])
            assert pub.exit_code == 0

        # 1. `--toon` works across status / impact / check / log / show / checkpoints (both global & subcmd flag).
        for argv in (
            ["status", "--toon"],
            ["--toon", "status"],
            ["impact", "--toon", "src/app.ts"],
            ["check", "--toon"],
            ["log", "--toon"],
            ["show", s1.act_id, "--toon"],
            ["checkpoints", "--limit", "2", "--toon"],
        ):
            r = cli1.dispatch(argv)
            assert r.exit_code == 0, f"{argv} failed: {r.stdout}"
            assert ":" in r.stdout and not r.stdout.lstrip().startswith("{")

        # 2. Combining `--json` and `--toon` returns exit code 2.
        for bad_combo in (
            ["--json", "--toon", "status"],
            ["status", "--json", "--toon"],
            ["--json", "impact", "--toon"],
            ["check", "--toon", "--json"],
            ["publish", "-m", "x", "--json", "--toon"],
        ):
            r = cli1.dispatch(bad_combo)
            assert r.exit_code == 2
            assert "cannot combine --json and --toon" in r.stdout

        # 3. Unknown flags exit 2 in text, --json, AND --toon across every command.
        for subcmd in VALID_COMMANDS:
            r_txt = cli1.dispatch([subcmd, "--nonexistent-axi-flag"])
            assert r_txt.exit_code == 2
            out_txt = r_txt.stderr if subcmd == "cat" else r_txt.stdout
            assert 2 <= len(out_txt.splitlines()) <= 4

            r_js = cli1.dispatch([subcmd, "--nonexistent-axi-flag", "--json"])
            assert r_js.exit_code == 2
            assert json.loads(r_js.stdout)["kind"] == "usage"

            r_tn = cli1.dispatch([subcmd, "--nonexistent-axi-flag", "--toon"])
            assert r_tn.exit_code == 2
            assert "kind: usage" in r_tn.stdout

        # 4. Pagination: `pf log --limit` and `pf checkpoints --limit --cursor` + invalid pagination -> exit 2.
        log_p1 = cli1.dispatch(["log", "--limit", "2"])
        assert log_p1.exit_code == 0
        assert "(2 of 3" in log_p1.stdout and "pf log --all" in log_p1.stdout
        log_all = cli1.dispatch(["log", "--all"])
        assert log_all.exit_code == 0 and "pf log --all" not in log_all.stdout
        for bad_log in (["log", "--limit", "0"], ["log", "--limit", "-3"], ["log", "--limit", "abc"]):
            assert cli1.dispatch(bad_log).exit_code == 2

        cp_p1 = cli1.dispatch(["checkpoints", "--limit", "2", "--cursor", "0", "--json"])
        assert cp_p1.exit_code == 0
        cp_d1 = json.loads(cp_p1.stdout)
        assert cp_d1["truncated"] is True and cp_d1["next_cursor"] == 2
        cp_p2 = cli1.dispatch(["checkpoints", "--limit", "2", "--cursor", "2", "--json"])
        assert cp_p2.exit_code == 0
        assert len(json.loads(cp_p2.stdout)["checkpoints"]) == 1
        for bad_cp in (["checkpoints", "--limit", "0"], ["checkpoints", "--limit", "101"], ["checkpoints", "--cursor", "-1"]):
            assert cli1.dispatch(bad_cp).exit_code == 2

        # 5. Cross-member privacy: w2 sees ZERO of w1's unpublished draft bytes or private test lineage
        # even under `--all` / `--json` / `--toon`.
        for w2_argv in (
            ["status", "--all"],
            ["status", "--json"],
            ["status", "--toon"],
            ["impact", "--all"],
            ["check", "--all"],
        ):
            r_w2 = cli2.dispatch(w2_argv)
            assert r_w2.exit_code == 0
            assert "TOP_SECRET_W1_ONLY" not in r_w2.stdout
            if w2_argv[0] in ("impact", "check"):
                assert "private_secret.ts" not in r_w2.stdout


# ---------------------------------------------------------------------------
# 5. Multi-Command Single Tool Call (Elision-Resilient Dedupe) & Tool-Layer Truncation
# ---------------------------------------------------------------------------


def test_multi_command_elided_dedupe_and_tool_layer_truncation_safety(tmp_path: Path) -> None:
    """Verify elision-resilient multi-command dedupe and tool-layer head/tail truncation safety."""
    seed = tmp_path / "seed_multi"
    long_dir = "services/distributed/coordination/reconciliation/storage/snapshot_verifier_v2/internal"
    (seed / long_dir).mkdir(parents=True)
    long_inputs = []
    for idx in range(10):
        rel = f"{long_dir}/component_dependency_module_{idx:02d}.py"
        (seed / rel).write_text(f"X = {idx}\n", encoding="utf-8")
        long_inputs.append(rel)
    long_test = f"{long_dir}/test_long_path_reconciliation_suite.py"
    (seed / long_test).write_text("def test_reconcile_case(): pass\n", encoding="utf-8")
    (seed / "docs").mkdir(parents=True)
    (seed / "docs" / "a.md").write_text("a1\n", encoding="utf-8")

    with Store.initialize(tmp_path / "state" / "store.sqlite3", seed, origin="multi") as store:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        r1 = ActivityRecorder(store, "w1", boundary=v1)
        cli1 = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path / "ws1", boundary=v1))

        s1 = r1.begin_activity(f"pytest -v {long_test}", ".")
        r1.finish_activity(
            s1,
            observation=CommandObservation(read_paths=(*long_inputs, long_test), exit_code=0),
            stdout=f"{long_test}::test_reconcile_case PASSED [100%]\n1 passed in 0.01s\n",
        )
        for idx, rel in enumerate(long_inputs):
            _write_via_view(v2, rel, f"X = {idx + 50}\n")
        assert publish(store, "w2", "peer long update", long_inputs, boundary=v2).state == "published"

        # `pf sync` formats at 64-char auto path elision; `pf status` formats at 96-char explicit path elision.
        with cli1.capture_notice_frames() as frames:
            r_sync = cli1.dispatch(["sync"], attempt_id="bash")
            r_status = cli1.dispatch(["status"], attempt_id="bash")
        assert r_sync.exit_code == 0 and "STALE TESTS (1):" in r_sync.stdout
        assert r_status.exit_code == 0 and "STALE TESTS:" in r_status.stdout

        # 1. Even though the elided path strings differ between `sync` (64-char) and `status` (96-char),
        # `assemble_receipt` deduplicates the earlier mutation block while preserving
        # `synced:`, `PULLED:`, `local:`, `status`, and trailing errors!
        combined = r_sync.stdout + r_status.stdout + "error: unknown flag '--bad' for `check`\n"
        deduped, _ = assemble_receipt(combined, frames, "bash")
        assert deduped.count(f"[pass, {s1.act_id}]") == 1
        assert "synced: basis #1 -> head #2" in deduped
        assert "PULLED" in deduped
        assert "local: basis #2, head #2" in deduped
        assert "session: w1 |" in deduped
        assert "error: unknown flag '--bad' for `check`" in deduped

        # 2. One RPC and two identical byte copies are ambiguous. Preserve historical text.
        dup_mut = r_sync.stdout + r_sync.stdout
        deduped_mut, events = assemble_receipt(dup_mut, frames, "bash")
        assert deduped_mut == dup_mut and not events
        assert deduped_mut.count("synced: basis #1 -> head #2") == 2

        # 3. Non-overlapping `pf sync && pf impact docs/a.md` preserves sync's unique risk.
        r_imp_unrel = cli1.dispatch(["impact", "docs/a.md"])
        kept_non_overlap, _ = assemble_receipt(r_sync.stdout + r_imp_unrel.stdout, frames, "bash")
        assert f"[pass, {s1.act_id}]" in kept_non_overlap

        # 4. Tool-layer head/tail truncation (`truncate_head_tail` + `truncate_tool_result`):
        # Huge command stdout + trailing sync + error -> truncation marker, command head/tail,
        # error, and `pf_context` stay intact and within budget!
        huge_stdout = "BUILD_START_MARKER\n" + ("compile line ok\n" * 400) + r_sync.stdout + "FINAL_ERROR_MARKER\n"
        bounded_out, was_trunc = truncate_head_tail(huge_stdout, max_chars=1500)
        assert was_trunc is True
        assert "... [truncated " in bounded_out
        assert "BUILD_START_MARKER" in bounded_out
        assert "FINAL_ERROR_MARKER" in bounded_out

        pf_ctx_text = "! in-flight: w2 editing src/core.py [read_then_peer_write; unpublished]"
        post_budget, _ = assemble_receipt(bounded_out, frames, "bash", pf_ctx_text)
        assert "... [truncated " in post_budget
        assert "BUILD_START_MARKER" in post_budget
        assert "FINAL_ERROR_MARKER" in post_budget
        rem_auto = _extract_mutation_auto_stale_text(post_budget)
        assert len(pf_ctx_text) + (2 if rem_auto else 0) + len(rem_auto) <= AUTO_REMINDER_MAX_CHARS

        # `truncate_tool_result` (Tier 1 compaction in host_loop) truncates bulky `output` while leaving `pf_context` intact.
        tool_receipt = {"exit_code": 1, "output": "LOG\n" * 5000, "pf_context": pf_ctx_text}
        t_res, did_t = truncate_tool_result(tool_receipt, max_chars=2000)
        assert did_t is True
        assert t_res["tier1_truncated"] is True
        assert t_res["pf_context"] == pf_ctx_text
        assert len(t_res["pf_context"]) <= AUTO_REMINDER_MAX_CHARS
