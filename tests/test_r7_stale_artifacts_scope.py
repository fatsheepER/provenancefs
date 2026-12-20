"""Tests for R7-2 non-heuristic trunk-membership scoping of PF `STALE ARTIFACTS`.

Covers:
1. Objective trunk-membership ranking (Rank 0..3 / Tier A vs Tier B) with zero hardcoded
   directory or filename blacklists, lossless underlying lineage, and `to_dict()` fields.
2. Self-contained synthetic PF-003 scenario (3 trunk `results/*.npz` + 64 private-subdir
   artifacts): `pf status`, `pf status --all | head -18`, `pf check`, `pf impact`,
   `pf publish` / `pf sync` footers (both Tier A > 0 and Tier A == 0 with Tier B > 0),
   and `--json` lossless output.
3. Read-only replay test against `/home/feiyang/codes/provenancefs/runs/TB4-R1-4.2-PF-003`
   (copies `store.sqlite3` into `tmp_path`, never mutates `runs/`, gracefully skips in CI).
4. Real `libfuse3` `MountedSession` + `pf-trace` transitive staleness chain regression
   (`src.py -> private_dir/tmp.npz -> results/out.npz`) verifying transitive propagation
   across a Tier B intermediate into a Tier A trunk artifact.
5. `pf_runner.metrics._count_stale_mentions()` contract protection verifying
   `STALE ARTIFACTS (0): +N unpublished local outside trunk dirs (pf status --all)` counts as 0
   while Tier A > 0 counts accurately.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
from pathlib import Path

import pytest

from pf_core.activity import ActivityRecorder
from pf_core.cli import PFCliDispatcher
from pf_core.cli_format import (
    DEFAULT_MUTATION_STALE_ARTIFACTS_LIMIT,
    DEFAULT_STATUS_STALE_ARTIFACTS_LIMIT,
    format_publish_text,
    format_status_text,
    format_sync_text,
)
from pf_core.contracts import Tier
from pf_core.mount import MountedSession
from pf_core.observer import CommandObservation
from pf_core.publication import PublishResult, SyncResult, publish
from pf_core.staleness import (
    InputDrift,
    StaleArtifactDetail,
    StalenessEngine,
    StalenessReport,
)
from pf_core.store import Store
from pf_core.validation import DEFAULT_PF_TRACE_HOST_BIN, StatusReport, ValidationRunner
from pf_core.view import View
from pf_runner.metrics import _count_stale_mentions

pytestmark = pytest.mark.real_stack

PF_003_STORE_PATH = Path("/home/feiyang/codes/provenancefs/runs/TB4-R1-4.2-PF-003/pf-state/store.sqlite3")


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
    store = Store.initialize(db_path, seed, origin="test:r7-stale-artifacts-scope")
    return store, db_path


def _write_via_view(view: View, relpath: str, payload: bytes | str) -> None:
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
        fh = view.create(relpath, stat.S_IFREG | 0o644, pid)
    else:
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, pid)
    view.write(fh, raw, 0, pid)
    view.flush(fh, pid)
    view.release(fh, pid)


# ---------------------------------------------------------------------------
# 1. Objective 4-tier trunk-membership ranking & non-heuristic behavior
# ---------------------------------------------------------------------------


def test_stale_artifact_four_scope_ranks_and_zero_hardcoding(tmp_path: Path) -> None:
    """Verify Rank 0..3 classification purely from trunk membership (zero hardcoded dir names)."""
    store, _ = _make_store(
        tmp_path,
        {
            "submission/solve.py": "SOLVE = 1\n",
            "results/.keep": "",
            # Deliberately track a dir named `scratch/` on trunk to prove ZERO name blacklisting!
            "scratch/.keep": "",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        rec = ActivityRecorder(store, "w1", boundary=v1)

        # Build artifacts across all 4 objective ranks from submission/solve.py@v1.
        initial_tracked = ("results/walk.npz", "scratch/tracked.npz", "root_tracked.bin")
        unpublished = (
            "results/unpublished_in_trunk_dir.npz",  # Rank 1: unpublished in trunk dir `results`
            "scratch/unpublished_in_trunk_scratch.npz",  # Rank 1: `scratch` IS on trunk -> Tier A!
            "root_unpublished.npz",  # Rank 2: unpublished at workspace root (unambiguous derived)
            "aaa_private/sweep.npz",  # Rank 3: alphabetically first, but non-trunk dir -> Tier B
            "dev/out/jump.npz",  # Rank 3: non-trunk dir -> Tier B
            "results/nested_priv/tmp.npz",  # Rank 3: immediate parent `results/nested_priv` not on trunk
        )
        all_arts = (*initial_tracked, *unpublished)
        s1 = rec.begin_activity("python submission/solve.py", ".")
        for idx, rel in enumerate(all_arts):
            _write_via_view(v1, rel, b"PK\x03\x04\x00" + f"ART-{idx}".encode() * 16)
        rec.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("submission/solve.py",),
                write_paths=all_arts,
                exit_code=0,
            ),
        )

        # Publish ONLY `initial_tracked` to trunk so they become Rank 0 (`in_trunk == True`).
        assert publish(store, "w1", "publish tracked artifacts", list(initial_tracked), boundary=v1).state == "published"

        # Mutate upstream source -> all 9 artifacts become stale.
        _write_via_view(v1, "submission/solve.py", "SOLVE = 2\n")

        eng = StalenessEngine(store, "w1")
        rep = eng.analyze()
        by_path = {a.artifact_path: a for a in rep.stale_artifacts}
        assert set(by_path) == set(all_arts)

        # Rank 0 (Tier A): tracked on trunk (including tracked root binary and tracked `scratch/tracked.npz`).
        for p in initial_tracked:
            a = by_path[p]
            assert a.in_trunk is True
            assert a.in_trunk_dir is True
            assert a.scope_rank == 0
            assert a.tier == "A"

        # Rank 1 (Tier A): unpublished inside existing trunk subdirectories (including tracked `scratch/`).
        for p in ("results/unpublished_in_trunk_dir.npz", "scratch/unpublished_in_trunk_scratch.npz"):
            a = by_path[p]
            assert a.in_trunk is False
            assert a.in_trunk_dir is True
            assert a.scope_rank == 1
            assert a.tier == "A"

        # Rank 2 (Tier A): unpublished at workspace root.
        root_art = by_path["root_unpublished.npz"]
        assert root_art.in_trunk is False
        assert root_art.in_trunk_dir is True
        assert root_art.scope_rank == 2
        assert root_art.tier == "A"

        # Rank 3 (Tier B): unpublished inside non-trunk subdirectories.
        for p in ("aaa_private/sweep.npz", "dev/out/jump.npz", "results/nested_priv/tmp.npz"):
            a = by_path[p]
            assert a.in_trunk is False
            assert a.in_trunk_dir is False
            assert a.scope_rank == 3
            assert a.tier == "B"

        # Stable sort order by `(scope_rank, artifact_path)`.
        expected_order = [
            "results/walk.npz",
            "root_tracked.bin",
            "scratch/tracked.npz",
            "results/unpublished_in_trunk_dir.npz",
            "scratch/unpublished_in_trunk_scratch.npz",
            "root_unpublished.npz",
            "aaa_private/sweep.npz",
            "dev/out/jump.npz",
            "results/nested_priv/tmp.npz",
        ]
        assert [a.artifact_path for a in rep.stale_artifacts] == expected_order

        # `impact()` preserves the exact same `(scope_rank, artifact_path)` ordering.
        imp = eng.impact(["submission/solve.py"])
        assert [a.artifact_path for a in imp.stale_artifacts] == expected_order

        # `to_dict()` includes backward-compatible objective scope attributes.
        d0 = by_path["results/walk.npz"].to_dict()
        assert d0["in_trunk"] is True
        assert d0["in_trunk_dir"] is True
        assert d0["scope_rank"] == 0
        assert d0["tier"] == "A"

        d3 = by_path["aaa_private/sweep.npz"].to_dict()
        assert d3["in_trunk"] is False
        assert d3["in_trunk_dir"] is False
        assert d3["scope_rank"] == 3
        assert d3["tier"] == "B"
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 2. Synthetic PF-003 scenario (3 trunk + 64 private-subdir artifacts) & AXI UX
# ---------------------------------------------------------------------------


def test_synthetic_pf003_64_private_artifacts_status_publish_sync_and_all(tmp_path: Path) -> None:
    """Self-contained synthetic replica of TB4-R1-4.2-PF-003 with 3 trunk + 64 private-subdir artifacts."""
    store, _ = _make_store(
        tmp_path,
        {
            "submission/solve.py": "SOLVE = 1\n",
            "submission/helper.py": "H = 1\n",
            "results/.keep": "",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        rec2 = ActivityRecorder(store, "w2", boundary=v2)

        trunk_arts = ("results/walk.npz", "results/jump.npz", "results/run.npz")
        private_arts = tuple(
            [f"aaa_cfgtest/c{i:02d}.npz" for i in range(16)]
            + [f"dev/out_{i:02d}.npz" for i in range(24)]
            + [f"scratch/rob/r{i:02d}.npz" for i in range(24)]
        )
        assert len(private_arts) == 64

        # Produce and publish the 3 trunk artifacts first.
        s1 = rec2.begin_activity("python submission/solve.py --output results", ".")
        for p in trunk_arts:
            _write_via_view(v2, p, b"PK\x03\x04\x00" + p.encode() * 16)
        rec2.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("submission/solve.py",),
                write_paths=trunk_arts,
                exit_code=0,
            ),
        )
        assert publish(store, "w2", "publish official results", list(trunk_arts), boundary=v2).state == "published"

        # Produce 64 unpublished artifacts in private subdirectories.
        s2 = rec2.begin_activity("python sweep.py", ".")
        for p in private_arts:
            _write_via_view(v2, p, b"PK\x03\x04\x00" + p.encode() * 8)
        rec2.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("submission/solve.py",),
                write_paths=private_arts,
                exit_code=0,
            ),
        )

        # w1 updates submission/solve.py and publishes -> w2 syncs -> all 67 artifacts become stale!
        _write_via_view(v1, "submission/solve.py", "SOLVE = 2\n")
        assert publish(store, "w1", "update solve", ["submission/solve.py"], boundary=v1).state == "published"

        ws2 = tmp_path / "ws-w2"
        ws2.mkdir()
        runner2 = ValidationRunner(store, "w2", ws2, boundary=v2)
        cli2 = PFCliDispatcher(runner2)

        # `pf sync`: shows ONLY the 3 Tier A trunk artifacts + collapsed Tier B summary line.
        sync_resp = cli2.dispatch(["sync"])
        assert sync_resp.exit_code == 0
        assert "STALE ARTIFACTS (3):" in sync_resp.stdout
        assert "results/jump.npz@v1" in sync_resp.stdout
        assert "results/run.npz@v1" in sync_resp.stdout
        assert "results/walk.npz@v1" in sync_resp.stdout
        assert "aaa_cfgtest/c00.npz" not in sync_resp.stdout
        assert "+64 unpublished local stale artifact(s) outside trunk dirs (pf status --all)" in sync_resp.stdout
        assert _count_stale_mentions(sync_resp.stdout) == (1, 0)

        # Default `pf status`: header shows `3 (+64 local)`, section lists 3 Tier A + collapsed Tier B.
        st_resp = cli2.dispatch(["status"])
        assert st_resp.exit_code == 0
        assert "stale_artifacts: 3 (+64 local)" in st_resp.stdout
        stale_block = st_resp.stdout.split("STALE ARTIFACTS (3):", 1)[1].split("DRAFTS", 1)[0]
        assert "results/jump.npz@v1" in stale_block
        assert "results/run.npz@v1" in stale_block
        assert "results/walk.npz@v1" in stale_block
        assert "aaa_cfgtest/c00.npz" not in stale_block
        assert "+64 unpublished local stale artifact(s) outside trunk dirs (pf status --all)" in stale_block
        assert _count_stale_mentions(st_resp.stdout)[0] == 1

        # `pf status --all | head -18`: full lossless list (67) with results/{jump,run,walk}.npz at the very top!
        st_all_resp = cli2.dispatch(["status", "--all"])
        assert st_all_resp.exit_code == 0
        assert "STALE ARTIFACTS (67):" in st_all_resp.stdout
        head_18 = "\n".join(st_all_resp.stdout.splitlines()[:18])
        assert "results/jump.npz@v1" in head_18
        assert "results/run.npz@v1" in head_18
        assert "results/walk.npz@v1" in head_18
        assert head_18.index("results/walk.npz@v1") < head_18.index("aaa_cfgtest/c00.npz@~1")

        # `pf check` and `pf impact`: full lossless output sorted by `(scope_rank, artifact_path)`.
        chk_resp = cli2.dispatch(["check"])
        assert chk_resp.exit_code == 0
        assert "STALE ARTIFACTS (67):" in chk_resp.stdout
        assert chk_resp.stdout.index("results/walk.npz@v1") < chk_resp.stdout.index("aaa_cfgtest/c00.npz@~1")

        imp_resp = cli2.dispatch(["impact", "submission/solve.py"])
        assert imp_resp.exit_code == 0
        assert "STALE ARTIFACTS (67):" in imp_resp.stdout
        assert imp_resp.stdout.index("results/walk.npz@v1") < imp_resp.stdout.index("aaa_cfgtest/c00.npz@~1")

        # `--json`: full lossless 67 items, sorted with Tier A Rank 0 first and Tier B Rank 3 after.
        st_json = json.loads(cli2.dispatch(["status", "--json"]).stdout)
        assert st_json["stale_artifact_count"] == 67
        assert [a["artifact_path"] for a in st_json["stale_artifacts"][:3]] == [
            "results/jump.npz",
            "results/run.npz",
            "results/walk.npz",
        ]
        assert all(a["tier"] == "A" and a["scope_rank"] == 0 for a in st_json["stale_artifacts"][:3])
        assert all(a["tier"] == "B" and a["scope_rank"] == 3 for a in st_json["stale_artifacts"][3:])

        # Now rebuild ONLY the 3 trunk artifacts -> Tier A becomes 0 while 64 Tier B remain stale!
        s3 = rec2.begin_activity("python submission/solve.py --output results", ".")
        for p in trunk_arts:
            _write_via_view(v2, p, b"PK\x03\x04\x00" + b"V2-" + p.encode() * 16)
        rec2.finish_activity(
            s3,
            observation=CommandObservation(
                read_paths=("submission/solve.py",),
                write_paths=trunk_arts,
                exit_code=0,
            ),
        )

        # Default `pf status` with 0 Tier A + 64 Tier B: MUST emit `STALE ARTIFACTS (0): ...` (metrics hit = 0)!
        st0_resp = cli2.dispatch(["status"])
        assert st0_resp.exit_code == 0
        assert "stale_artifacts: 0 (+64 local)" in st0_resp.stdout
        assert (
            "STALE ARTIFACTS (0): +64 unpublished local outside trunk dirs (pf status --all)"
            in st0_resp.stdout
        )
        assert _count_stale_mentions(st0_resp.stdout)[0] == 0

        # `pf publish` with 0 Tier A + 64 Tier B: silently omits STALE ARTIFACTS warning block in text!
        pub_resp = cli2.dispatch(["publish", *trunk_arts, "-m", "rebuilt official results"])
        assert pub_resp.exit_code == 0
        assert "STALE ARTIFACTS" not in pub_resp.stdout
        assert _count_stale_mentions(pub_resp.stdout) == (0, 0)

        # `pf sync` with 0 Tier A + 64 Tier B: silently omits STALE ARTIFACTS warning block in text,
        # while `--json` stays lossless!
        _write_via_view(v1, "submission/helper.py", "H = 2\n")
        assert publish(store, "w1", "update helper", ["submission/helper.py"], boundary=v1).state == "published"
        sync0_resp = cli2.dispatch(["sync"])
        assert sync0_resp.exit_code == 0
        assert "STALE ARTIFACTS" not in sync0_resp.stdout
        assert _count_stale_mentions(sync0_resp.stdout) == (0, 0)

        _write_via_view(v1, "submission/helper.py", "H = 3\n")
        assert publish(store, "w1", "update helper again", ["submission/helper.py"], boundary=v1).state == "published"
        sync0_json = json.loads(cli2.dispatch(["sync", "--json"]).stdout)
        assert len(sync0_json["stale_artifacts"]) == 64
        assert all(a["tier"] == "B" for a in sync0_json["stale_artifacts"])
    finally:
        store.close()


def test_status_and_mutation_caps_with_mixed_tier_a_and_tier_b() -> None:
    """Verify Tier A overflow caps (5 in status, 3 in publish/sync) combined with Tier B folding."""
    drift = InputDrift("submission/solve.py", 1, 1, 2, 2)
    tier_a = [
        StaleArtifactDetail(
            artifact_path=f"results/a{i:02d}.npz",
            artifact_version_id=i,
            artifact_version=1,
            artifact_tier=Tier.ARTIFACT,
            producer_act_id=f"a{i}",
            producer_cmd="python solve.py",
            producer_exit_code=0,
            direct_drifts=(drift,),
            root_drifts=(drift,),
            in_trunk=True,
            in_trunk_dir=True,
        )
        for i in range(1, 8)
    ]
    tier_b = [
        StaleArtifactDetail(
            artifact_path=f"aaa_priv/b{i:02d}.npz",
            artifact_version_id=100 + i,
            artifact_version=1,
            artifact_tier=Tier.ARTIFACT,
            producer_act_id=f"b{i}",
            producer_cmd="python sweep.py",
            producer_exit_code=0,
            direct_drifts=(drift,),
            root_drifts=(drift,),
            in_trunk=False,
            in_trunk_dir=False,
        )
        for i in range(1, 10)
    ]
    # Intentionally pass Tier B first to verify formatter re-orders by `(scope_rank, artifact_path)`.
    mixed = tuple([*tier_b, *tier_a])

    report = StatusReport(
        session_id="w2",
        basis=1,
        trunk_head=1,
        drafts=(),
        staleness=StalenessReport(session_id="w2", stale_artifacts=mixed),
    )
    txt = format_status_text(report, show_all=False)
    assert "stale_artifacts: 7 (+9 local)" in txt
    assert "STALE ARTIFACTS (7):" in txt
    assert "results/a05.npz@v1" in txt
    assert "results/a06.npz@v1" not in txt
    assert f"... (+{7 - DEFAULT_STATUS_STALE_ARTIFACTS_LIMIT} more; run `pf status --all`)" in txt
    assert "+9 unpublished local stale artifact(s) outside trunk dirs (pf status --all)" in txt

    pub_txt = format_publish_text(
        PublishResult(state="published", session_id="w2", publication=2, from_basis=1, head=2, reason="ok"),
        stale_artifacts=mixed,
    )
    assert "STALE ARTIFACTS (7):" in pub_txt
    assert "results/a03.npz@v1" in pub_txt
    assert "results/a04.npz@v1" not in pub_txt
    assert f"... (+{7 - DEFAULT_MUTATION_STALE_ARTIFACTS_LIMIT} more; run `pf status`)" in pub_txt
    assert "+9 unpublished local stale artifact(s) outside trunk dirs (pf status --all)" in pub_txt

    sync_txt = format_sync_text(
        SyncResult(
            state="synced",
            session_id="w2",
            from_basis=1,
            head=2,
            pulled=({"version": "a@v2", "peer": "w1", "action": "modify"},),
        ),
        stale_artifacts=tuple(tier_b),
    )
    assert "STALE ARTIFACTS" not in sync_txt


# ---------------------------------------------------------------------------
# 3. Read-only replay test against real host run `TB4-R1-4.2-PF-003`
# ---------------------------------------------------------------------------


def test_readonly_replay_tb4_r1_4_2_pf_003(tmp_path: Path) -> None:
    """Strictly read-only replay of real TB4-R1-4.2-PF-003 store (copied into `tmp_path`)."""
    if not PF_003_STORE_PATH.is_file():
        pytest.skip(f"Host run store not present: {PF_003_STORE_PATH}")

    copied_db = tmp_path / "store.sqlite3"
    shutil.copy2(PF_003_STORE_PATH, copied_db)
    ws = tmp_path / "ws"
    ws.mkdir()

    with Store(copied_db) as store:
        # w2: 3 trunk artifacts (`results/{jump,run,walk}.npz`) + 22 private `dev/*` artifacts.
        runner_w2 = ValidationRunner(store, "w2", ws)
        rep_w2 = runner_w2.status()
        arts_w2 = rep_w2.staleness.stale_artifacts
        assert len(arts_w2) == 25
        assert [a.artifact_path for a in arts_w2[:3]] == [
            "results/jump.npz",
            "results/run.npz",
            "results/walk.npz",
        ]
        assert all(a.in_trunk is True and a.scope_rank == 0 and a.tier == "A" for a in arts_w2[:3])
        assert all(a.in_trunk is False and a.in_trunk_dir is False and a.scope_rank == 3 and a.tier == "B" for a in arts_w2[3:])

        txt_w2 = format_status_text(rep_w2, show_all=False)
        assert "stale_artifacts: 3 (+22 local)" in txt_w2
        w2_stale_block = txt_w2.split("STALE ARTIFACTS (3):", 1)[1].split("DRAFTS", 1)[0]
        assert "results/jump.npz@" in w2_stale_block
        assert "results/run.npz@" in w2_stale_block
        assert "results/walk.npz@" in w2_stale_block
        assert "dev/out/jump.npz@" not in w2_stale_block
        assert "+22 unpublished local stale artifact(s) outside trunk dirs (pf status --all)" in w2_stale_block
        assert _count_stale_mentions(txt_w2)[0] == 1

        txt_w2_all = format_status_text(rep_w2, show_all=True)
        head_18 = "\n".join(txt_w2_all.splitlines()[:18])
        assert "STALE ARTIFACTS (25):" in head_18
        assert "results/jump.npz@" in head_18
        assert "results/run.npz@" in head_18
        assert "results/walk.npz@" in head_18
        assert head_18.index("results/walk.npz@") < head_18.index("dev/out/jump.npz@")

        # w3: 3 trunk artifacts (`results/{jump,run,walk}.npz`) + 31 private `scratch/*` artifacts
        # (`results/jump.npz@v16` preserves its `a649` producer across its `--ours` merge parent `@v15`;
        # `scratch/dt05/walk.log` was historical Rule-2 Tier-2 log, excluded by Axis 2).
        runner_w3 = ValidationRunner(store, "w3", ws)
        rep_w3 = runner_w3.status()
        arts_w3 = rep_w3.staleness.stale_artifacts
        assert len(arts_w3) == 34
        assert "scratch/dt05/walk.log" not in {a.artifact_path for a in arts_w3}
        assert [a.artifact_path for a in arts_w3[:3]] == [
            "results/jump.npz",
            "results/run.npz",
            "results/walk.npz",
        ]
        assert all(a.scope_rank == 0 and a.tier == "A" for a in arts_w3[:3])
        assert all(a.scope_rank == 3 and a.tier == "B" for a in arts_w3[3:])

        txt_w3 = format_status_text(rep_w3, show_all=False)
        assert "stale_artifacts: 3 (+31 local)" in txt_w3
        assert "STALE ARTIFACTS (3):" in txt_w3
        assert "+31 unpublished local stale artifact(s) outside trunk dirs (pf status --all)" in txt_w3

        # w1: 0 stale artifacts.
        runner_w1 = ValidationRunner(store, "w1", ws)
        txt_w1 = format_status_text(runner_w1.status(), show_all=False)
        assert "STALE ARTIFACTS: none" in txt_w1
        assert _count_stale_mentions(txt_w1)[0] == 0


# ---------------------------------------------------------------------------
# 4. Real `libfuse3` + `pf-trace` transitive staleness chain regression test
# ---------------------------------------------------------------------------


def test_real_fuse_transitive_staleness_through_private_tier_b_artifact(tmp_path: Path) -> None:
    """Real libfuse3 + pf-trace test: `src.py -> private_dir/tmp.npz (Tier B) -> results/out.npz (Tier A)`."""
    if not DEFAULT_PF_TRACE_HOST_BIN.is_file():
        pytest.skip(f"pf-trace binary not built at {DEFAULT_PF_TRACE_HOST_BIN}")

    store, db_path = _make_store(
        tmp_path,
        {
            "src.py": "FACTOR = 1\n",
            "step1.py": (
                "from pathlib import Path\n"
                "import src\n"
                "Path('private_dir').mkdir(exist_ok=True)\n"
                "Path('private_dir/tmp.npz').write_bytes(b'PK\\x03\\x04\\x00' + f'MID-{src.FACTOR}'.encode() * 128)\n"
            ),
            "step2.py": (
                "from pathlib import Path\n"
                "raw = Path('private_dir/tmp.npz').read_bytes()\n"
                "Path('results/out.npz').write_bytes(b'PK\\x03\\x04\\x00OUT-' + raw[:64])\n"
            ),
            "results/.keep": "",
        },
    )
    store.dispatch("w1", worker_id="w1")
    store.close()

    mp = tmp_path / "mnt"
    mp.mkdir()
    ctl_sock = tmp_path / "mount-ctl.sock"

    with MountedSession(db_path, "w1", mp, control_sock=ctl_sock, allow_other=False), Store(db_path) as store2:
        runner = ValidationRunner(
            store2,
            "w1",
            mp,
            boundary=ctl_sock,
            trace_bin=DEFAULT_PF_TRACE_HOST_BIN,
        )
        cli = PFCliDispatcher(runner)

        # Step 1: produce Tier B intermediate `private_dir/tmp.npz` from `src.py`.
        r1 = runner.run(["python3", "step1.py"])
        assert r1.returncode == 0, r1.stderr

        # Step 2: produce Tier A `results/out.npz` from `private_dir/tmp.npz`.
        r2 = runner.run(["python3", "step2.py"])
        assert r2.returncode == 0, r2.stderr

        # Publish `results/out.npz` to trunk (leaving `private_dir/tmp.npz` unpublished in non-trunk dir).
        pub_res = cli.dispatch(["publish", "results/out.npz", "-m", "publish final artifact"])
        assert pub_res.exit_code == 0
        assert runner.status().is_fresh

        # Mutate `src.py` directly on the live FUSE mount!
        (mp / "src.py").write_text("FACTOR = 2\n", encoding="utf-8")

        rep = StalenessEngine(store2, "w1").analyze()
        assert [a.artifact_path for a in rep.stale_artifacts] == [
            "results/out.npz",
            "private_dir/tmp.npz",
        ]
        out_art, tmp_art = rep.stale_artifacts
        assert out_art.in_trunk is True
        assert out_art.scope_rank == 0
        assert out_art.tier == "A"
        assert out_art.is_transitive is True
        assert out_art.transitive_via == ("private_dir/tmp.npz",)
        assert [d.input_path for d in out_art.root_drifts] == ["src.py"]

        assert tmp_art.in_trunk is False
        assert tmp_art.in_trunk_dir is False
        assert tmp_art.scope_rank == 3
        assert tmp_art.tier == "B"
        assert tmp_art.is_transitive is False

        # Default `pf status` surfaces transitive Tier A `results/out.npz` and folds Tier B `private_dir/tmp.npz`.
        st_default = cli.dispatch(["status"]).stdout
        assert "stale_artifacts: 1 (+1 local)" in st_default
        assert "STALE ARTIFACTS (1):" in st_default
        assert "results/out.npz@v1 (via private_dir/tmp.npz; from src.py@v1, now @~1)" in st_default
        assert "+1 unpublished local stale artifact(s) outside trunk dirs (pf status --all)" in st_default
        assert _count_stale_mentions(st_default)[0] == 1

        # `pf status --all` lists both losslessly with Tier A first.
        st_all = cli.dispatch(["status", "--all"]).stdout
        assert "STALE ARTIFACTS (2):" in st_all
        assert st_all.index("results/out.npz@v1") < st_all.index("private_dir/tmp.npz@~1")


# ---------------------------------------------------------------------------
# 5. `pf_runner/metrics.py:_count_stale_mentions()` contract protection
# ---------------------------------------------------------------------------


def test_metrics_count_stale_mentions_zero_tier_a_and_positive_tier_a() -> None:
    """Verify `_count_stale_mentions()` counts 0 for Tier-B-only collapsed status and >=1 for Tier A."""
    # Exact R7-2 zero-Tier-A collapsed line must count as 0.
    zero_tier_a_line = "STALE ARTIFACTS (0): +64 unpublished local outside trunk dirs (pf status --all)"
    assert _count_stale_mentions(zero_tier_a_line) == (0, 0)

    # Full `pf status` panel with 0 Tier A + 64 Tier B (and 0 stale tests) -> (0, 0).
    full_zero_status = (
        "session: w2 | basis: #19 | head: #19\n"
        "drafts: 64 | stale_artifacts: 0 (+64 local) | stale_tests: 0\n"
        "STALE ARTIFACTS (0): +64 unpublished local outside trunk dirs (pf status --all)\n"
        "DRAFTS: none\n"
    )
    assert _count_stale_mentions(full_zero_status) == (0, 0)

    # Full `pf status` panel with Tier A == 1 (no Tier B) -> (1, 0).
    single_tier_a_status = (
        "session: w2 | basis: #19 | head: #19\n"
        "drafts: 1 | stale_artifacts: 1 | stale_tests: 0\n"
        "STALE ARTIFACTS: results/walk.npz@v1 (from solve.py@v1, now @v2)\n"
    )
    assert _count_stale_mentions(single_tier_a_status) == (1, 0)

    # Full `pf status` panel with Tier A == 3 + 64 Tier B -> (1, 0).
    mixed_tier_a_status = (
        "session: w2 | basis: #19 | head: #19\n"
        "drafts: 64 | stale_artifacts: 3 (+64 local) | stale_tests: 0\n"
        "STALE ARTIFACTS (3):\n"
        "  results/jump.npz@v17 (from submission/gen_run.py@v31, now @v34)\n"
        "  results/run.npz@v1 (from submission/solve.py@v2, now @v7)\n"
        "  results/walk.npz@v12 (from submission/solve.py@v2, now @v7)\n"
        "  +64 unpublished local stale artifact(s) outside trunk dirs (pf status --all)\n"
    )
    assert _count_stale_mentions(mixed_tier_a_status) == (1, 0)

    # `pf publish` / `pf sync` footer with Tier A == 2 + Tier B -> (1, 0).
    mutation_with_tier_a = (
        'published: #20 | changes: 1 | merged: 0 | note: "update solve"\n'
        "CHANGES: submission/solve.py@v8 [modify, source, +1/-1]\n"
        "STALE ARTIFACTS (2):\n"
        "  results/run.npz@v1 (from submission/solve.py@v7, now @v8)\n"
        "  results/walk.npz@v12 (from submission/solve.py@v7, now @v8)\n"
        "  +22 unpublished local stale artifact(s) outside trunk dirs (pf status --all)\n"
    )
    assert _count_stale_mentions(mutation_with_tier_a) == (1, 0)
