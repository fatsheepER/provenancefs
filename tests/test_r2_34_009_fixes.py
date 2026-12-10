"""Regression tests for TB4-R2-3.4-009 fixes:
1. Cross-session StalenessEngine producer disambiguation & same-content merge-parent lineage
   (prevents foreign unpublished draft runs that rewrite byte-identical artifacts from hijacking
   published provenance and emitting backwards `from @v2, now @v1` false staleness).
2. Neutral, non-leaky `[shared] paths` explanation in `build_pf_workspace_prompt()` while
   maintaining strict dual-arm prompt symmetry with `build_git_workspace_prompt()`.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

from pf_core.activity import ActivityRecorder
from pf_core.contracts import PolicySource
from pf_core.observer import CommandObservation
from pf_core.policy import PolicyLayer
from pf_core.publication import publish, sync
from pf_core.staleness import StalenessEngine
from pf_core.store import Store
from pf_core.view import View
from pf_runner.git_runtime import build_git_workspace_prompt
from pf_runner.pf_runtime import build_pf_workspace_prompt


def _make_seed(tmp_path: Path) -> Path:
    seed = tmp_path / "seed"
    (seed / "work").mkdir(parents=True)
    (seed / "output").mkdir(parents=True)
    (seed / "README.md").write_text("# seed\n", encoding="utf-8")
    return seed


def _write_via_view(view: View, relpath: str, payload: bytes, *, mode: int = 0o644) -> None:
    try:
        fh = view.open(relpath, os.O_WRONLY | os.O_TRUNC, pid=100)
    except OSError:
        fh = view.create(relpath, stat.S_IFREG | mode, pid=100)
    view.write(fh, payload, 0, pid=100)
    view.flush(fh, pid=100)
    view.release(fh, pid=100)


def _derived_policy() -> PolicyLayer:
    return PolicyLayer(
        source=PolicySource.HOST_TASK,
        derived_include=("output/mes.sql", "output/erp.sql"),
        origin_label="test_host_policy",
    )


def test_cross_session_unpublished_draft_does_not_hijack_published_merge_artifact(tmp_path: Path) -> None:
    """Exact PF-009 scenario: merge-resolved published artifact keeps its published producer lineage
    even after the authoring peer later re-runs with an unpublished private draft input and writes
    byte-identical output that reuses the published `version_id`."""
    seed = _make_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit", host_task_policy=_derived_policy()) as store:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        rec1 = ActivityRecorder(store, "w1", boundary=v1)
        rec2 = ActivityRecorder(store, "w2", boundary=v2)

        # w1 publishes an initial version of output/mes.sql so w2 will hit a conflict and resolve via --ours.
        s_w1 = rec1.begin_activity("python3 gen_w1.py", ".")
        _write_via_view(v1, "output/mes.sql", b"-- w1 version\nINSERT INTO dq VALUES (1);\n")
        rec1.finish_activity(
            s_w1,
            observation=CommandObservation(write_paths=("output/mes.sql",), exit_code=0),
        )
        assert publish(store, "w1", "w1 initial mes", boundary=v1).state == "published"

        # w2 writes work/emit.py@v1 and an initial conflicting output/mes.sql, hits conflict on sync,
        # then resolves by re-running work/emit.py (s_pub) and publishing (creating a merge-parent node).
        _write_via_view(v2, "work/emit.py", b"def emit(): return 'v1'\n")
        _write_via_view(v2, "output/mes.sql", b"-- w2 mes draft0\n")
        assert sync(store, "w2", boundary=v2).state == "conflict"

        s_pub = rec2.begin_activity("python3 work/emit.py", ".")
        _write_via_view(v2, "output/erp.sql", b"-- w2 erp v1\n")
        _write_via_view(v2, "output/mes.sql", b"-- w2 mes v1\n")
        rec2.finish_activity(
            s_pub,
            observation=CommandObservation(
                read_paths=("work/emit.py",),
                write_paths=("output/erp.sql", "output/mes.sql"),
                exit_code=0,
            ),
        )
        mes_draft_vid = int(v2.node("output/mes.sql")["id"])

        assert sync(store, "w2", boundary=v2).state == "synced"
        pub_w2 = publish(store, "w2", "w2 publish coherent sql", boundary=v2)
        assert pub_w2.state == "published"
        mes_pub_vid = int(v2.node("output/mes.sql")["id"])
        assert mes_pub_vid != mes_draft_vid
        merge_parents = [
            int(r["parent"])
            for r in store.db.execute(
                "SELECT parent FROM pf_merge_parents WHERE version = ?",
                (mes_pub_vid,),
            ).fetchall()
        ]
        assert mes_draft_vid in merge_parents

        # w2 now privately edits work/emit.py -> @v2 (UNPUBLISHED) and re-runs emit.py:
        # erp.sql changes, while mes.sql is rewritten byte-identically (reusing mes_pub_vid).
        _write_via_view(v2, "work/emit.py", b"def emit(): return 'v2-erp-only'\n")
        s_priv = rec2.begin_activity("python3 work/emit.py", ".")
        _write_via_view(v2, "output/erp.sql", b"-- w2 erp v2\n")
        _write_via_view(v2, "output/mes.sql", b"-- w2 mes v1\n")
        rec2.finish_activity(
            s_priv,
            observation=CommandObservation(
                read_paths=("work/emit.py",),
                write_paths=("output/erp.sql", "output/mes.sql"),
                exit_code=0,
            ),
        )
        assert int(v2.node("output/mes.sql")["id"]) == mes_pub_vid

        # w1 syncs trunk (gets work/emit.py@v1 and output/mes.sql at mes_pub_vid).
        assert sync(store, "w1", boundary=v1).state == "synced"

        # w1 MUST see output/mes.sql as fresh (backed by published s_pub), NEVER leaking w2's private @v2!
        eng1 = StalenessEngine(store, "w1")
        rep1 = eng1.analyze()
        assert rep1.stale_artifacts == ()
        assert eng1.live_artifact_upstream_reads(["output/mes.sql"]).get("output/mes.sql") == ("work/emit.py",)

        # w2 MUST also stay fresh against its own private draft work/emit.py@v2.
        eng2 = StalenessEngine(store, "w2")
        assert eng2.analyze().stale_artifacts == ()

        # If w1 now edits work/emit.py locally, both output/erp.sql and output/mes.sql MUST become
        # stale referencing the published @v1 (from s_pub), NOT w2's unpublished @v2 (from s_priv).
        _write_via_view(v1, "work/emit.py", b"def emit(): return 'w1-edit'\n")
        rep1_after = eng1.analyze()
        assert [a.artifact_path for a in rep1_after.stale_artifacts] == ["output/erp.sql", "output/mes.sql"]
        for stale_art in rep1_after.stale_artifacts:
            assert stale_art.producer_act_id == s_pub.act_id
            assert len(stale_art.direct_drifts) == 1
            assert stale_art.direct_drifts[0].built_from_version == 1


def test_cross_session_direct_reuse_and_future_pub_do_not_cause_backwards_staleness(tmp_path: Path) -> None:
    """Direct same-version_id reuse by a foreign unpublished draft OR a later publication must not
    cause backwards staleness for a peer still on the earlier valid publication."""
    seed = _make_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit", host_task_policy=_derived_policy()) as store:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        rec2 = ActivityRecorder(store, "w2", boundary=v2)

        # w2 builds and publishes pub #2 cleanly (no merge node).
        _write_via_view(v2, "work/emit.py", b"X = 1\n")
        s1 = rec2.begin_activity("python3 work/emit.py", ".")
        _write_via_view(v2, "output/mes.sql", b"-- stable output\n")
        rec2.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("work/emit.py",),
                write_paths=("output/mes.sql",),
                exit_code=0,
            ),
        )
        assert publish(store, "w2", "pub 2", boundary=v2).state == "published"

        # w1 syncs to pub #2.
        assert sync(store, "w1", boundary=v1).state == "synced"

        # w2 edits work/emit.py -> @v2 (unpublished) and re-runs producing byte-identical output/mes.sql.
        _write_via_view(v2, "work/emit.py", b"X = 2\n")
        s2 = rec2.begin_activity("python3 work/emit.py", ".")
        _write_via_view(v2, "output/mes.sql", b"-- stable output\n")
        rec2.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("work/emit.py",),
                write_paths=("output/mes.sql",),
                exit_code=0,
            ),
        )

        # w1 at pub #2 stays fresh (unpublished draft s2 does not hijack).
        eng1 = StalenessEngine(store, "w1")
        assert eng1.analyze().stale_artifacts == ()

        # Even after w2 publishes pub #3 (work/emit.py@v2 + same output/mes.sql),
        # unsynced w1 still at pub #2 remains fresh against pub #2's producer s1.
        assert publish(store, "w2", "pub 3", boundary=v2).state == "published"
        assert eng1.analyze().stale_artifacts == ()

        # Once w1 syncs to pub #3, w1 also stays fresh against pub #3's producer s2.
        assert sync(store, "w1", boundary=v1).state == "synced"
        assert eng1.analyze().stale_artifacts == ()


def test_sole_foreign_unpublished_producer_still_reports_real_staleness(tmp_path: Path) -> None:
    """When a peer publishes a brand-new artifact without publishing its edited source input,
    the sole producer is still selected so real cross-session staleness is never masked."""
    seed = _make_seed(tmp_path)
    db_path = tmp_path / "state" / "store.sqlite3"
    with Store.initialize(db_path, seed, origin="unit", host_task_policy=_derived_policy()) as store:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        rec2 = ActivityRecorder(store, "w2", boundary=v2)

        _write_via_view(v2, "work/emit.py", b"X = 1\n")
        assert publish(store, "w2", "seed emit.py", boundary=v2).state == "published"
        assert sync(store, "w1", boundary=v1).state == "synced"

        # w2 edits work/emit.py -> @v2, generates brand-new output/mes.sql, and ONLY publishes output/mes.sql.
        _write_via_view(v2, "work/emit.py", b"X = 2\n")
        s_only = rec2.begin_activity("python3 work/emit.py", ".")
        _write_via_view(v2, "output/mes.sql", b"-- generated from v2 only\n")
        rec2.finish_activity(
            s_only,
            observation=CommandObservation(
                read_paths=("work/emit.py",),
                write_paths=("output/mes.sql",),
                exit_code=0,
            ),
        )
        assert publish(store, "w2", "publish artifact only", ["output/mes.sql"], boundary=v2).state == "published"
        assert sync(store, "w1", boundary=v1).state == "synced"

        rep1 = StalenessEngine(store, "w1").analyze()
        assert [a.artifact_path for a in rep1.stale_artifacts] == ["output/mes.sql"]
        assert rep1.stale_artifacts[0].producer_act_id == s_only.act_id


def test_shared_prompt_explains_semantics_neutrally_without_task_leakage() -> None:
    """PF prompt clearly explains `[shared] paths` (live-shared across workers on publish, no merge)
    without hinting at task-specific artifacts or breaking dual-arm symmetry."""
    pf_prompt = build_pf_workspace_prompt()
    git_prompt = build_git_workspace_prompt()

    assert "`[shared] paths` (live-shared across workers on publish, no merge)" in pf_prompt
    assert "`git checkout --theirs/--ours <paths>` (conflicts)" in git_prompt

    # Structural and length symmetry.
    assert len(pf_prompt.splitlines()) == len(git_prompt.splitlines()) == 4
    assert pf_prompt.count("\n- ") == git_prompt.count("\n- ") == 3
    delta = abs(len(pf_prompt) - len(git_prompt))
    assert delta < 60, f"Prompt delta {delta} >= 60 (pf={len(pf_prompt)}, git={len(git_prompt)})"

    # Strictly zero task-specific or answer-leaking hints.
    lowered = pf_prompt.lower()
    for leaky in ("audit", "sqlite", "database", ".db", "dbgw", "append", "high-churn", "output/", "data/", "wal"):
        assert leaky not in lowered, f"leaky hint {leaky!r} found in PF prompt"
