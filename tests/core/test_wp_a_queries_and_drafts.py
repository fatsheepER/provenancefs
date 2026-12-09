"""Unit tests for Stage 1 Wave 2 WP-A (`pf_core/queries.py` & `pf_core/cli_format.py`).

Covers:
1. `peer_overlapping_updates()` filtering out private Tier B artifacts (`tier_a_only=True`)
   while surfacing Tier 1 explicit `[derived]` upstream updates in `PEER UPDATES`.
2. P1: Passive `peer_update` Priority 6 for Tier 1 `[derived]` deliverables (no `v.tier = 2`
   exclusion), zero Tier B leakage, and deterministic `(scope_rank, path)` selection.
3. P2: `draft_symbol_evolution()` `is_explicit_derived` + root-level `in_trunk_dir`, `_draft_sort_key`
   4-bucket scope prioritization, and `[source, derived, ...]` tag without duplicating on Tier 2.
4. Hidden Defect #2 (formatter half): `_format_conflict_block()` rendering `ours_producer` /
   `peer_producer` freshness comparisons regardless of conflict `kind`.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

from pf_core.activity import ActivityRecorder
from pf_core.cli import PFCliDispatcher
from pf_core.cli_format import (
    _format_conflict_block,
    format_publish_text,
    format_status_text,
    format_sync_text,
)
from pf_core.contracts import PassiveNoticeKind, Tier
from pf_core.observer import CommandObservation
from pf_core.policy import PolicySource, parse_pf_toml
from pf_core.publication import PublishResult, SyncResult, publish, sync
from pf_core.queries import FileQueries
from pf_core.staleness import StalenessReport
from pf_core.store import Store
from pf_core.validation import DraftEntry, StatusReport, ValidationRunner
from pf_core.view import View


def _make_store(
    tmp_path: Path,
    files: dict[str, str | bytes],
    *,
    host_toml: str | None = None,
) -> tuple[Store, Path]:
    seed = tmp_path / "seed"
    seed.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        dst = seed / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            dst.write_bytes(content)
        else:
            dst.write_text(content, encoding="utf-8")
    host_layer = (
        parse_pf_toml(host_toml, source=PolicySource.HOST_TASK, origin_label="host_task")
        if host_toml is not None
        else None
    )
    db_path = tmp_path / "pf-state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="test:wp-a-queries-drafts", host_task_policy=host_layer)
    return store, db_path


def _write_via_view(view: View, relpath: str, content: str | bytes, *, mode: int = 0o644) -> None:
    raw = content.encode("utf-8") if isinstance(content, str) else content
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
    view.release(fh, pid)


# ---------------------------------------------------------------------------
# 1. `PEER UPDATES`: tier_a_only filtering in `peer_overlapping_updates()`
# ---------------------------------------------------------------------------


def test_peer_overlapping_updates_excludes_tier_b_and_includes_tier1_explicit_derived(
    tmp_path: Path,
) -> None:
    host_toml = """
[derived]
include = ["archive-clone"]
"""
    store, _ = _make_store(
        tmp_path,
        {
            "src/repair.py": "def repair():\n    return 1\n",
            "src/priv_only.py": "PRIV = 1\n",
        },
        host_toml=host_toml,
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")

        # w1 builds Tier 1 explicit [derived] `archive-clone` from `src/repair.py` and publishes it.
        rec1 = ActivityRecorder(store, "w1", boundary=v1)
        s1 = rec1.begin_activity("python3 gen_archive.py", ".")
        _write_via_view(v1, "archive-clone", "#!/bin/sh\necho v1\n", mode=0o755)
        rec1.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("src/repair.py",),
                write_paths=("archive-clone",),
                exit_code=0,
            ),
        )
        assert publish(store, "w1", "publish archive-clone", ["archive-clone"]).state == "published"

        # w2 syncs to get `archive-clone` without touching `src/repair.py` directly.
        assert sync(store, "w2").state == "synced"

        # w2 builds a private Tier B artifact `work/priv.npz` reading `src/priv_only.py` (never published).
        # Clear `pf_activity_reads` or pass explicit `touched_paths=set()` to isolate `artifact_upstream` matching.
        rec2 = ActivityRecorder(store, "w2", boundary=v2)
        s2 = rec2.begin_activity("python3 gen_priv.py", ".")
        _write_via_view(v2, "work/priv.npz", b"PK\x03\x04\x00priv")
        rec2.finish_activity(
            s2,
            observation=CommandObservation(
                read_paths=("src/priv_only.py",),
                write_paths=("work/priv.npz",),
                exit_code=0,
            ),
        )

        # w1 publishes updates to both `src/repair.py` and `src/priv_only.py`.
        _write_via_view(v1, "src/repair.py", "def repair():\n    return 2\n")
        _write_via_view(v1, "src/priv_only.py", "PRIV = 2\n")
        assert publish(store, "w1", "update repair and priv_only", ["src/repair.py", "src/priv_only.py"]).state == "published"

        q2 = FileQueries(store, "w2")
        # With touched_paths=set(), ONLY Tier A derived `archive-clone` pulls `src/repair.py` in;
        # private Tier B `work/priv.npz` must NOT pull `src/priv_only.py` in.
        overlaps, other_cnt = q2.peer_overlapping_updates(touched_paths=set())
        assert [p.path for p in overlaps] == ["src/repair.py"]
        assert overlaps[0].matched_by == "artifact_upstream"
        assert other_cnt == 1
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 2. P1: Passive `peer_update` Priority 6 (Tier 1 derived + scope selection)
# ---------------------------------------------------------------------------


def test_p1_passive_priority6_tier1_derived_no_tier_b_leak_and_scope_ranking(
    tmp_path: Path,
) -> None:
    host_toml = """
[derived]
include = ["archive-clone", "b_explicit"]
"""
    store, _ = _make_store(
        tmp_path,
        {
            "src/repair.py": "V = 1\n",
            "src/other.py": "O = 1\n",
            "src/root_only.py": "R = 1\n",
            "src/priv_only.py": "P = 1\n",
            "trunk_art.bin": b"\x00SEED",
        },
        host_toml=host_toml,
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        q2 = FileQueries(store, "w2")

        # w2 builds:
        # - `trunk_art.bin` (Tier 2 on trunk -> rank 0) reading `src/other.py`
        # - `archive-clone` (Tier 1 explicit [derived] -> rank 1) reading `src/repair.py`
        # - `b_explicit` (Tier 1 explicit [derived] -> rank 1, path > archive-clone) reading `src/repair.py`
        # - `root_out.npz` (Tier 2 root builtin -> rank 2) reading `src/repair.py` and `src/root_only.py`
        # - `work/priv.npz` (Tier B private subdir -> rank 3) reading `src/repair.py` and `src/priv_only.py`
        rec2 = ActivityRecorder(store, "w2", boundary=v2)

        s_trunk = rec2.begin_activity("build trunk_art", ".")
        _write_via_view(v2, "trunk_art.bin", b"\x00TRUNK2")
        rec2.finish_activity(
            s_trunk,
            observation=CommandObservation(
                read_paths=("src/other.py",),
                write_paths=("trunk_art.bin",),
                exit_code=0,
            ),
        )

        s_tier1 = rec2.begin_activity("build archive-clone and b_explicit", ".")
        _write_via_view(v2, "archive-clone", "#!/bin/sh\necho archive\n", mode=0o755)
        _write_via_view(v2, "b_explicit", "#!/bin/sh\necho b\n", mode=0o755)
        rec2.finish_activity(
            s_tier1,
            observation=CommandObservation(
                read_paths=("src/repair.py",),
                write_paths=("archive-clone", "b_explicit"),
                exit_code=0,
            ),
        )

        s_root = rec2.begin_activity("build root_out.npz", ".")
        _write_via_view(v2, "root_out.npz", b"PK\x03\x04\x00root")
        rec2.finish_activity(
            s_root,
            observation=CommandObservation(
                read_paths=("src/repair.py", "src/root_only.py"),
                write_paths=("root_out.npz",),
                exit_code=0,
            ),
        )

        s_priv = rec2.begin_activity("build work/priv.npz", ".")
        _write_via_view(v2, "work/priv.npz", b"PK\x03\x04\x00priv")
        rec2.finish_activity(
            s_priv,
            observation=CommandObservation(
                read_paths=("src/repair.py", "src/priv_only.py"),
                write_paths=("work/priv.npz",),
                exit_code=0,
            ),
        )

        # Verify `archive-clone` is stored as Tier 1 (`Tier.SOURCE`).
        assert store.versions_for_path("archive-clone")[-1]["tier"] == int(Tier.SOURCE)

        # w1 updates all upstream files and publishes.
        _write_via_view(v1, "src/repair.py", "V = 2\n")
        _write_via_view(v1, "src/other.py", "O = 2\n")
        _write_via_view(v1, "src/root_only.py", "R = 2\n")
        _write_via_view(v1, "src/priv_only.py", "P = 2\n")
        pub = publish(
            store,
            "w1",
            "update upstreams",
            ["src/repair.py", "src/other.py", "src/root_only.py", "src/priv_only.py"],
        )
        assert pub.state == "published"

        # 1) Touching ONLY private Tier B `work/priv.npz` must NOT leak any Priority 6 notice!
        assert q2.on_file_touch("work/priv.npz", op="read").is_empty
        assert q2.passive_context_for_paths(["work/priv.npz"]).is_empty

        # 2) Batch passing reverse scope order `["work/priv.npz", "root_out.npz", "b_explicit", "archive-clone", "trunk_art.bin"]`:
        #    - `work/priv.npz` / `src/priv_only.py` never leak.
        #    - `src/other.py` (rank 0 `trunk_art.bin`) comes before rank 1 and rank 2.
        #    - `src/repair.py` attributes `upstream of archive-clone` (rank 1, tie-broken `< b_explicit`, beating rank 2 `root_out.npz`).
        res_batch = q2.passive_context_for_paths(
            ["work/priv.npz", "root_out.npz", "b_explicit", "archive-clone", "trunk_art.bin"],
            max_lines=10,
            max_chars=2000,
        )
        lines = [n.line for n in res_batch.notices]
        assert len(lines) == 3
        assert "src/other.py@v2" in lines[0] and "upstream of trunk_art.bin" in lines[0]
        assert "src/repair.py@v2" in lines[1] and "upstream of archive-clone" in lines[1]
        assert "src/root_only.py@v2" in lines[2] and "upstream of root_out.npz" in lines[2]
        assert "priv_only.py" not in res_batch.text
        assert "work/priv.npz" not in res_batch.text

        # 3) Single-path `on_file_touch("archive-clone")` also works for Tier 1 [derived] (after resetting deliveries via new session).
        #    Note: `w2` also has an unpublished draft of `archive-clone`, so `w3` sees Priority 2 (`in-flight`)
        #    followed by Priority 6 (`upstream of archive-clone`)!
        store.dispatch("w3", worker_id="w3", publication=1)
        v3 = View(store, "w3")
        q3 = FileQueries(store, "w3")
        rec3 = ActivityRecorder(store, "w3", boundary=v3)
        s3 = rec3.begin_activity("build archive-clone", ".")
        _write_via_view(v3, "archive-clone", "#!/bin/sh\necho w3\n", mode=0o755)
        rec3.finish_activity(
            s3,
            observation=CommandObservation(
                read_paths=("src/repair.py",),
                write_paths=("archive-clone",),
                exit_code=0,
            ),
        )
        ctx_single = q3.on_file_touch("archive-clone", op="read")
        p6_notices = [n for n in ctx_single.notices if n.kind == PassiveNoticeKind.PEER_UPDATE]
        assert len(p6_notices) == 1
        assert "src/repair.py@v2" in p6_notices[0].line
        assert "upstream of archive-clone" in p6_notices[0].line
        assert p6_notices[0].metadata["artifact_path"] == "archive-clone"
        # Repeat touch deduplicated.
        assert q3.on_file_touch("archive-clone", op="read").is_empty

        # 4) `passive_context_for_activity` covering Tier 1 [derived] + Tier B exclusion.
        store.dispatch("w4", worker_id="w4", publication=1)
        v4 = View(store, "w4")
        q4 = FileQueries(store, "w4")
        rec4 = ActivityRecorder(store, "w4", boundary=v4)
        s4_build_explicit = rec4.begin_activity("build b_explicit", ".")
        _write_via_view(v4, "b_explicit", "#!/bin/sh\necho w4\n", mode=0o755)
        rec4.finish_activity(
            s4_build_explicit,
            observation=CommandObservation(
                read_paths=("src/repair.py",),
                write_paths=("b_explicit",),
                exit_code=0,
            ),
        )
        s4_build_priv = rec4.begin_activity("build work/priv.npz", ".")
        _write_via_view(v4, "work/priv.npz", b"PK\x03\x04\x00priv4")
        rec4.finish_activity(
            s4_build_priv,
            observation=CommandObservation(
                read_paths=("src/priv_only.py",),
                write_paths=("work/priv.npz",),
                exit_code=0,
            ),
        )
        s4_run = rec4.begin_activity("cat b_explicit work/priv.npz", ".")
        rec4.finish_activity(
            s4_run,
            observation=CommandObservation(
                read_paths=("b_explicit", "work/priv.npz"),
                exit_code=0,
            ),
        )
        ctx_act = q4.passive_context_for_activity(s4_run.act_id)
        p6_act = [n for n in ctx_act.notices if n.kind == PassiveNoticeKind.PEER_UPDATE]
        assert len(p6_act) == 1
        assert "src/repair.py@v2" in p6_act[0].line
        assert "upstream of b_explicit" in p6_act[0].line
        assert "priv_only.py" not in ctx_act.text
        assert "work/priv.npz" not in ctx_act.text

        # 5) Plain non-derived Tier 1 file touch does not trigger Priority 6.
        _write_via_view(v3, "plain.py", "X = 1\n")
        assert q3.on_file_touch("plain.py", op="read").is_empty
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 3. P2: `DRAFTS` scope sorting, root handling, and `derived` tag
# ---------------------------------------------------------------------------


def test_p2_draft_symbol_evolution_scope_sorting_and_derived_tag(tmp_path: Path) -> None:
    host_toml = """
[derived]
include = ["archive-clone", "output/report.sql", "work/model.bin", "!negated.txt"]
"""
    store, _ = _make_store(
        tmp_path,
        {
            "src/existing.py": "def f():\n    return 1\n",
            "z_trunk.py": "Z = 1\n",
            "negated.txt": "base\n",
        },
        host_toml=host_toml,
    )
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")
        q1 = FileQueries(store, "w1")

        # Bucket 0: modifies existing trunk file `z_trunk.py` (even though path starts with `z_`).
        _write_via_view(v1, "z_trunk.py", "Z = 2\n")
        # Bucket 1: Tier 1 explicit [derived] at root (`archive-clone`) and in unpublished subdir (`output/report.sql`).
        _write_via_view(v1, "archive-clone", "#!/bin/sh\necho clone\n", mode=0o755)
        _write_via_view(v1, "output/report.sql", "SELECT 1;\n")
        # Bucket 1: Tier 2 explicit [derived] in unpublished subdir (`work/model.bin`).
        _write_via_view(v1, "work/model.bin", b"\x00MODEL" * 64)
        # Bucket 2: new file in existing trunk dir (`src/new_helper.py`) and root-level non-derived (`a_root_note.md`).
        _write_via_view(v1, "src/new_helper.py", "def helper():\n    return 1\n")
        _write_via_view(v1, "a_root_note.md", "# root note\n")
        # Bucket 3: private unpublished subdir (both Tier 1 and non-explicit Tier 2 `work/aaa_private.bin`).
        _write_via_view(v1, "work/aaa_private.bin", b"\x00PRIV" * 64)
        for idx in range(1, 5):
            _write_via_view(v1, f"work/priv_{idx:02d}.py", f"P = {idx}\n")

        evo = q1.draft_symbol_evolution()
        assert evo["z_trunk.py"]["in_trunk_dir"] is True
        assert evo["z_trunk.py"]["is_explicit_derived"] is False
        assert evo["archive-clone"]["in_trunk_dir"] is True
        assert evo["archive-clone"]["is_explicit_derived"] is True
        assert evo["output/report.sql"]["in_trunk_dir"] is False
        assert evo["output/report.sql"]["is_explicit_derived"] is True
        assert evo["work/model.bin"]["in_trunk_dir"] is False
        assert evo["work/model.bin"]["is_explicit_derived"] is True
        assert evo["src/new_helper.py"]["in_trunk_dir"] is True
        assert evo["src/new_helper.py"]["is_explicit_derived"] is False
        assert evo["a_root_note.md"]["in_trunk_dir"] is True
        assert evo["a_root_note.md"]["is_explicit_derived"] is False
        assert evo["work/aaa_private.bin"]["in_trunk_dir"] is False
        assert evo["work/aaa_private.bin"]["is_explicit_derived"] is False

        ws = tmp_path / "ws-w1"
        ws.mkdir()
        runner = ValidationRunner(store, "w1", ws, boundary=v1)
        rep = runner.status()
        txt = format_status_text(rep, show_all=False)

        drafts_block = txt.split("DRAFTS (11):", 1)[1].split("help:", 1)[0]
        # Verify exact priority bucket ordering in top 8:
        # 0: z_trunk.py
        # 1: archive-clone, output/report.sql, work/model.bin (sorted alphabetically)
        # 2: a_root_note.md, src/new_helper.py (sorted alphabetically)
        # 3: work/aaa_private.bin, work/priv_01.py (private Tier 2 binary no longer jumps into bucket 1!)
        expected_order = [
            "z_trunk.py@v2",
            "archive-clone@v1",
            "output/report.sql@v1",
            "work/model.bin@v1",
            "a_root_note.md@v1",
            "src/new_helper.py@v1",
            "work/aaa_private.bin@v1",
            "work/priv_01.py@v1",
        ]
        positions = [drafts_block.index(item) for item in expected_order]
        assert positions == sorted(positions), f"unexpected DRAFTS order:\n{drafts_block}"
        assert "work/priv_02.py@v1" not in drafts_block
        assert "... (+3 more; run `pf status --all`)" in drafts_block

        # Verify `derived` tag on Tier 1 explicit derived, and NO duplicate `derived` on Tier 2 artifact.
        assert "archive-clone@v1 [source, derived, +2/-0]" in drafts_block
        assert "output/report.sql@v1 [source, derived, +1/-0]" in drafts_block
        assert "work/model.bin@v1 [artifact, tier2 (" in drafts_block
        assert "work/model.bin@v1 [artifact, derived" not in drafts_block
        assert "src/new_helper.py@v1 [source, +2/-0" in drafts_block

        # Verify `negated.txt` negated via `!negated.txt` and deleted files never get `is_explicit_derived=True`.
        v1.unlink("negated.txt", os.getpid())
        evo_after = q1.draft_symbol_evolution()
        assert evo_after["negated.txt"]["is_explicit_derived"] is False
        assert evo_after["negated.txt"]["in_trunk_dir"] is True

        # Verify JSON output exposes `is_explicit_derived`.
        disp = PFCliDispatcher(runner)
        jdata = json.loads(disp.dispatch(["status", "--json"]).stdout)
        by_path = {d["path"]: d for d in jdata["drafts"]}
        assert by_path["archive-clone"]["is_explicit_derived"] is True
        assert by_path["output/report.sql"]["is_explicit_derived"] is True
        assert by_path["work/aaa_private.bin"]["is_explicit_derived"] is False
        assert by_path["negated.txt"]["is_explicit_derived"] is False
    finally:
        store.close()


def test_p2_draft_sort_key_root_fallback_without_in_trunk_dir_field() -> None:
    report = StatusReport(
        session_id="w1",
        basis=1,
        trunk_head=1,
        drafts=(
            DraftEntry("work/a_priv.py", 1, Tier.SOURCE, stat.S_IFREG | 0o644, 10, None),
            DraftEntry("root_file.py", 1, Tier.SOURCE, stat.S_IFREG | 0o644, 10, None),
            DraftEntry("output/report.sql", 1, Tier.SOURCE, stat.S_IFREG | 0o644, 20, None),
            DraftEntry("z_existing.py", 2, Tier.SOURCE, stat.S_IFREG | 0o644, 30, 1),
        ),
        staleness=StalenessReport(session_id="w1", stale_artifacts=()),
        draft_evolution={
            "output/report.sql": {"changed_lines": "+3/-0", "symbols": [], "in_trunk_dir": False, "is_explicit_derived": True},
            "root_file.py": {"changed_lines": "+1/-0", "symbols": []},  # omits `in_trunk_dir`
            "work/a_priv.py": {"changed_lines": "+1/-0", "symbols": [], "in_trunk_dir": False},
            "z_existing.py": {"changed_lines": "+1/-1", "symbols": [], "in_trunk_dir": True},
        },
    )
    txt = format_status_text(report, show_all=False)
    drafts_block = txt.split("DRAFTS (4):", 1)[1]
    order = ["z_existing.py@v2", "output/report.sql@v1", "root_file.py@v1", "work/a_priv.py@v1"]
    positions = [drafts_block.index(item) for item in order]
    assert positions == sorted(positions), drafts_block
    assert "output/report.sql@v1 [source, derived, +3/-0]" in drafts_block


# ---------------------------------------------------------------------------
# 4. Hidden Defect #2 (formatter half): conflict freshness rendering
# ---------------------------------------------------------------------------


def test_conflict_freshness_renders_for_non_artifact_kind_with_producers() -> None:
    conflict = {
        "kind": "text",
        "path": "archive-clone",
        "base": "archive-clone@v1",
        "draft": "archive-clone@v2",
        "public": "archive-clone@v3",
        "peer": {
            "author_label": "w1",
            "publication": 2,
            "reason": "rebuild archive-clone",
            "verification": {"status": "passed", "act_id": "a2", "cmd": "bash test.sh", "exit_code": 0},
        },
        "ours_producer": {
            "version": "archive-clone@v2",
            "size": 128,
            "sha256_short": "1111aaaa",
            "cmd": "python3 build_clone.py",
            "exit_code": 0,
            "timestamp": "2026-12-09T10:00:00Z",
            "verification": {"status": "unverified"},
            "freshness": {
                "status": "stale",
                "trunk_head": 2,
                "total_inputs": 1,
                "source": "pf_artifact_inputs",
                "stale_inputs": [{"built_version": "src/repair.py@v1", "trunk_version": "src/repair.py@v2"}],
            },
        },
        "peer_producer": {
            "version": "archive-clone@v3",
            "size": 140,
            "sha256_short": "2222bbbb",
            "cmd": "python3 build_clone.py --clean",
            "exit_code": 0,
            "timestamp": "2026-12-09T10:01:00Z",
            "verification": {"status": "passed", "act_id": "a2", "cmd": "bash test.sh", "exit_code": 0},
            "freshness": {
                "status": "fresh",
                "trunk_head": 2,
                "total_inputs": 1,
                "source": "pf_artifact_inputs",
                "fresh_inputs": ["src/repair.py@v2"],
            },
        },
        "diff": ["<<<<<<< ours", "v2", "=======", "v3", ">>>>>>> peer"],
        "next": "Resolve archive-clone and re-run `pf publish`",
    }

    lines = _format_conflict_block(conflict)
    rendered = "\n".join(lines)
    assert "CONFLICT (text): archive-clone" in rendered
    assert "ours producer: archive-clone@v2 (128B, sha256=1111aaaa)" in rendered
    assert "ours freshness: stale vs trunk #2 (1/1 input(s) behind trunk: src/repair.py@v1 -> src/repair.py@v2)" in rendered
    assert "peer producer: archive-clone@v3 (140B, sha256=2222bbbb)" in rendered
    assert "peer freshness: fresh vs trunk #2 (1/1 input(s) match trunk: src/repair.py@v2)" in rendered
    assert "conflict slice:" in rendered

    # Also verify through format_sync_text & format_publish_text.
    sync_txt = format_sync_text(SyncResult(state="conflict", session_id="w2", from_basis=1, head=2, conflicts=(conflict,)))
    assert "ours freshness: stale vs trunk #2" in sync_txt
    assert "peer freshness: fresh vs trunk #2" in sync_txt

    pub_txt = format_publish_text(
        PublishResult(state="conflict", session_id="w2", reason="publish", from_basis=1, head=2, conflicts=(conflict,))
    )
    assert "ours freshness: stale vs trunk #2" in pub_txt
    assert "peer freshness: fresh vs trunk #2" in pub_txt

    # Single-sided peer_producer renders only peer block without bogus ours absent line.
    peer_only_conflict = {
        "kind": "text",
        "path": "output/report.sql",
        "base": "absent",
        "draft": "output/report.sql@v1",
        "public": "output/report.sql@v2",
        "peer": {"author_label": "w1", "publication": 2},
        "peer_producer": conflict["peer_producer"],
    }
    peer_only_rendered = "\n".join(_format_conflict_block(peer_only_conflict))
    assert "ours producer:" not in peer_only_rendered
    assert "peer producer: archive-clone@v3" in peer_only_rendered
    assert "peer freshness: fresh vs trunk #2" in peer_only_rendered

    # Plain text conflict without producers omits producer/freshness lines cleanly.
    plain_text_conflict = {
        "kind": "text",
        "path": "src/main.py",
        "base": "src/main.py@v1",
        "draft": "src/main.py@v2",
        "public": "src/main.py@v3",
        "peer": {"author_label": "w1", "publication": 2, "reason": "edit"},
        "diff": ["@@ -1 +1 @@"],
    }
    plain_rendered = "\n".join(_format_conflict_block(plain_text_conflict))
    assert "ours producer:" not in plain_rendered
    assert "peer producer:" not in plain_rendered
    assert "ours freshness:" not in plain_rendered
