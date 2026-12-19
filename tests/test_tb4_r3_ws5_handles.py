"""Comprehensive WS-5 tests: cross-session `pf show aN` isolation, split `@vN`/`@~N` handle namespace,
real `libfuse3` mount verification, and real legacy `TB4-R3-3.6` store compatibility.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import stat
from pathlib import Path

import pytest

from pf_core.activity import ActivityFileRef, ActivityRecorder
from pf_core.cli import PFCliDispatcher
from pf_core.cli_format import format_display_handle
from pf_core.contracts import (
    HANDLE_NUMBERING_MODE_LEGACY,
    HANDLE_NUMBERING_MODE_META_KEY,
    HANDLE_NUMBERING_MODE_SPLIT_V1,
    STORE_REQUIRED_TABLES,
    PassiveNoticeKind,
    StaleArtifactRecord,
    Tier,
    VersionedPathRef,
    format_version_handle,
    format_version_tag,
)
from pf_core.dead_ends import discard, get_dead_end
from pf_core.mount import MountedSession
from pf_core.observer import CommandObservation
from pf_core.publication import publish
from pf_core.queries import FileQueries, _extract_path_diff_block, parse_file_ref
from pf_core.reconcile import VersionSnapshot
from pf_core.staleness import (
    DependentArtifact,
    InputDrift,
    LiveFileNode,
    StaleArtifactDetail,
    StalenessEngine,
)
from pf_core.store import Store
from pf_core.validation import DraftEntry, ValidationRunner
from pf_core.view import View
from pf_runner.contracts import Arm
from pf_runner.level1_prompts import build_level1_workspace_reference

pytestmark = pytest.mark.real_stack

LEGACY_3_6_STORE_DIR = Path("/home/feiyang/codes/provenancefs/runs/TB4-R3-3.6-swd-n3-PF-001/pf-state")


def _has_fuse() -> bool:
    return Path("/dev/fuse").exists() and shutil.which("fusermount3") is not None


def _make_store(tmp_path: Path, files: dict[str, str | bytes]) -> tuple[Store, Path]:
    seed = tmp_path / "seed"
    seed.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        target = seed / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_text(content, encoding="utf-8")
    db_path = tmp_path / "pf-state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="ws5-test")
    return store, db_path


def _write_via_view(view: View, relpath: str, content: str | bytes, *, mode: int = 0o644) -> None:
    data = content.encode("utf-8") if isinstance(content, str) else content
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
    try:
        if data:
            view.write(fh, data, 0, pid)
    finally:
        view.release(fh, pid)


# ---------------------------------------------------------------------------
# 1. Unified formatting, parsing, dataclasses & Level 1 prompt parity
# ---------------------------------------------------------------------------


def test_unified_handle_helpers_dataclasses_and_level1_prompt() -> None:
    assert format_version_tag(3) == "@v3"
    assert format_version_tag(3, is_draft=True) == "@~3"
    assert format_version_handle("src/app.py", 2) == "src/app.py@v2"
    assert format_version_handle("src/app.py", 2, is_draft=True) == "src/app.py@~2"

    assert parse_file_ref("src/app.py") == ("src/app.py", None, False)
    assert parse_file_ref("src/app.py@v4") == ("src/app.py", 4, False)
    assert parse_file_ref("src/app.py@~7") == ("src/app.py", 7, True)

    # All ref dataclasses honor `is_draft: bool = False`.
    assert VersionedPathRef("a.py", 2, Tier.SOURCE).handle == "a.py@v2"
    assert VersionedPathRef("a.py", 2, Tier.SOURCE, is_draft=True).handle == "a.py@~2"

    rec_trunk = StaleArtifactRecord("out.bin", 1, "a1", "a.py", 1, 2)
    assert rec_trunk.format_compact() == "out.bin@v1 (from a.py@v1, now @v2)"
    rec_draft = StaleArtifactRecord(
        "out.bin", 1, "a1", "a.py", 2, 3, is_draft=True, built_from_is_draft=True, current_is_draft=True
    )
    assert rec_draft.format_compact() == "out.bin@~1 (from a.py@~2, now @~3)"

    assert ActivityFileRef("a.py", 10, 3, Tier.SOURCE, is_draft=True).handle == "a.py@~3"
    assert LiveFileNode("a.py", 10, 3, Tier.SOURCE, stat.S_IFREG | 0o644, is_draft=True).handle == "a.py@~3"
    assert DependentArtifact("out.bin", 1, Tier.ARTIFACT, "a1", "make", is_draft=True).handle == "out.bin@~1"
    assert DraftEntry("a.py", 2, Tier.SOURCE, stat.S_IFREG | 0o644, 10, is_draft=True).handle == "a.py@~2"
    assert VersionSnapshot(id=1, path="a.py", version=2, is_draft=True).handle == "a.py@~2"

    drift = InputDrift("a.py", 1, 1, 2, 2, is_draft=True, built_from_is_draft=False)
    assert drift.format_short() == "from a.py@v1, now @~2"
    detail = StaleArtifactDetail(
        artifact_path="out.bin",
        artifact_version_id=5,
        artifact_version=1,
        artifact_tier=Tier.ARTIFACT,
        producer_act_id="a1",
        producer_cmd="build",
        producer_exit_code=0,
        direct_drifts=(drift,),
        is_draft=True,
    )
    assert detail.handle == "out.bin@~1"
    assert detail.format_compact() == "out.bin@~1 (from a.py@v1, now @~2)"
    assert detail.to_contract_records()[0].format_compact() == "out.bin@~1 (from a.py@v1, now @~2)"

    # Long display handle truncation preserves both `@vN` and `@~N`.
    long_path = "deep/" + ("segment_" * 25) + "file.py"
    assert format_display_handle(f"{long_path}@v12").endswith("@v12")
    assert format_display_handle(f"{long_path}@~12").endswith("@~12")
    assert len(format_display_handle(f"{long_path}@~12")) <= 120

    # Level 1 PF prompt explains `@vN` vs `@~N` concisely for both N=1 and N=3.
    n1_pf = build_level1_workspace_reference(Arm.PF, workers_count=1)
    n3_pf = build_level1_workspace_reference(Arm.PF, workers_count=3)
    assert "`path@vN`" in n1_pf and "`path@~N`" in n1_pf
    assert "`path@vN`" in n3_pf and "`path@~N`" in n3_pf

    # Cross-repo monitor contract untouched.
    assert STORE_REQUIRED_TABLES["versions"] == frozenset({"path", "version", "tier", "sha256"})


# ---------------------------------------------------------------------------
# 2. Real libfuse3 mount: draft @~1->@~2->@~3, contiguous trunk @v1->@v2->@v3->@v4,
#    post-publish @~k alias resolution, sync local auto-merge, N=1 symmetry
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_fuse(), reason="/dev/fuse or fusermount3 unavailable")
def test_real_fuse_split_handles_drafts_contiguous_trunk_and_fast_forward_alias(tmp_path: Path) -> None:
    seed_code = "line1 = 1\nline2 = 2\nline3 = 3\nline4 = 4\nline5 = 5\nline6 = 6\n"
    store, db_path = _make_store(tmp_path, {"src/app.py": seed_code})
    assert store.handle_numbering_mode == HANDLE_NUMBERING_MODE_SPLIT_V1
    assert store.is_split_handle_mode is True

    # Rule 1: seed wrote trunk_version=1, draft_seq=NULL.
    seed_rows = store.versions_for_path("src/app.py")
    assert len(seed_rows) == 1
    assert seed_rows[0]["trunk_version"] == 1
    assert seed_rows[0]["draft_seq"] is None

    store.dispatch("w1", worker_id="w1")
    store.dispatch("w2", worker_id="w2")
    store.dispatch("w3", worker_id="w3")
    store.close()

    mp1 = tmp_path / "mnt-w1"
    mp2 = tmp_path / "mnt-w2"
    mp3 = tmp_path / "mnt-w3"
    for mp in (mp1, mp2, mp3):
        mp.mkdir()

    with (
        MountedSession(db_path, "w1", mp1, allow_other=False) as m1,
        MountedSession(db_path, "w2", mp2, allow_other=False) as m2,
        MountedSession(db_path, "w3", mp3, allow_other=False) as m3,
        Store(db_path) as s,
    ):
        r1 = ValidationRunner(s, "w1", mp1, boundary=m1)
        r2 = ValidationRunner(s, "w2", mp2, boundary=m2)
        r3 = ValidationRunner(s, "w3", mp3, boundary=m3)
        cli1 = PFCliDispatcher(r1)
        cli2 = PFCliDispatcher(r2)
        cli3 = PFCliDispatcher(r3)
        q1 = FileQueries(s, "w1")
        q2 = FileQueries(s, "w2")

        # Rule 2: 3 consecutive drafts by w1 over real FUSE -> @~1 -> @~2 -> @~3 (never consuming trunk).
        for step in (1, 2, 3):
            (mp1 / "src" / "app.py").write_text(
                seed_code.replace("line1 = 1", f"line1 = {step * 10}"),
                encoding="utf-8",
            )
            st = json.loads(cli1.dispatch(["status", "--json"]).stdout)
            draft_handles = {d["path"]: d["handle"] for d in st["drafts"]}
            assert draft_handles["src/app.py"] == f"src/app.py@~{step}"

        # Also create a brand-new file with 2 drafts -> @~1 -> @~2.
        (mp1 / "src" / "new_mod.py").write_text("X = 1\n", encoding="utf-8")
        (mp1 / "src" / "new_mod.py").write_text("X = 2\n", encoding="utf-8")
        assert q1.cat("src/new_mod.py@~1") == "X = 1\n"
        assert q1.cat("src/new_mod.py@~2") == "X = 2\n"

        # Verify trunk has NOT advanced at all during draft writes.
        trunk_nums_before = [
            r["trunk_version"] for r in s.versions_for_path("src/app.py") if r["trunk_version"] is not None
        ]
        assert trunk_nums_before == [1]

        # Rule 4: w1 fast-forward publishes -> src/app.py@v2 and src/new_mod.py@v1!
        pub1 = json.loads(cli1.dispatch(["publish", "-m", "w1 changes", "--json"]).stdout)
        assert pub1["state"] == "published"
        pub1_handles = {c["path"]: c["handle"] for c in pub1["changes"]}
        assert pub1_handles["src/app.py"] == "src/app.py@v2"
        assert pub1_handles["src/new_mod.py"] == "src/new_mod.py@v1"

        # Verification item #2: after fast-forward publish, w1's prior `@~3` still resolves cleanly
        # in `pf cat`, `pf diff`, and `pf show` to the exact published version!
        cat_alias = cli1.dispatch(["cat", "src/app.py@~3"])
        cat_trunk = cli1.dispatch(["cat", "src/app.py@v2"])
        assert cat_alias.exit_code == 0 and cat_trunk.exit_code == 0
        assert cat_alias.stdout == cat_trunk.stdout
        assert "line1 = 30" in cat_alias.stdout

        diff_alias = cli1.dispatch(["diff", "src/app.py@v1", "src/app.py@~3"])
        assert diff_alias.exit_code == 0
        assert "src/app.py@v1 -> src/app.py@v2" in diff_alias.stdout
        assert "+line1 = 30" in diff_alias.stdout

        diff_drafts_alias = cli1.dispatch(["diff", "src/app.py@~1", "src/app.py@~3"])
        assert diff_drafts_alias.exit_code == 0
        assert "src/app.py@~1 -> src/app.py@v2" in diff_drafts_alias.stdout
        assert "-line1 = 10" in diff_drafts_alias.stdout
        assert "+line1 = 30" in diff_drafts_alias.stdout

        show_alias = json.loads(cli1.dispatch(["show", "src/app.py@~3", "--json"]).stdout)
        assert show_alias["handle"] == "src/app.py@v2"
        assert show_alias["version"] == 2
        assert show_alias["is_draft"] is False

        # Concurrent member w2 edits line6 twice (@~1 -> @~2), runs `pf sync` -> local auto-merge `@~3` (NOT trunk!).
        (mp2 / "src" / "app.py").write_text(
            seed_code.replace("line6 = 6", "line6 = 60"),
            encoding="utf-8",
        )
        (mp2 / "src" / "app.py").write_text(
            seed_code.replace("line6 = 6", "line6 = 61"),
            encoding="utf-8",
        )
        sync2 = json.loads(cli2.dispatch(["sync", "--json"]).stdout)
        assert sync2["state"] == "synced"
        assert len(sync2["merged"]) == 1
        assert sync2["merged"][0]["draft"] == "src/app.py@~2"
        assert sync2["merged"][0]["public"] == "src/app.py@v2"
        assert sync2["merged"][0]["merged"] == "src/app.py@~3"

        # Trunk still only has [1, 2] after w2's local auto-merge!
        assert [
            r["trunk_version"] for r in s.versions_for_path("src/app.py") if r["trunk_version"] is not None
        ] == [1, 2]

        # w2 publishes -> src/app.py@v3 (zero gaps!).
        pub2 = json.loads(cli2.dispatch(["publish", "-m", "w2 line6", "--json"]).stdout)
        assert pub2["state"] == "published"
        assert {c["path"]: c["handle"] for c in pub2["changes"]}["src/app.py"] == "src/app.py@v3"

        # Concurrent member w3 edits line3 -> publishes via 3-way merge -> src/app.py@v4 (zero gaps!).
        (mp3 / "src" / "app.py").write_text(
            seed_code.replace("line3 = 3", "line3 = 33"),
            encoding="utf-8",
        )
        pub3 = json.loads(cli3.dispatch(["publish", "-m", "w3 line3", "--json"]).stdout)
        assert pub3["state"] == "published"
        assert {c["path"]: c["handle"] for c in pub3["changes"]}["src/app.py"] == "src/app.py@v4"
        assert pub3["merged"][0]["draft"] == "src/app.py@~1"
        assert pub3["merged"][0]["public"] == "src/app.py@v3"
        assert pub3["merged"][0]["merged"] == "src/app.py@v4"

        # Verify contiguous trunk versions @v1 -> @v2 -> @v3 -> @v4 with ZERO gaps!
        trunk_vers = [
            r["trunk_version"] for r in s.versions_for_path("src/app.py") if r["trunk_version"] is not None
        ]
        assert trunk_vers == [1, 2, 3, 4]
        assert "line1 = 30" in q2.cat("src/app.py@v4")
        assert "line3 = 33" in q2.cat("src/app.py@v4")
        assert "line6 = 61" in q2.cat("src/app.py@v4")

        # Delete tombstone publish gets contiguous @v5!
        (mp3 / "src" / "app.py").unlink()
        pub4 = json.loads(cli3.dispatch(["publish", "-m", "remove app", "--json"]).stdout)
        assert pub4["state"] == "published"
        assert {c["path"]: c["handle"] for c in pub4["changes"]}["src/app.py"] == "src/app.py@v5"
        assert [
            r["trunk_version"] for r in s.versions_for_path("src/app.py") if r["trunk_version"] is not None
        ] == [1, 2, 3, 4, 5]


def test_n1_single_agent_shares_split_handle_numbering(tmp_path: Path) -> None:
    store, _ = _make_store(tmp_path, {"main.py": "VAL = 1\n"})
    try:
        store.dispatch("solo", worker_id="solo")
        v = View(store, "solo")
        _write_via_view(v, "main.py", "VAL = 2\n")
        _write_via_view(v, "main.py", "VAL = 3\n")
        runner = ValidationRunner(store, "solo", tmp_path / "ws", boundary=v)
        st = runner.status()
        assert [d.handle for d in st.drafts] == ["main.py@~2"]
        pub = publish(store, "solo", "checkpoint 1", boundary=v)
        assert pub.state == "published"
        assert [c.handle for c in pub.changes] == ["main.py@v2"]
        assert FileQueries(store, "solo").cat("main.py@~2") == "VAL = 3\n"
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 3. `pf discard` monotonic draft_seq & single-file dead-end diff extraction
# ---------------------------------------------------------------------------


def test_discard_never_reuses_draft_seq_and_extracts_new_draft_diff_block(tmp_path: Path) -> None:
    store, _ = _make_store(tmp_path, {"core.py": "def run():\n    return 1\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        q1 = FileQueries(store, "w1")

        # 3 edits on existing file -> @~1, @~2, @~3, plus brand-new draft file -> @~1.
        _write_via_view(v1, "core.py", "def run():\n    return 10\n")
        _write_via_view(v1, "core.py", "def run():\n    return 20\n")
        _write_via_view(v1, "core.py", "def run():\n    return 30\n")
        _write_via_view(v1, "fresh.py", "def helper_new():\n    return 99\n")

        disc = discard(store, "w1", ["core.py", "fresh.py"], note="failed experiment", boundary=v1)
        assert disc.discarded and disc.record is not None
        detail = get_dead_end(store, disc.record.dead_end_id)
        assert "--- core.py@v1" in detail.diff_text
        assert "+++ core.py@~3" in detail.diff_text
        assert "--- /dev/null" in detail.diff_text
        assert "+++ fresh.py@~1" in detail.diff_text

        # `_extract_path_diff_block` MUST extract single-file diff for BOTH existing and newly created `@~` drafts!
        core_block = _extract_path_diff_block(detail.diff_text, "core.py")
        fresh_block = _extract_path_diff_block(detail.diff_text, "fresh.py")
        assert "+++ core.py@~3" in core_block and "fresh.py" not in core_block
        assert "+++ fresh.py@~1" in fresh_block and "def helper_new" in fresh_block and "core.py" not in fresh_block

        # Re-edit `core.py` -> MUST get `@~4` (NEVER reuse `@~3`); re-create `fresh.py` -> MUST get `@~2`!
        _write_via_view(v1, "core.py", "def run():\n    return 40\n")
        _write_via_view(v1, "fresh.py", "def helper_v2():\n    return 100\n")

        assert q1.cat("core.py@~3") == "def run():\n    return 30\n"
        assert q1.cat("core.py@~4") == "def run():\n    return 40\n"
        assert q1.cat("fresh.py@~1") == "def helper_new():\n    return 99\n"
        assert q1.cat("fresh.py@~2") == "def helper_v2():\n    return 100\n"

        # Log for w1 shows monotonic drafts without collision; `pf log core.py@~3` filters cleanly!
        log_at_3 = q1.log("core.py@~3")
        assert [e["handle"] for e in log_at_3.entries] == [
            "core.py@~3",
            "core.py@~2",
            "core.py@~1",
            "core.py@v1",
        ]
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 4. Cross-session isolation: private `@~N` drafts & `pf show aN` guard
# ---------------------------------------------------------------------------


def test_cross_session_isolation_for_draft_handles_and_activity_show(tmp_path: Path) -> None:
    store, _ = _make_store(
        tmp_path,
        {
            "src/app.py": "VAL = 1\n",
            "src/other.py": "OTHER = 1\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        q1 = FileQueries(store, "w1")
        q2 = FileQueries(store, "w2")
        rec1 = ActivityRecorder(store, "w1", boundary=v1)

        # a1 (w1): private draft-period activity (writes unpublished draft src/app.py@~1).
        s1 = rec1.begin_activity("python edit_private.py", ".")
        _write_via_view(v1, "src/app.py", "VAL = 999  # TOP_SECRET_DRAFT\n")
        a1 = rec1.finish_activity(
            s1,
            observation=CommandObservation(
                read_paths=("src/app.py",),
                write_paths=("src/app.py",),
                exit_code=0,
            ),
            stdout="SECRET_PRIVATE_STDOUT_A1\n",
        )
        assert a1.act_id == "a1"
        assert a1.write_handles == ("src/app.py@~1",)

        # Peer w2 CANNOT inspect w1's unpublished `@~1` via cat/diff/show/log/note.
        for fn in (
            lambda: q2.cat("src/app.py@~1"),
            lambda: q2.diff_versions("src/app.py@v1", "src/app.py@~1"),
            lambda: q2.show("src/app.py@~1"),
            lambda: q2.log("src/app.py@~1"),
            lambda: q2.note("src/app.py@~1", "snoop"),
        ):
            with pytest.raises(ValueError, match="unknown file or version"):
                fn()

        # Peer w2 ALSO cannot guess internal version number via `@v2`!
        with pytest.raises(ValueError, match="unknown file or version"):
            q2.cat("src/app.py@v2")

        # Peer w2 CANNOT inspect w1's private draft activity `a1` — error is opaque & identical to missing `a999`.
        with pytest.raises(ValueError, match=r"^unknown activity handle: 'a1'$"):
            q2.show("a1")
        with pytest.raises(ValueError, match=r"^unknown activity handle: 'a999'$"):
            q2.show("a999")

        # Author w1 CAN inspect its own `a1`.
        kind_own, payload_own = q1.show("a1")
        assert kind_own == "activity"
        assert payload_own["stdout"] == "SECRET_PRIVATE_STDOUT_A1\n"

        # a2 (w1): produces a version that IS later published to trunk -> becomes visible to w2!
        s2 = rec1.begin_activity("python build_pub.py", ".")
        _write_via_view(v1, "src/other.py", "OTHER = 2\n")
        a2 = rec1.finish_activity(
            s2,
            observation=CommandObservation(write_paths=("src/other.py",), exit_code=0),
            stdout="PUBLISHED_OUTPUT_A2\n",
        )
        assert a2.act_id == "a2"
        # Before publish: still hidden from w2.
        with pytest.raises(ValueError, match=r"^unknown activity handle: 'a2'$"):
            q2.show("a2")
        # After publish of src/other.py: a2 IS visible to w2!
        pub = publish(store, "w1", "publish other", ["src/other.py"], boundary=v1)
        assert pub.state == "published"
        kind_pub, payload_pub = q2.show("a2")
        assert kind_pub == "activity"
        assert payload_pub["stdout"] == "PUBLISHED_OUTPUT_A2\n"
        # And a1 (still unpublished src/app.py) remains strictly hidden from w2!
        with pytest.raises(ValueError, match=r"^unknown activity handle: 'a1'$"):
            q2.show("a1")

        # a3 (w1): failed command linked to a SILENT discard -> visible via `pf show a3`
        # (matching `pf show dN` / `pf log --dead-ends`), while passive reminder gating stays `note != ''`!
        s3 = rec1.begin_activity("pytest failing_silent.py", ".")
        _write_via_view(v1, "src/app.py", "VAL = -1\n")
        a3 = rec1.finish_activity(
            s3,
            observation=CommandObservation(read_paths=("src/app.py",), write_paths=("src/app.py",), exit_code=1),
            stderr="AssertionError: silent dead-end failure\n",
        )
        assert a3.act_id == "a3"
        with pytest.raises(ValueError, match=r"^unknown activity handle: 'a3'$"):
            q2.show("a3")

        d_silent = discard(store, "w1", ["src/app.py"], note="", boundary=v1)
        assert d_silent.discarded and d_silent.record is not None
        assert d_silent.record.last_failed_act_id == "a3"
        assert d_silent.record.eligible_for_passive_notice is False

        # Silent dead-end's failed activity IS visible to w2 via `pf show a3`...
        kind_de, payload_de = q2.show("a3")
        assert kind_de == "activity"
        assert "silent dead-end failure" in payload_de["stderr"]
        # ...while passive reminder gating MUST NOT deliver silent dead-end notices!
        ctx_silent = q2.on_file_touch("src/app.py", op="read")
        assert not [n for n in ctx_silent.notices if n.kind == PassiveNoticeKind.DEAD_END]

        # And a4 linked to an explicit `-m` dead-end IS both queryable via `pf show a4` and eligible for passive notice.
        s4 = rec1.begin_activity("pytest failing_noted.py", ".")
        _write_via_view(v1, "src/app.py", "VAL = -2\n")
        a4 = rec1.finish_activity(
            s4,
            observation=CommandObservation(read_paths=("src/app.py",), write_paths=("src/app.py",), exit_code=2),
            stderr="AssertionError: noted dead-end failure\n",
        )
        d_noted = discard(store, "w1", ["src/app.py"], note="negative VAL breaks invariant", boundary=v1)
        assert d_noted.record is not None and d_noted.record.last_failed_act_id == a4.act_id
        kind_de2, payload_de2 = q2.show(a4.act_id)
        assert kind_de2 == "activity"
        assert "noted dead-end failure" in payload_de2["stderr"]
        ctx_noted = q2.on_file_touch("src/app.py", op="read")
        assert any(
            n.kind == PassiveNoticeKind.DEAD_END and "negative VAL breaks invariant" in n.line
            for n in ctx_noted.notices
        )
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 5. Legacy `TB4-R3-3.6` `store.sqlite3` compatibility (read-only & writable resume)
# ---------------------------------------------------------------------------


def _copy_legacy_store(tmp_path: Path, name: str) -> Path:
    src_db = LEGACY_3_6_STORE_DIR / "store.sqlite3"
    if not src_db.is_file():
        pytest.skip(f"legacy TB4-R3-3.6 store not present on this host: {src_db}")
    dst_dir = tmp_path / name
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_db = dst_dir / "store.sqlite3"
    shutil.copy2(src_db, dst_db)
    for suffix in ("-wal", "-shm"):
        comp = LEGACY_3_6_STORE_DIR / f"store.sqlite3{suffix}"
        if comp.is_file():
            shutil.copy2(comp, dst_dir / f"store.sqlite3{suffix}")
    return dst_db


def test_legacy_tb4_r3_3_6_store_readonly_and_resume_compat(tmp_path: Path) -> None:
    """Real copied `TB4-R3-3.6-swd-n3-PF-001` store opens in `'legacy'` mode with zero drift or blocking."""
    # A) Read-only audit directly on unmigrated legacy schema (no `trunk_version` / `draft_seq` columns).
    ro_db = _copy_legacy_store(tmp_path, "legacy-ro")
    with Store(ro_db, read_only=True) as ro_store:
        assert ro_store.handle_numbering_mode == HANDLE_NUMBERING_MODE_LEGACY
        assert ro_store.is_split_handle_mode is False
        ver_cols = {
            str(r["name"]) for r in ro_store.db.execute("PRAGMA table_info(versions)").fetchall()
        }
        assert "trunk_version" not in ver_cols
        assert "draft_seq" not in ver_cols

        q_ro = FileQueries(ro_store, "w1")
        log_res = q_ro.log("app/sessions.py", show_all=True)
        assert log_res.total >= 2
        assert all("@v" in e["handle"] and "@~" not in e["handle"] for e in log_res.entries)

        c1 = q_ro.cat("app/sessions.py@v1")
        assert c1
        diff_res = q_ro.diff_versions("app/sessions.py@v1", "app/sessions.py@v2")
        assert diff_res["left"] == "app/sessions.py@v1"
        assert diff_res["right"] == "app/sessions.py@v2"

        tlog = q_ro.trunk_log()
        assert tlog.total >= 1
        assert all(all("@v" in h for h in e["handles"]) for e in tlog.entries)

        # `@~N` query on legacy read-only DB fails cleanly without SQL error.
        with pytest.raises(ValueError, match="unknown file or version"):
            q_ro.cat("app/sessions.py@~1")

        # StalenessEngine runs cleanly on legacy read-only DB.
        rep = StalenessEngine(ro_store, "w1").analyze()
        assert rep.session_id == "w1"

    # B) Writable `--resume` open: migrates schema idempotently while STAYING in `'legacy'` mode!
    rw_db = _copy_legacy_store(tmp_path, "legacy-rw")
    with Store(rw_db, read_only=False) as rw_store:
        assert rw_store.handle_numbering_mode == HANDLE_NUMBERING_MODE_LEGACY
        assert rw_store.is_split_handle_mode is False

        # Columns & partial unique indexes were added, but `handle_numbering_mode` was NOT forced to `split_v1`.
        ver_cols = {
            str(r["name"]) for r in rw_store.db.execute("PRAGMA table_info(versions)").fetchall()
        }
        assert {"trunk_version", "draft_seq"}.issubset(ver_cols)
        meta_row = rw_store.db.execute(
            "SELECT value FROM store_meta WHERE key = ?",
            (HANDLE_NUMBERING_MODE_META_KEY,),
        ).fetchone()
        assert meta_row is None

        # Existing handles remain identical, and a new edit during resume continues legacy `@vN` cleanly!
        before_max = max(r["version"] for r in rw_store.versions_for_path("app/sessions.py"))
        v1 = View(rw_store, "w1")
        _write_via_view(v1, "app/sessions.py", "# resumed legacy edit\n")
        q_rw = FileQueries(rw_store, "w1")
        expected_legacy_handle = f"app/sessions.py@v{before_max + 1}"
        assert q_rw.cat(expected_legacy_handle) == "# resumed legacy edit\n"

        latest_row = rw_store.versions_for_path("app/sessions.py")[-1]
        assert latest_row["version"] == before_max + 1
        assert latest_row["trunk_version"] is None
        assert latest_row["draft_seq"] is None


def test_partial_unique_indexes_enforced_by_sqlite_schema(tmp_path: Path) -> None:
    store, _ = _make_store(tmp_path, {"a.py": "x = 1\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        # Duplicate (path, trunk_version) must be rejected by partial unique index.
        with pytest.raises(sqlite3.IntegrityError):
            store.db.execute(
                """
                INSERT INTO versions(path, version, tier, mode, sha256, size, mtime_ns, author, trunk_version, draft_seq)
                VALUES('a.py', 99, 1, 33188, NULL, 0, 1, 'w1', 1, NULL)
                """
            )
        # Duplicate (author, path, draft_seq) must be rejected by partial unique index.
        v1 = View(store, "w1")
        _write_via_view(v1, "a.py", "x = 2\n")
        with pytest.raises(sqlite3.IntegrityError):
            store.db.execute(
                """
                INSERT INTO versions(path, version, tier, mode, sha256, size, mtime_ns, author, trunk_version, draft_seq)
                VALUES('a.py', 100, 1, 33188, NULL, 0, 1, 'w1', NULL, 1)
                """
            )
        # Same draft_seq for a DIFFERENT author on the SAME path IS allowed!
        store.dispatch("w2", worker_id="w2")
        v2 = View(store, "w2")
        _write_via_view(v2, "a.py", "x = 3\n")
        assert FileQueries(store, "w1").cat("a.py@~1") == "x = 2\n"
        assert FileQueries(store, "w2").cat("a.py@~1") == "x = 3\n"
    finally:
        store.close()
