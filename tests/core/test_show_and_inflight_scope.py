"""Unit tests for WP-B:
1. `pf show <path>` objective local view identity & trunk-ahead warning / explicit `@vN` note.
2. `in_flight_peers()` and passive `in_flight` notice Tier A trunk-scope gating symmetry with `DEAD_END`.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

from pf_core.cli import PFCliDispatcher
from pf_core.cli_format import format_show_version_text, format_status_text
from pf_core.contracts import PassiveNoticeKind
from pf_core.publication import publish, sync
from pf_core.queries import FileQueries
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_core.view import View


def _make_store(tmp_path: Path, files: dict[str, bytes | str]) -> tuple[Store, Path]:
    seed = tmp_path / "seed"
    seed.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        target = seed / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_text(content, encoding="utf-8")
    db_path = tmp_path / "state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="unit-test")
    return store, db_path


def _write_via_view(view: View, relpath: str, content: bytes | str) -> None:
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


# ---------------------------------------------------------------------------
# 1. `pf show <path>` objective view identity & trunk-ahead warning
# ---------------------------------------------------------------------------


def test_show_up_to_date_keeps_compact_single_line_header(tmp_path: Path) -> None:
    store, _ = _make_store(tmp_path, {"src/package.py": "VERSION = 1\n"})
    try:
        store.dispatch("w2", worker_id="w2")
        q2 = FileQueries(store, "w2")

        kind, payload = q2.show("src/package.py")
        assert kind == "version"
        assert payload["handle"] == "src/package.py@v1"
        assert payload["explicit_version"] is False
        assert payload["is_local_draft"] is False
        assert payload["basis_pub"] == 1
        assert payload["trunk_head_handle"] == "src/package.py@v1"
        assert payload["trunk_head_pub"] == 1
        assert payload["trunk_head_author"] == "seed"
        assert payload["trunk_head_deleted"] is False
        assert payload["behind_trunk"] is False

        rendered = format_show_version_text(payload)
        lines = rendered.splitlines()
        assert lines[0] == (
            f"version: src/package.py@v1 | tier=1 | size={payload['size']}B | sha256={payload['sha256_short']}"
        )
        assert "warning:" not in rendered
        assert "note: trunk head" not in rendered
        assert "[local basis" not in rendered
    finally:
        store.close()


def test_show_local_basis_behind_trunk_emits_two_line_warning_and_json_fields(tmp_path: Path) -> None:
    store, _ = _make_store(tmp_path, {"src/package.py": "VERSION = 1\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")

        _write_via_view(v1, "src/package.py", "VERSION = 2\n")
        pub_res = publish(store, "w1", reason="bump package version")
        assert pub_res.state == "published" and pub_res.publication == 2

        q2 = FileQueries(store, "w2")
        kind, payload = q2.show("src/package.py")
        assert kind == "version"
        # Default orthogonal semantics preserved: still shows w2's local session view content.
        assert payload["handle"] == "src/package.py@v1"
        assert payload["content"] == "VERSION = 1\n"
        assert payload["explicit_version"] is False
        assert payload["is_local_draft"] is False
        assert payload["basis_pub"] == 1
        assert payload["trunk_head_handle"] == "src/package.py@v2"
        assert payload["trunk_head_pub"] == 2
        assert payload["trunk_head_author"] == "w1"
        assert payload["trunk_head_deleted"] is False
        assert payload["behind_trunk"] is True

        rendered = format_show_version_text(payload)
        lines = rendered.splitlines()
        assert lines[0] == (
            f"version: src/package.py@v1 [local basis, pub #1] | tier=1 | "
            f"size={payload['size']}B | sha256={payload['sha256_short']}"
        )
        assert lines[1] == (
            "warning: trunk head is ahead at src/package.py@v2 [w1, pub #2] "
            "(run `pf show src/package.py@v2` or `pf sync`)"
        )

        # Verify relative cwd resolution & CLI `--json` exposure.
        ws_w2 = tmp_path / "ws-w2"
        ws_w2.mkdir()
        disp_w2 = PFCliDispatcher(ValidationRunner(store, "w2", ws_w2, boundary=v2))
        resp_txt = disp_w2.dispatch(["show", "package.py"], cwd=ws_w2 / "src")
        assert resp_txt.exit_code == 0
        assert resp_txt.stdout.splitlines()[:2] == lines[:2]

        resp_json = disp_w2.dispatch(["show", "src/package.py", "--json"])
        assert resp_json.exit_code == 0
        jdata = json.loads(resp_json.stdout)
        assert jdata["kind"] == "version"
        assert jdata["explicit_version"] is False
        assert jdata["is_local_draft"] is False
        assert jdata["basis_pub"] == 1
        assert jdata["trunk_head_handle"] == "src/package.py@v2"
        assert jdata["trunk_head_pub"] == 2
        assert jdata["trunk_head_author"] == "w1"
        assert jdata["behind_trunk"] is True

        # After syncing w2, warning disappears and single-line header returns.
        sync(store, "w2")
        _, synced_payload = q2.show("src/package.py")
        assert synced_payload["handle"] == "src/package.py@v2"
        assert synced_payload["basis_pub"] == 2
        assert synced_payload["behind_trunk"] is False
        synced_txt = format_show_version_text(synced_payload)
        assert "warning:" not in synced_txt
        assert "[local basis" not in synced_txt
    finally:
        store.close()


def test_show_local_draft_behind_vs_up_to_date_and_brand_new_file(tmp_path: Path) -> None:
    store, _ = _make_store(tmp_path, {"src/package.py": "VERSION = 1\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        q2 = FileQueries(store, "w2")

        # Brand new local file not on trunk -> no warning, trunk_head_* are None.
        _write_via_view(v2, "src/local_only.py", "LOCAL = 1\n")
        _, new_payload = q2.show("src/local_only.py")
        assert new_payload["is_local_draft"] is True
        assert new_payload["explicit_version"] is False
        assert new_payload["trunk_head_handle"] is None
        assert new_payload["trunk_head_pub"] is None
        assert new_payload["trunk_head_author"] is None
        assert new_payload["behind_trunk"] is False
        new_txt = format_show_version_text(new_payload)
        assert "warning:" not in new_txt
        assert "note: trunk head" not in new_txt
        assert "[local draft" not in new_txt

        # Local draft on up-to-date basis (trunk head pub == basis pub) -> no warning.
        _write_via_view(v2, "src/package.py", "VERSION = 100\n")
        _, fresh_draft_payload = q2.show("src/package.py")
        assert fresh_draft_payload["is_local_draft"] is True
        assert fresh_draft_payload["behind_trunk"] is False
        assert "warning:" not in format_show_version_text(fresh_draft_payload)

        # Peer advances trunk on src/package.py -> w2's local draft is now behind trunk!
        _write_via_view(v1, "src/package.py", "VERSION = 2\n")
        pub_res = publish(store, "w1", reason="peer update")
        assert pub_res.state == "published" and pub_res.publication == 2

        _, stale_draft_payload = q2.show("src/package.py")
        assert stale_draft_payload["is_local_draft"] is True
        assert stale_draft_payload["explicit_version"] is False
        assert stale_draft_payload["basis_pub"] == 1
        assert stale_draft_payload["trunk_head_pub"] == 2
        assert stale_draft_payload["trunk_head_author"] == "w1"
        assert stale_draft_payload["behind_trunk"] is True
        stale_lines = format_show_version_text(stale_draft_payload).splitlines()
        assert f"{stale_draft_payload['handle']} [local draft, basis pub #1]" in stale_lines[0]
        assert stale_lines[1] == (
            f"warning: trunk head is ahead at {stale_draft_payload['trunk_head_handle']} [w1, pub #2] "
            f"(run `pf show {stale_draft_payload['trunk_head_handle']}` or `pf sync`)"
        )

        # Peer also publishes same new path `src/local_only.py` -> w2's local draft is behind trunk.
        _write_via_view(v1, "src/local_only.py", "PEER_NEW = 1\n")
        pub_res2 = publish(store, "w1", reason="peer created local_only")
        assert pub_res2.state == "published" and pub_res2.publication == 3
        _, collide_payload = q2.show("src/local_only.py")
        assert collide_payload["is_local_draft"] is True
        assert collide_payload["behind_trunk"] is True
        assert collide_payload["trunk_head_pub"] == 3
        collide_lines = format_show_version_text(collide_payload).splitlines()
        assert "[local draft, basis pub #1]" in collide_lines[0]
        assert collide_lines[1].startswith("warning: trunk head is ahead at src/local_only.py@v")
    finally:
        store.close()


def test_show_explicit_version_note_and_deleted_on_trunk_edge_case(tmp_path: Path) -> None:
    store, _ = _make_store(tmp_path, {"src/package.py": "V1\n", "src/doomed.py": "BYE\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        q2 = FileQueries(store, "w2")

        _write_via_view(v1, "src/package.py", "V2\n")
        v1.unlink("src/doomed.py", os.getpid())
        pub_res = publish(store, "w1", reason="update package and delete doomed")
        assert pub_res.state == "published" and pub_res.publication == 2

        # Explicit `@v1` (older version while trunk head is `@v2`) emits compact `note:` line, NOT `warning:`.
        _, old_exp = q2.show("src/package.py@v1")
        assert old_exp["explicit_version"] is True
        assert old_exp["behind_trunk"] is False
        assert old_exp["trunk_head_handle"] == "src/package.py@v2"
        old_exp_lines = format_show_version_text(old_exp).splitlines()
        assert "[local basis" not in old_exp_lines[0]
        assert old_exp_lines[1] == "note: trunk head is src/package.py@v2 [w1, pub #2]"
        assert "warning:" not in "\n".join(old_exp_lines)

        # Explicit `@v2` (equals trunk head) emits neither warning nor note.
        _, head_exp = q2.show("src/package.py@v2")
        assert head_exp["explicit_version"] is True
        assert head_exp["behind_trunk"] is False
        head_exp_txt = format_show_version_text(head_exp)
        assert "warning:" not in head_exp_txt
        assert "note: trunk head" not in head_exp_txt

        # Deleted on trunk: `pf show src/doomed.py` warns without recommending `pf show` on deleted version.
        _, del_local = q2.show("src/doomed.py")
        assert del_local["explicit_version"] is False
        assert del_local["behind_trunk"] is True
        assert del_local["trunk_head_deleted"] is True
        del_lines = format_show_version_text(del_local).splitlines()
        assert "[local basis, pub #1]" in del_lines[0]
        assert del_lines[1] == (
            "warning: trunk head deleted this path at src/doomed.py@v2 [w1, pub #2] (run `pf sync`)"
        )

        # Explicit `@v1` on a trunk-deleted path emits factual deleted note.
        _, del_exp = q2.show("src/doomed.py@v1")
        assert del_exp["explicit_version"] is True
        assert del_exp["behind_trunk"] is False
        assert del_exp["trunk_head_deleted"] is True
        del_exp_lines = format_show_version_text(del_exp).splitlines()
        assert del_exp_lines[1] == "note: trunk head deleted this path at src/doomed.py@v2 [w1, pub #2]"
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 2. `in-flight` Tier A trunk-scope gating symmetry with WP-4 `DEAD_END`
# ---------------------------------------------------------------------------


def test_in_flight_tier_a_matches_trunk_scope_and_blocks_private_subdir_passive_notices(
    tmp_path: Path,
) -> None:
    store, _ = _make_store(
        tmp_path,
        {
            "existing.py": "E = 1\n",
            "trunk_dir/mod.py": "M = 1\n",
            "trunk_dir/to_delete.py": "D = 1\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        q2 = FileQueries(store, "w2")

        # Tier A cases for w1:
        # 1. Editing existing trunk file (`base IS NOT NULL`).
        _write_via_view(v1, "existing.py", "E = 2\n")
        # 2. Deleting existing trunk file (`base IS NOT NULL`, `mode == 0`).
        v1.unlink("trunk_dir/to_delete.py", os.getpid())
        # 3. Creating new file in existing trunk dir (`parent_path in trunk_dirs`).
        _write_via_view(v1, "trunk_dir/new_mod.py", "N = 1\n")
        # 4. Creating new root-level file (`parent_path == "/" in trunk_dirs`).
        _write_via_view(v1, "root_new.py", "R = 1\n")

        # Tier B cases for w1 (private unpublished subdirs):
        # Even when w2 ALSO writes/touches the exact same path `work/shared_scratch.py`!
        _write_via_view(v1, "work/shared_scratch.py", "S = 1\n")
        _write_via_view(v2, "work/shared_scratch.py", "S = 2\n")
        _write_via_view(v1, "exp_dir/nested/probe.py", "P = 1\n")

        # Unfiltered `in_flight_peers()` classifies strictly by `(base IS NOT NULL) OR (parent_path in trunk_dirs)`.
        all_peers = q2.in_flight_peers()
        by_path = {p.path: p for p in all_peers}
        assert by_path["existing.py"].tier == "A"
        assert by_path["trunk_dir/to_delete.py"].tier == "A"
        assert by_path["trunk_dir/new_mod.py"].tier == "A"
        assert by_path["root_new.py"].tier == "A"
        assert by_path["work/shared_scratch.py"].tier == "B"
        assert by_path["exp_dir/nested/probe.py"].tier == "B"

        # Filtered `in_flight_peers(paths=...)` MUST NOT bypass Tier A classification!
        filtered_priv = q2.in_flight_peers(paths=["work/shared_scratch.py"])
        assert len(filtered_priv) == 1
        assert filtered_priv[0].tier == "B"

        filtered_nested = q2.in_flight_peers(paths=["exp_dir/nested/probe.py"])
        assert len(filtered_nested) == 1
        assert filtered_nested[0].tier == "B"

        filtered_trunk_dir = q2.in_flight_peers(paths=["trunk_dir/new_mod.py"])
        assert len(filtered_trunk_dir) == 1
        assert filtered_trunk_dir[0].tier == "A"

        # Passive `in_flight` delivery in `_collect_touch_candidates_in_tx()` Priority 2:
        # Tier B private subdir touches produce ZERO `in_flight` notices even on same-path overlap!
        ctx_priv = q2.on_file_touch("work/shared_scratch.py", op="write")
        assert not [n for n in ctx_priv.notices if n.kind == PassiveNoticeKind.IN_FLIGHT]

        ctx_nested = q2.on_file_touch("exp_dir/nested/probe.py", op="read")
        assert not [n for n in ctx_nested.notices if n.kind == PassiveNoticeKind.IN_FLIGHT]

        # Tier A touches DO deliver passive `in_flight` notices.
        for tier_a_path in ("existing.py", "trunk_dir/to_delete.py", "trunk_dir/new_mod.py", "root_new.py"):
            ctx_a = q2.on_file_touch(tier_a_path, op="read")
            inf = [n for n in ctx_a.notices if n.kind == PassiveNoticeKind.IN_FLIGHT]
            assert len(inf) == 1, f"expected passive in_flight for Tier A path {tier_a_path}"
            assert tier_a_path in inf[0].line

        # Tier B drafts remain visible in `pf status` folded summary and in `pf status --all`.
        ws_w2 = tmp_path / "ws-w2"
        ws_w2.mkdir()
        report = ValidationRunner(store, "w2", ws_w2, boundary=v2).status()
        default_status = format_status_text(report, show_all=False)
        in_flight_block = default_status.split("IN-FLIGHT", 1)[1].split("DRAFTS", 1)[0]
        assert "+2 unpublished peer draft(s) outside trunk dirs (pf status --all)" in in_flight_block
        assert "work/shared_scratch.py" not in in_flight_block
        assert "exp_dir/nested/probe.py" not in in_flight_block

        all_status = format_status_text(report, show_all=True)
        all_in_flight_block = all_status.split("IN-FLIGHT", 1)[1].split("DRAFTS", 1)[0]
        assert "work/shared_scratch.py" in all_in_flight_block
        assert "exp_dir/nested/probe.py" in all_in_flight_block
    finally:
        store.close()


def test_in_flight_private_subdir_upgrades_to_tier_a_once_dir_published_to_trunk(
    tmp_path: Path,
) -> None:
    store, _ = _make_store(tmp_path, {"README.md": "# test\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        q2 = FileQueries(store, "w2")

        # Before `work/` exists on trunk, w1's draft in `work/` is Tier B and suppressed passively.
        _write_via_view(v1, "work/init.py", "INIT = 1\n")
        assert q2.in_flight_peers(paths=["work/init.py"])[0].tier == "B"
        assert not [
            n
            for n in q2.on_file_touch("work/init.py", op="read").notices
            if n.kind == PassiveNoticeKind.IN_FLIGHT
        ]

        # Once `work/init.py` is published to trunk, `work` is a trunk directory.
        pub_res = publish(store, "w1", reason="add work dir")
        assert pub_res.state == "published"

        # A subsequent new draft in `work/` is now Tier A and delivers passive `in_flight`.
        _write_via_view(v1, "work/feature.py", "FEAT = 1\n")
        peers = q2.in_flight_peers(paths=["work/feature.py"])
        assert len(peers) == 1
        assert peers[0].tier == "A"
        ctx = q2.on_file_touch("work/feature.py", op="read")
        inf = [n for n in ctx.notices if n.kind == PassiveNoticeKind.IN_FLIGHT]
        assert len(inf) == 1
        assert "work/feature.py" in inf[0].line
    finally:
        store.close()
