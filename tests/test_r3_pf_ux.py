"""Regression & integration tests for R3 PF CLI, query-surface, and prompt UX fixes:
1. Workspace-root path normalization for `pf log` (`.`, `./`, `/`, `..` from subdir, workspace root)
   and orthogonal root-path handling across `diff`, `check`, `impact`, `publish`, `discard`,
   while preserving clean errors for single-file commands (`cat .`, `note .`, `show .`).
2. PF system prompt sync (`pf log [path[@vN]]`) with strict dual-arm symmetry.
3. Tier-aware `in_flight_peers()` filtering (`Tier.SOURCE` default) and compact `pf status` panel.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
from pathlib import Path

import pytest

from pf_core.cli import PFCliDispatcher
from pf_core.cli_format import DEFAULT_STATUS_IN_FLIGHT_LIMIT, format_status_text
from pf_core.contracts import PassiveNoticeKind, Tier
from pf_core.dead_ends import discard
from pf_core.publication import publish
from pf_core.queries import FileQueries, is_pure_control_plane_command
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_core.view import View
from pf_runner.git_runtime import build_git_workspace_prompt
from pf_runner.pf_runtime import build_pf_workspace_prompt

PF_005_STORE_PATH = Path("/home/feiyang/codes/provenancefs/runs/TB4-R1-4.1-PF-005/pf-state/store.sqlite3")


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
    store = Store.initialize(db_path, seed, origin="test:r3-pf-ux")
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
    view.release(fh, pid)


# ---------------------------------------------------------------------------
# 1. Workspace-root path normalization for `pf log` and CLI root-path audit
# ---------------------------------------------------------------------------


def test_pf_log_workspace_root_variants_route_to_trunk_log(tmp_path: Path) -> None:
    store, _ = _make_store(
        tmp_path,
        {
            "solve.py": "def step(x):\n    return x + 1\n",
            "sub/helper.py": "def helper():\n    return 1\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")

        _write_via_view(v1, "solve.py", "def step(x):\n    return x + 2\n")
        assert publish(store, "w1", "bump step to +2", ["solve.py"]).state == "published"
        _write_via_view(v1, "sub/helper.py", "def helper():\n    return 2\n")
        assert publish(store, "w1", "bump helper to 2", ["sub/helper.py"]).state == "published"

        _write_via_view(v1, "solve.py", "def step(x):\n    return 1 / 0\n")
        assert discard(store, "w1", ["solve.py"], note="Zero division failed").discarded is True

        ws_w2 = tmp_path / "ws-w2"
        (ws_w2 / "sub").mkdir(parents=True)
        runner_w2 = ValidationRunner(store, "w2", ws_w2, boundary=v2)
        disp_w2 = PFCliDispatcher(runner_w2)

        assert is_pure_control_plane_command("pf log .") is True
        assert is_pure_control_plane_command("pf log ./ --json") is True

        bare_text = disp_w2.dispatch(["log"])
        bare_json = disp_w2.dispatch(["log", "--json"])
        bare_lim = disp_w2.dispatch(["log", "--limit", "1", "--dead-ends"])
        assert bare_text.exit_code == 0
        assert bare_json.exit_code == 0
        assert bare_lim.exit_code == 0

        # From workspace root: `.`, `./`, `./.`, `/`, `//`, `sub/..`, and absolute workspace_root.
        for root_arg in (".", "./", "./.", "/", "//", "/.", "sub/..", str(ws_w2)):
            r_txt = disp_w2.dispatch(["log", root_arg])
            assert r_txt.exit_code == 0, f"failed for {root_arg!r}: {r_txt.stdout}"
            assert r_txt.stdout == bare_text.stdout, f"text mismatch for {root_arg!r}"

            r_js = disp_w2.dispatch(["log", root_arg, "--json"])
            assert r_js.exit_code == 0, f"json failed for {root_arg!r}: {r_js.stdout}"
            assert json.loads(r_js.stdout) == json.loads(bare_json.stdout)

            r_opts = disp_w2.dispatch(["log", root_arg, "--limit", "1", "--dead-ends"])
            assert r_opts.exit_code == 0
            assert r_opts.stdout == bare_lim.stdout

        # From a subdirectory (`rel_cwd="sub"`): `..`, `../`, and `/` resolve to workspace root.
        for sub_root_arg in ("..", "../", "/", str(ws_w2)):
            r_sub = disp_w2.dispatch(["log", sub_root_arg], cwd=str(ws_w2 / "sub"))
            assert r_sub.exit_code == 0, f"subdir {sub_root_arg!r} failed: {r_sub.stdout}"
            assert r_sub.stdout == bare_text.stdout

            r_sub_js = disp_w2.dispatch(["log", sub_root_arg, "--json"], cwd="sub")
            assert r_sub_js.exit_code == 0
            assert json.loads(r_sub_js.stdout) == json.loads(bare_json.stdout)

        # From subdirectory `sub`, `.` refers to `sub` (NOT trunk root).
        r_sub_dot = disp_w2.dispatch(["log", "."], cwd="sub")
        assert r_sub_dot.exit_code == 0
        assert "log: sub (" in r_sub_dot.stdout

        # Explicit `@vN` on `/` stays on single-path version log (does NOT route to trunk_log).
        r_root_ver = disp_w2.dispatch(["log", "/@v1"])
        assert r_root_ver.exit_code == 0
        assert "log: / (" in r_root_ver.stdout
        assert "trunk publications" not in r_root_ver.stdout

        # Escaping paths and invalid `.@v1` still fail cleanly.
        for bad_arg in ("..", "/..", ".@v1"):
            r_bad = disp_w2.dispatch(["log", bad_arg])
            assert r_bad.exit_code == 1, f"expected error for {bad_arg!r}, got: {r_bad.stdout}"
            assert "error:" in r_bad.stdout
        r_sub_esc = disp_w2.dispatch(["log", "../.."], cwd="sub")
        assert r_sub_esc.exit_code == 1
        assert "error:" in r_sub_esc.stdout
    finally:
        store.close()


def test_cli_root_path_orthogonality_diff_check_impact_publish_discard_and_single_file_errors(
    tmp_path: Path,
) -> None:
    store, _ = _make_store(
        tmp_path,
        {
            "solve.py": "def step(x):\n    return x + 1\n",
            "sub/mod.py": "def helper(y):\n    return y * 2\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        v1 = View(store, "w1")

        _write_via_view(v1, "solve.py", "def step(x):\n    return x + 10\n")
        _write_via_view(v1, "sub/mod.py", "def helper(y):\n    return y * 20\n")

        ws = tmp_path / "ws-w1"
        (ws / "sub").mkdir(parents=True)
        runner = ValidationRunner(store, "w1", ws, boundary=v1)
        disp = PFCliDispatcher(runner)

        # 1. `pf diff .` / `./` / `/` / `..` (from subdir) match bare `pf diff`.
        diff_bare = disp.dispatch(["diff"])
        diff_bare_json = disp.dispatch(["diff", "--json"])
        assert diff_bare.exit_code == 0
        assert "solve.py" in diff_bare.stdout
        assert "sub/mod.py" in diff_bare.stdout

        for arg in (".", "./", "/"):
            r = disp.dispatch(["diff", arg])
            assert r.exit_code == 0, r.stdout
            assert r.stdout == diff_bare.stdout
            rj = disp.dispatch(["diff", arg, "--json"])
            assert rj.exit_code == 0
            assert json.loads(rj.stdout) == json.loads(diff_bare_json.stdout)

        # From `sub`, `pf diff ..` is workspace-wide, while `pf diff .` scopes to `sub/`.
        diff_sub_parent = disp.dispatch(["diff", ".."], cwd="sub")
        assert diff_sub_parent.exit_code == 0
        assert diff_sub_parent.stdout == diff_bare.stdout

        diff_sub_dot = disp.dispatch(["diff", "."], cwd="sub")
        assert diff_sub_dot.exit_code == 0
        assert "sub/mod.py" in diff_sub_dot.stdout
        assert "solve.py" not in diff_sub_dot.stdout

        # Invalid/escaping extra arg is NOT silently swallowed when paired with `.`.
        diff_bad = disp.dispatch(["diff", ".", "../escape"])
        assert diff_bad.exit_code == 1
        assert "error:" in diff_bad.stdout

        # 2. `pf check .` / `./` / `/` / `..` (from subdir) match bare `pf check`.
        chk_bare = disp.dispatch(["check"])
        chk_bare_json = disp.dispatch(["check", "--json"])
        assert chk_bare.exit_code == 0
        for arg in (".", "./", "/"):
            r = disp.dispatch(["check", arg])
            assert r.exit_code == 0, r.stdout
            assert r.stdout == chk_bare.stdout
            rj = disp.dispatch(["check", arg, "--json"])
            assert rj.exit_code == 0
            assert json.loads(rj.stdout) == json.loads(chk_bare_json.stdout)
        assert disp.dispatch(["check", ".."], cwd="sub").stdout == chk_bare.stdout

        # 3. `pf impact .` / `./` / `/` / `..` (from subdir) match bare `pf impact`.
        imp_bare = disp.dispatch(["impact"])
        imp_bare_json = disp.dispatch(["impact", "--json"])
        assert imp_bare.exit_code == 0
        for arg in (".", "./", "/"):
            r = disp.dispatch(["impact", arg])
            assert r.exit_code == 0, r.stdout
            assert r.stdout == imp_bare.stdout
            rj = disp.dispatch(["impact", arg, "--json"])
            assert rj.exit_code == 0
            assert json.loads(rj.stdout) == json.loads(imp_bare_json.stdout)
        assert disp.dispatch(["impact", ".."], cwd="sub").stdout == imp_bare.stdout

        # 4. Single-file commands (`cat`, `note`, `show`) STILL fail cleanly on `.` and `/`.
        for argv in (["cat", "."], ["cat", "/"], ["note", ".", "root note"], ["show", "."]):
            r_err = disp.dispatch(argv)
            assert r_err.exit_code == 1, f"expected failure for {argv!r}, got: {r_err.stdout}"
            assert "error:" in (r_err.stderr if argv[0] == "cat" else r_err.stdout)

        # 5. `pf publish . -m ...` publishes all drafts orthogonally to bare `pf publish -m ...`.
        r_pub = disp.dispatch(["publish", ".", "-m", "publish all via dot"])
        assert r_pub.exit_code == 0, r_pub.stdout
        assert "published: #2" in r_pub.stdout
        assert "solve.py" in r_pub.stdout
        assert "sub/mod.py" in r_pub.stdout

        # 6. `pf discard . -m ...` discards all drafts orthogonally to bare `pf discard -m ...`.
        _write_via_view(v1, "solve.py", "def step(x):\n    return -1\n")
        _write_via_view(v1, "sub/mod.py", "def helper(y):\n    return -1\n")
        r_disc = disp.dispatch(["discard", ".", "-m", "bad experiment"])
        assert r_disc.exit_code == 0, r_disc.stdout
        assert "discarded: d1" in r_disc.stdout
        assert disp.dispatch(["diff"]).stdout.startswith("diff: 0 draft changes")
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 2. PF System Prompt Sync & Dual-Arm Symmetry
# ---------------------------------------------------------------------------


def test_pf_workspace_prompt_documents_optional_log_path_and_keeps_symmetry() -> None:
    pf_prompt = build_pf_workspace_prompt()
    git_prompt = build_git_workspace_prompt()

    assert "pf log [path[@vN]]" in pf_prompt
    assert "pf log <path>[@vN]" not in pf_prompt
    assert "pf show <path@vN|dN|aN>" in pf_prompt
    assert abs(len(pf_prompt) - len(git_prompt)) < 60


# ---------------------------------------------------------------------------
# 3. Tier-Aware `in_flight_peers()` Filtering & Compact `pf status` Panel
# ---------------------------------------------------------------------------


def test_in_flight_peers_excludes_tier2_artifacts_and_enforces_same_path_passive_gating(tmp_path: Path) -> None:
    store, _ = _make_store(tmp_path, {"README.md": "# test\n", "submission/existing.py": "X = 1\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        q2 = FileQueries(store, "w2")

        # w1 creates Tier-1 source drafts + Tier-2 binary `.npy`/`.npz` drafts.
        _write_via_view(
            v1,
            "submission/biped_core.py",
            "def solve_inputs(q):\n    return q * 2\n",
        )
        for name in ("proto_cf.npy", "proto_corr.npy", "proto_q.npy", "walk.npz"):
            _write_via_view(v1, f"work/{name}", b"\x93NUMPY\x01\x00" + b"\x00" * 64)

        # Verify tiers in store: .py is Tier 1 (SOURCE), .npy/.npz are Tier 2 (ARTIFACT).
        tiers = {
            str(r["path"]): Tier(int(r["tier"]))
            for r in store.drafts("w1")
            if not stat.S_ISDIR(int(r["mode"]))
        }
        assert tiers["submission/biped_core.py"] == Tier.SOURCE
        for name in ("proto_cf.npy", "proto_corr.npy", "proto_q.npy", "walk.npz"):
            assert tiers[f"work/{name}"] == Tier.ARTIFACT

        # Default `in_flight_peers()` excludes Tier-2 artifacts completely and classifies trunk dir as Tier A.
        default_peers = q2.in_flight_peers()
        assert [p.path for p in default_peers] == ["submission/biped_core.py"]
        assert default_peers[0].tier == "A"
        assert "+solve_inputs" in default_peers[0].symbols

        # Opt-in `include_artifacts=True` still surfaces Tier-2 drafts if explicitly requested.
        all_peers = q2.in_flight_peers(include_artifacts=True)
        assert len(all_peers) == 5
        assert "work/proto_cf.npy" in {p.path for p in all_peers}

        # Cross-file bare AST symbol overlap MUST NOT fire passive `in_flight` (R5 anti-heuristic);
        # same-path touch of `submission/biped_core.py` DOES fire passive `in_flight`!
        _write_via_view(v2, "submission/w2_solver.py", "def solve_inputs(q):\n    return q\n")
        ctx_cross = q2.on_file_touch("submission/w2_solver.py", op="write")
        assert not [n for n in ctx_cross.notices if n.kind == PassiveNoticeKind.IN_FLIGHT]

        ctx_same = q2.on_file_touch("submission/biped_core.py", op="write")
        inf_same = [n for n in ctx_same.notices if n.kind == PassiveNoticeKind.IN_FLIGHT]
        assert len(inf_same) == 1
        assert "submission/biped_core.py" in inf_same[0].line

        # Touching the same Tier-2 artifact path produces NO in-flight passive noise.
        _write_via_view(v2, "work/proto_cf.npy", b"\x93NUMPY\x01\x00" + b"\x01" * 64)
        ctx_art = q2.on_file_touch("work/proto_cf.npy", op="write")
        assert not [n for n in ctx_art.notices if n.kind == PassiveNoticeKind.IN_FLIGHT]

        # `pf status` text and JSON omit all Tier-2 drafts from IN-FLIGHT.
        ws_w2 = tmp_path / "ws-w2"
        ws_w2.mkdir()
        disp_w2 = PFCliDispatcher(ValidationRunner(store, "w2", ws_w2, boundary=v2))
        st_txt = disp_w2.dispatch(["status"]).stdout
        assert "IN-FLIGHT: w1 creating submission/biped_core.py" in st_txt
        assert "proto_cf.npy" not in st_txt.split("IN-FLIGHT", 1)[1].split("DRAFTS", 1)[0]
        assert "walk.npz" not in st_txt

        st_json = json.loads(disp_w2.dispatch(["status", "--json"]).stdout)
        assert [p["path"] for p in st_json["in_flight_peers"]] == ["submission/biped_core.py"]
    finally:
        store.close()


def test_format_status_text_compact_in_flight_cap_and_tier_b_collapse(tmp_path: Path) -> None:
    assert DEFAULT_STATUS_IN_FLIGHT_LIMIT == 5

    store, _ = _make_store(tmp_path, {"README.md": "# compact\n", "submission/base.py": "BASE = 1\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")

        # w1 drafts 7 Tier-A source files (inside existing trunk dir `submission/`),
        # 4 Tier-B source files (inside new unpublished dir `work/`), and 5 Tier-2 artifacts.
        for idx in range(1, 8):
            _write_via_view(v1, f"submission/mod_{idx:02d}.py", f"def fn_{idx}():\n    return {idx}\n")
        for idx in range(1, 5):
            _write_via_view(v1, f"work/src_{idx:02d}.py", f"def scratch_{idx}():\n    return {idx}\n")
        for idx in range(1, 6):
            _write_via_view(v1, f"work/bin_{idx:02d}.npy", b"\x93NUMPY\x01\x00" + bytes([idx]) * 32)

        ws_w2 = tmp_path / "ws-w2"
        ws_w2.mkdir()
        runner_w2 = ValidationRunner(store, "w2", ws_w2, boundary=v2)
        report = runner_w2.status()

        # Only the 11 Tier-1 source drafts enter `in_flight_peers` (7 Tier A + 4 Tier B).
        assert len(report.in_flight_peers) == 11
        assert sum(1 for p in report.in_flight_peers if p["tier"] == "A") == 7
        assert sum(1 for p in report.in_flight_peers if p["tier"] == "B") == 4

        default_txt = format_status_text(report, show_all=False)
        assert "IN-FLIGHT (7):" in default_txt
        assert "... (+2 more; run `pf status --all`)" in default_txt
        assert "+4 unpublished peer draft(s) outside trunk dirs (pf status --all)" in default_txt
        assert "work/src_01.py" not in default_txt
        assert "bin_01.npy" not in default_txt
        assert "STALE ARTIFACTS: none" in default_txt
        assert "STALE COMMANDS" not in default_txt
        assert len(default_txt.splitlines()) <= 20

        all_txt = format_status_text(report, show_all=True)
        assert "submission/mod_07.py" in all_txt
        assert "work/src_04.py" in all_txt
        assert "... (+" not in all_txt
        assert "outside trunk dirs" not in all_txt
        assert "bin_01.npy" not in all_txt
    finally:
        store.close()


@pytest.mark.skipif(
    not PF_005_STORE_PATH.is_file(),
    reason="Frozen TB4-R1-4.1-PF-005 store.sqlite3 not present on this host",
)
def test_readonly_pf005_store_w2_status_and_w3_pf_log_dot(tmp_path: Path) -> None:
    """Read-only verification on a temporary copy of TB4-R1-4.1-PF-005's store.sqlite3."""
    copy_db = tmp_path / "store.sqlite3"
    shutil.copy2(PF_005_STORE_PATH, copy_db)

    with Store(copy_db) as store:
        # 1. Inspecting PF-005 at its live timestamp separates Tier A (`submission/*`) from Tier B (`work/*`)
        #    and excludes all Tier-2 `.npy`/`.npz` drafts.
        max_mtime = int(store.db.execute("SELECT MAX(mtime_ns) FROM versions").fetchone()[0])
        live_peers = FileQueries(store, "w2").in_flight_peers(now_ns=max_mtime)
        live_paths = [p.path for p in live_peers]
        assert live_paths, "expected active Tier-1 source peers at PF-005 live timestamp"
        assert not any(p.endswith(".npy") or p.endswith(".npz") for p in live_paths)
        tier_a_paths = [p.path for p in live_peers if p.tier == "A"]
        tier_b_paths = [p.path for p in live_peers if p.tier == "B"]
        assert "submission/biped_core.py" in tier_a_paths
        assert "submission/core3.py" in tier_a_paths
        assert any(p.startswith("work/") for p in tier_b_paths)

        # 2. Default `pf status` fits compactly in <= 25 lines and omits `.npy` drafts.
        runner_w2 = ValidationRunner(store, "w2", tmp_path)
        rep_w2 = runner_w2.status()
        txt_w2 = format_status_text(rep_w2, show_all=False)
        assert "proto_cf.npy" not in txt_w2
        assert "proto_corr.npy" not in txt_w2
        assert "proto_q.npy" not in txt_w2
        assert "STALE ARTIFACTS" in txt_w2
        assert "STALE COMMANDS" not in txt_w2
        assert "help:" in txt_w2
        assert len(txt_w2.splitlines()) <= 25

        # 3. w3 `pf log .` routes cleanly to trunk_log identically to bare `pf log`.
        disp_w3 = PFCliDispatcher(ValidationRunner(store, "w3", tmp_path))
        r_bare = disp_w3.dispatch(["log"])
        r_dot = disp_w3.dispatch(["log", "."])
        assert r_bare.exit_code == 0
        assert r_dot.exit_code == 0
        assert r_dot.stdout == r_bare.stdout
        assert "#2 [w2," in r_dot.stdout
