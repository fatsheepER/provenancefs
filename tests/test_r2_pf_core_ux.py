"""Regression & integration tests for R2 PF core UX fixes:
- Problem #5: Cross-file semantic `peer_update` symmetry & `pf status` `peer_overlapping_updates`
- Problem #6-PF: AXI-compliant zero-arg `pf log [--limit N] [--all] [--dead-ends] [--json]`
  including end-to-end invocation via the C11 static `native/build/pf` binary over `PFRpcServer`.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path

from pf_core.cli import PFCliDispatcher
from pf_core.contracts import PF_RPC_SOCK_ENV, PF_SESSION_ENV, PassiveNoticeKind
from pf_core.dead_ends import discard
from pf_core.publication import publish, sync
from pf_core.queries import (
    MAX_CROSS_FILE_PEER_UPDATES_PER_TOUCH,
    FileQueries,
    is_pure_control_plane_command,
)
from pf_core.rpc import PFRpcServer
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_core.view import View

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "native"
PF_BIN = NATIVE_DIR / "build" / "pf"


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
    store = Store.initialize(db_path, seed, origin="test:r2-pf-core-ux")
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
# Problem #5: Cross-File Semantic `peer_update` & `peer_overlapping_updates`
# ---------------------------------------------------------------------------


def test_cross_file_semantic_peer_update_symmetry_and_dedup(tmp_path: Path) -> None:
    """Reproduce TB4-R1-4.1-PF-004: in-flight -> publish transition must surface peer_update cross-file."""
    store, _ = _make_store(tmp_path, {"README.md": "# biped task\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        store.dispatch("w3", worker_id="w3")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        q2 = FileQueries(store, "w2")
        q3 = FileQueries(store, "w3")

        # 1. w1 drafts dev/w1/verify.py (unpublished) while w2 drafts verify_submission.py with overlapping symbol `load`.
        secret_draft = "UNPUBLISHED_VERIFY_SECRET_42"
        _write_via_view(
            v1,
            "dev/w1/verify.py",
            f"def load(path):\n    # {secret_draft}\n    return path\n\ndef check_all():\n    return True\n",
        )
        _write_via_view(
            v2,
            "verify_submission.py",
            "def load(path):\n    return path\n\ndef check_walk():\n    return True\n",
        )

        # While w1 is unpublished, w2 gets read-only in-flight awareness with zero draft content leak.
        ctx_inf = q2.on_file_touch("verify_submission.py", op="write")
        inf = [n for n in ctx_inf.notices if n.kind == PassiveNoticeKind.IN_FLIGHT]
        assert len(inf) == 1
        assert "dev/w1/verify.py" in inf[0].line
        assert secret_draft not in ctx_inf.text

        # 2. w1 publishes pub #2 -> in_flight disappears, cross-file peer_update MUST now fire for w2!
        p2 = publish(store, "w1", "w1: verified replica verifier", ["dev/w1/verify.py"])
        assert p2.state == "published"
        assert p2.publication == 2

        ctx_pub1 = q2.on_file_touch("verify_submission.py", op="read")
        peer_up = [n for n in ctx_pub1.notices if n.kind == PassiveNoticeKind.PEER_UPDATE]
        assert len(peer_up) == 1
        assert "! peer update: dev/w1/verify.py@v1 [w1, pub #2]" in peer_up[0].line
        assert "overlaps load" in peer_up[0].line
        assert "w1: verified replica verifier" in peer_up[0].line
        assert "pf sync; pf show dev/w1/verify.py@v1" in peer_up[0].line
        assert peer_up[0].metadata["matched_by"] == "symbol"
        assert peer_up[0].metadata["overlapping_symbols"] == ["load"]
        assert peer_up[0].metadata["trigger_path"] == "verify_submission.py"

        # 3. Second touch of verify_submission.py is strictly deduplicated (one-shot per peer_path:peer_vid).
        ctx_pub2 = q2.on_file_touch("verify_submission.py", op="write")
        assert ctx_pub2.is_empty

        # 4. After w2 runs `pf sync` and reads dev/w1/verify.py directly, it must NOT duplicate the same peer_vid!
        assert sync(store, "w2").state == "synced"
        ctx_direct = q2.on_file_touch("dev/w1/verify.py", op="read")
        assert not [n for n in ctx_direct.notices if n.kind == PassiveNoticeKind.PEER_UPDATE]

        # 5. If w3 already synced BEFORE touching an overlapping file, hint omits redundant `pf sync`.
        assert sync(store, "w3").state == "synced"
        v3 = View(store, "w3")
        _write_via_view(v3, "alt_verify.py", "def load(p):\n    return p\n")
        ctx_w3 = q3.on_file_touch("alt_verify.py", op="write")
        w3_up = [n for n in ctx_w3.notices if n.kind == PassiveNoticeKind.PEER_UPDATE]
        assert len(w3_up) == 1
        assert "(pf show dev/w1/verify.py@v1)" in w3_up[0].line
        assert "pf sync;" not in w3_up[0].line

        # 6. A new worker dispatched AFTER pub #2 does NOT get stale peer_update for pub #2.
        store.dispatch("w4", worker_id="w4")
        v4 = View(store, "w4")
        _write_via_view(v4, "w4_verify.py", "def load(p):\n    return p\n")
        ctx_w4 = FileQueries(store, "w4").on_file_touch("w4_verify.py", op="write")
        assert not [n for n in ctx_w4.notices if n.kind == PassiveNoticeKind.PEER_UPDATE]

        # 7. When w1 publishes a NEW version dev/w1/verify.py@v2 (pub #3), w2 gets notified once for @v2!
        _write_via_view(
            v1,
            "dev/w1/verify.py",
            "def load(path):\n    return str(path)\n\ndef check_all():\n    return True\n",
        )
        p3 = publish(store, "w1", "normalize path in load", ["dev/w1/verify.py"])
        assert p3.state == "published"
        ctx_v2 = q2.on_file_touch("verify_submission.py", op="read")
        v2_up = [n for n in ctx_v2.notices if n.kind == PassiveNoticeKind.PEER_UPDATE]
        assert len(v2_up) == 1
        assert "dev/w1/verify.py@v2" in v2_up[0].line
        assert "pub #3" in v2_up[0].line
    finally:
        store.close()


def test_cross_file_multi_edit_draft_and_seed_read_detection(tmp_path: Path) -> None:
    """Multi-edit new drafts retain full defined symbols, and reading unedited seed files also detects overlap."""
    store, _ = _make_store(
        tmp_path,
        {"submission/seed_solver.py": "def solve_gait(dt):\n    return dt * 2.0\n"},
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        q2 = FileQueries(store, "w2")

        # w2 creates submission/biped_core.py and edits it 3 times; v3 only adds `assemble`.
        _write_via_view(
            v2,
            "submission/biped_core.py",
            "def leg_fk(q):\n    return q\n\ndef leg_ik(p):\n    return p\n",
        )
        _write_via_view(
            v2,
            "submission/biped_core.py",
            "def leg_fk(q):\n    return q + 1\n\ndef leg_ik(p):\n    return p\n",
        )
        _write_via_view(
            v2,
            "submission/biped_core.py",
            "def leg_fk(q):\n    return q + 1\n\ndef leg_ik(p):\n    return p\n\ndef assemble():\n    return 0\n",
        )

        # w1 publishes dev/w1/core.py defining leg_fk + leg_ik, and dev/w1/alt_solver.py defining solve_gait.
        _write_via_view(
            v1,
            "dev/w1/core.py",
            "def leg_fk(q):\n    return q * 2\n\ndef leg_ik(p):\n    return p * 2\n",
        )
        _write_via_view(
            v1,
            "dev/w1/alt_solver.py",
            "def solve_gait(dt):\n    return dt * 3.0\n",
        )
        assert publish(store, "w1", "publish core and alt_solver").state == "published"

        # Touching multi-edit draft submission/biped_core.py@v3 still detects leg_fk + leg_ik overlap!
        ctx_draft = q2.on_file_touch("submission/biped_core.py", op="read")
        draft_up = [n for n in ctx_draft.notices if n.kind == PassiveNoticeKind.PEER_UPDATE]
        assert len(draft_up) == 1
        assert "dev/w1/core.py@v1" in draft_up[0].line
        assert set(draft_up[0].metadata["overlapping_symbols"]) == {"leg_fk", "leg_ik"}

        # Reading untouched seed file submission/seed_solver.py detects dev/w1/alt_solver.py@v1!
        ctx_seed = q2.on_file_touch("submission/seed_solver.py", op="read")
        seed_up = [n for n in ctx_seed.notices if n.kind == PassiveNoticeKind.PEER_UPDATE]
        assert len(seed_up) == 1
        assert "dev/w1/alt_solver.py@v1" in seed_up[0].line
        assert seed_up[0].metadata["overlapping_symbols"] == ["solve_gait"]
    finally:
        store.close()


def test_cross_file_high_snr_filters_generic_symbols_and_bounds_notices(tmp_path: Path) -> None:
    """Generic boilerplate (`main`, `setup`, tiny `<3` char names) never trigger cross-file noise."""
    store, _ = _make_store(tmp_path, {"README.md": "# noise test\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        q2 = FileQueries(store, "w2")

        # 1. Generic symbols only -> ZERO cross-file in_flight, peer_update, or pf status overlap!
        _write_via_view(
            v1,
            "dev/w1/cli_a.py",
            "def main():\n    return 1\n\ndef setup():\n    return 2\n\ndef fd(x):\n    return x\n",
        )
        _write_via_view(
            v2,
            "tools/cli_b.py",
            "def main():\n    return 9\n\ndef setup():\n    return 8\n\ndef fd(x):\n    return x\n",
        )
        assert q2.on_file_touch("tools/cli_b.py", op="write").is_empty

        assert publish(store, "w1", "add cli_a", ["dev/w1/cli_a.py"]).state == "published"
        assert q2.on_file_touch("tools/cli_b.py", op="read").is_empty

        overlaps, other_cnt = q2.peer_overlapping_updates()
        assert overlaps == []
        assert other_cnt == 1

        # 2. Bounded cross-file notices per touch (at most MAX_CROSS_FILE_PEER_UPDATES_PER_TOUCH).
        for idx in range(1, 6):
            _write_via_view(
                v1,
                f"dev/w1/mod_{idx}.py",
                f"def shared_dynamics_kernel(x):\n    return x + {idx}\n",
            )
        assert publish(store, "w1", "publish 5 overlapping modules").state == "published"

        _write_via_view(
            v2,
            "submission/local_kernel.py",
            "def shared_dynamics_kernel(x):\n    return x * 10\n",
        )
        ctx1 = q2.on_file_touch("submission/local_kernel.py", op="write")
        first_batch = [n for n in ctx1.notices if n.kind == PassiveNoticeKind.PEER_UPDATE]
        assert len(first_batch) == MAX_CROSS_FILE_PEER_UPDATES_PER_TOUCH

        # Remaining 2 were NOT silently claimed and can surface cleanly on a subsequent touch!
        ctx2 = q2.on_file_touch("submission/local_kernel.py", op="read")
        second_batch = [n for n in ctx2.notices if n.kind == PassiveNoticeKind.PEER_UPDATE]
        assert len(second_batch) == 5 - MAX_CROSS_FILE_PEER_UPDATES_PER_TOUCH
        assert {n.path for n in first_batch}.isdisjoint({n.path for n in second_batch})
    finally:
        store.close()


def test_pf_status_surfaces_cross_file_symbol_overlapping_peer_updates(tmp_path: Path) -> None:
    """`pf status` surfaces both exact-path and cross-file AST-overlapping peer updates cleanly."""
    store, _ = _make_store(
        tmp_path,
        {
            "shared.py": "def shared_fn():\n    return 1\n",
            "unrelated.py": "def completely_unrelated():\n    return 0\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")

        # w1 updates shared.py (exact path), publishes dev/w1/core.py (symbol overlap), and edits unrelated.py.
        _write_via_view(v1, "shared.py", "def shared_fn():\n    return 2\n")
        _write_via_view(
            v1,
            "dev/w1/core.py",
            "class Biped:\n    def dynamics(self):\n        return 1\n",
        )
        _write_via_view(v1, "unrelated.py", "def completely_unrelated():\n    return 99\n")
        assert publish(store, "w1", "w1 core + shared + unrelated").state == "published"

        # w2 edits shared.py and submission/w2lib.py (defining Biped.dynamics).
        _write_via_view(v2, "shared.py", "def shared_fn():\n    return 3\n")
        _write_via_view(
            v2,
            "submission/w2lib.py",
            "class Biped:\n    def dynamics(self):\n        return 42\n",
        )

        ws_w2 = tmp_path / "ws-w2"
        ws_w2.mkdir()
        runner_w2 = ValidationRunner(store, "w2", ws_w2, boundary=v2)
        disp_w2 = PFCliDispatcher(runner_w2)

        resp = disp_w2.dispatch(["status"])
        assert resp.exit_code == 0
        out = resp.stdout
        assert "PEER UPDATES (3):" in out
        assert "shared.py@v2 [w1, pub #2]" in out
        assert "dev/w1/core.py@v1 [w1, pub #2] overlaps Biped, Biped.dynamics" in out
        assert "+1 other unsynced peer file(s) outside touched scope" in out
        assert "unrelated.py" not in out

        # Verify JSON structure ordering: exact-path first, then symbol-overlap.
        resp_json = disp_w2.dispatch(["status", "--json"])
        assert resp_json.exit_code == 0
        payload = json.loads(resp_json.stdout)
        pu = payload["peer_updates"]
        assert [p["path"] for p in pu] == ["shared.py", "dev/w1/core.py"]
        assert pu[0]["matched_by"] == "path"
        assert pu[1]["matched_by"] == "symbol"
        assert set(pu[1]["overlapping_symbols"]) == {"Biped", "Biped.dynamics"}
        assert payload["other_peer_updates_count"] == 1
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Problem #6-PF: AXI-Compliant Zero-Arg `pf log`
# ---------------------------------------------------------------------------


def test_zero_arg_pf_log_empty_populated_limit_all_json_and_backcompat(tmp_path: Path) -> None:
    store, _ = _make_store(tmp_path, {"solve.py": "def step(x):\n    return x + 1\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")

        ws_w2 = tmp_path / "ws-w2"
        ws_w2.mkdir()
        runner_w2 = ValidationRunner(store, "w2", ws_w2, boundary=v2)
        disp_w2 = PFCliDispatcher(runner_w2)

        # Control-plane check for bare `pf log` and `pf log --limit 5`.
        assert is_pure_control_plane_command("pf log") is True
        assert is_pure_control_plane_command("pf log --limit 5") is True
        assert is_pure_control_plane_command("pf log --json") is True

        # 1. Definitive empty state when only seed #1 exists.
        r_empty = disp_w2.dispatch(["log"])
        assert r_empty.exit_code == 0
        assert "0 worker publications on trunk (head #1, seed only; basis #1)" in r_empty.stdout
        assert "pf publish" in r_empty.stdout
        assert "pf log <path>[@vN]" in r_empty.stdout

        r_empty_json = disp_w2.dispatch(["log", "--json"])
        assert r_empty_json.exit_code == 0
        empty_data = json.loads(r_empty_json.stdout)
        assert empty_data["mode"] == "trunk"
        assert empty_data["total"] == 0
        assert empty_data["shown"] == 0
        assert empty_data["entries"] == []
        assert empty_data["seed_publication"]["publication"] == 1

        # 2. Publish 12 worker publications (including multi-file nested directory pub #2 from w1).
        for fname in ("core.py", "gen.py", "run_gen.py", "verify.py"):
            _write_via_view(v1, f"dev/w1/{fname}", f"VAL = '{fname}'\n")
        assert publish(store, "w1", "w1: verified biped core + verifier").state == "published"

        for idx in range(2, 13):
            _write_via_view(v1, "solve.py", f"def step(x):\n    return x + {idx}\n")
            assert publish(store, "w1", f"iteration #{idx}", ["solve.py"]).state == "published"

        # Record a dead-end to confirm `--dead-ends` works on zero-arg `pf log` too.
        _write_via_view(v1, "solve.py", "def step(x):\n    return 1 / 0\n")
        assert discard(store, "w1", ["solve.py"], note="Zero division failed").discarded is True

        # 3. Default zero-arg `pf log` caps at 10 of 12, newest first, excluding bare dirs & seed #1.
        r_def = disp_w2.dispatch(["log"])
        assert r_def.exit_code == 0
        out = r_def.stdout
        assert "log: trunk publications (10 of 12, head #13, basis #1, 12 unsynced)" in out
        assert "#13 [w1," in out
        assert "#4 [w1," in out
        assert "#3 [w1," not in out
        assert "#2 [w1," not in out
        assert "(+2 earlier; run `pf log --all`)" in out
        assert "1 discarded attempts (run `pf log --dead-ends`)" in out
        assert "Run `pf sync`" in out
        assert "Run `pf log <path>[@vN]`" in out
        assert "Run `pf show <path@vN|dN|aN>`" in out

        # 4. `--limit 2` returns strictly 2 newest publications.
        r_lim = disp_w2.dispatch(["log", "--limit", "2", "--json"])
        assert r_lim.exit_code == 0
        lim_data = json.loads(r_lim.stdout)
        assert lim_data["total"] == 12
        assert lim_data["shown"] == 2
        assert lim_data["truncated"] is True
        assert [e["publication"] for e in lim_data["entries"]] == [13, 12]

        # 5. `--all` returns all 12 publications including pub #2 with 4 non-dir files (+1 preview).
        r_all = disp_w2.dispatch(["log", "--all"])
        assert r_all.exit_code == 0
        assert "#2 [w1," in r_all.stdout
        assert "4 files, unsynced] dev/w1/core.py, dev/w1/gen.py, dev/w1/run_gen.py (+1)" in r_all.stdout
        assert "w1: verified biped core + verifier" in r_all.stdout
        assert "earlier; run `pf log --all`" not in r_all.stdout

        # 6. `--dead-ends` on bare `pf log` lists dead-ends cleanly.
        r_de = disp_w2.dispatch(["log", "--limit", "2", "--dead-ends"])
        assert r_de.exit_code == 0
        assert "DEAD-ENDS:" in r_de.stdout
        assert "Zero division failed" in r_de.stdout

        # 7. Single-file `pf log <path>` preserves 100% backward compatibility (default limit 5).
        r_file = disp_w2.dispatch(["log", "solve.py"])
        assert r_file.exit_code == 0
        assert "log: solve.py (5 of 12 versions)" in r_file.stdout
        assert "1 discarded attempts (run `pf log solve.py --dead-ends`)" in r_file.stdout

        # 8. Usage errors return exit code 2 cleanly.
        assert disp_w2.dispatch(["log", "a.py", "b.py"]).exit_code == 2
        assert disp_w2.dispatch(["log", "--limit", "0"]).exit_code == 2
        assert disp_w2.dispatch(["log", "--bogus"]).exit_code == 2
    finally:
        store.close()


def test_c11_pf_binary_zero_arg_log_over_real_rpc_server(tmp_path: Path) -> None:
    """Verify the real static C11 `pf` binary forwards bare `pf log` cleanly over `PFRpcServer`."""
    build = subprocess.run(["make", "-C", str(NATIVE_DIR), "all"], capture_output=True, text=True, check=False)
    assert build.returncode == 0, f"make failed:\n{build.stdout}\n{build.stderr}"
    assert PF_BIN.is_file()

    store, _ = _make_store(tmp_path, {"solve.py": "def step(x):\n    return x\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")

        _write_via_view(v1, "solve.py", "def step(x):\n    return x + 7\n")
        assert publish(store, "w1", "bump step by 7", ["solve.py"]).state == "published"

        ws_w2 = tmp_path / "ws-w2"
        ws_w2.mkdir()
        runner_w2 = ValidationRunner(store, "w2", ws_w2, boundary=v2)
        disp_w2 = PFCliDispatcher(runner_w2)

        sock_path = tmp_path / "pf.sock"
        env = {
            **os.environ,
            PF_RPC_SOCK_ENV: str(sock_path),
            PF_SESSION_ENV: "w2",
        }
        with PFRpcServer(sock_path, session_dispatchers={"w2": disp_w2}):
            p_bare = subprocess.run([str(PF_BIN), "log"], cwd=ws_w2, env=env, capture_output=True, text=True, check=False)
            assert p_bare.returncode == 0, p_bare.stderr
            assert "log: trunk publications (1 of 1, head #2, basis #1, 1 unsynced)" in p_bare.stdout
            assert "#2 [w1," in p_bare.stdout
            assert "solve.py" in p_bare.stdout
            assert "bump step by 7" in p_bare.stdout

            p_json = subprocess.run(
                [str(PF_BIN), "log", "--limit", "5", "--json"],
                cwd=ws_w2,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert p_json.returncode == 0, p_json.stderr
            parsed = json.loads(p_json.stdout)
            assert parsed["mode"] == "trunk"
            assert parsed["total"] == 1
            assert parsed["entries"][0]["publication"] == 2

            p_file = subprocess.run(
                [str(PF_BIN), "log", "solve.py"],
                cwd=ws_w2,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert p_file.returncode == 0, p_file.stderr
            assert "log: solve.py (2 of 2 versions)" in p_file.stdout
    finally:
        store.close()
