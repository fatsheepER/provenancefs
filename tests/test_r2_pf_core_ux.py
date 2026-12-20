"""Regression & integration tests for PF core UX:
- Same-path exact `peer_update` / `in_flight` gating & `pf status` `peer_overlapping_updates`
  (cross-file bare-symbol heuristic matching removed in R5 per VISION.md)
- AXI-compliant zero-arg `pf log [--limit N] [--all] [--dead-ends] [--json]`
  including end-to-end invocation via the C11 static `native/build/pf` binary over `PFRpcServer`.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path

import pytest

from pf_core.cli import PFCliDispatcher
from pf_core.contracts import PF_RPC_SOCK_ENV, PF_SESSION_ENV, PassiveNoticeKind
from pf_core.dead_ends import discard
from pf_core.publication import publish, sync
from pf_core.queries import (
    FileQueries,
    is_pure_control_plane_command,
)
from pf_core.rpc import PFRpcServer
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_core.view import View

pytestmark = pytest.mark.real_stack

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
# Same-path exact `peer_update` / `in_flight` gating & anti-heuristic guarantees
# ---------------------------------------------------------------------------


def test_same_path_in_flight_to_peer_update_and_no_cross_file_symbol_false_positives(tmp_path: Path) -> None:
    """R5 anti-heuristic: bare symbol overlap across different files never fires passive notices; same-path does."""
    store, _ = _make_store(tmp_path, {"README.md": "# biped task\n", "verify.py": "def load(path):\n    return path\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        store.dispatch("w3", worker_id="w3")
        v1 = View(store, "w1")
        v2 = View(store, "w2")
        q2 = FileQueries(store, "w2")
        q3 = FileQueries(store, "w3")

        # 1. w1 drafts dev/w1/verify.py (different path) while w2 drafts verify_submission.py sharing symbol `load`.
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

        # Cross-file bare-symbol overlap MUST NOT fire `in_flight`!
        ctx_cross_inf = q2.on_file_touch("verify_submission.py", op="write")
        assert ctx_cross_inf.is_empty

        # 2. w1 publishes dev/w1/verify.py -> cross-file symbol overlap MUST NOT fire `peer_update` either!
        p2 = publish(store, "w1", "w1: verified replica verifier", ["dev/w1/verify.py"])
        assert p2.state == "published"
        assert p2.publication == 2
        assert q2.on_file_touch("verify_submission.py", op="read").is_empty

        # 3. Same-path `in_flight` -> `publish` -> `peer_update` works cleanly and deduplicates one-shot.
        _write_via_view(v1, "verify.py", f"def load(path):\n    # {secret_draft}\n    return str(path)\n")
        ctx_inf = q2.on_file_touch("verify.py", op="read")
        inf = [n for n in ctx_inf.notices if n.kind == PassiveNoticeKind.IN_FLIGHT]
        assert len(inf) == 1
        assert "verify.py" in inf[0].line
        assert secret_draft not in ctx_inf.text

        p3 = publish(store, "w1", "normalize path in load", ["verify.py"])
        assert p3.state == "published"
        assert p3.publication == 3

        ctx_pub1 = q2.on_file_touch("verify.py", op="read")
        peer_up = [n for n in ctx_pub1.notices if n.kind == PassiveNoticeKind.PEER_UPDATE]
        assert len(peer_up) == 1
        assert "! peer update: verify.py@v2 [w1, pub #3]" in peer_up[0].line
        assert "normalize path in load" in peer_up[0].line

        # Second touch is strictly deduplicated.
        assert q2.on_file_touch("verify.py", op="write").is_empty

        # 4. After w3 runs `pf sync`, w3 is at basis == head -> NO stale peer_update notice!
        assert sync(store, "w3").state == "synced"
        ctx_w3 = q3.on_file_touch("verify.py", op="read")
        assert not [n for n in ctx_w3.notices if n.kind == PassiveNoticeKind.PEER_UPDATE]

        # 5. A new worker dispatched AFTER pub #3 does NOT get stale peer_update for pub #3.
        store.dispatch("w4", worker_id="w4")
        ctx_w4 = FileQueries(store, "w4").on_file_touch("verify.py", op="read")
        assert not [n for n in ctx_w4.notices if n.kind == PassiveNoticeKind.PEER_UPDATE]
    finally:
        store.close()


def test_cross_file_symbol_overlap_suppressed_across_all_paths_and_status(tmp_path: Path) -> None:
    """`pf status` surfaces exact-path peer updates and collapses unrelated cross-file peer files to `run pf log`."""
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

        # w1 updates shared.py (exact path), publishes dev/w1/core.py (different path sharing symbols), and edits unrelated.py.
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
        assert "PEER UPDATES (2):" in out
        assert "shared.py@v2 [w1, pub #2]" in out
        assert "dev/w1/core.py" not in out
        assert "+2 other unsynced peer file(s); run pf log" in out
        assert "unrelated.py" not in out

        # Verify JSON structure: ONLY exact-path match (`shared.py`), other 2 collapsed into `other_peer_updates_count`.
        resp_json = disp_w2.dispatch(["status", "--json"])
        assert resp_json.exit_code == 0
        payload = json.loads(resp_json.stdout)
        pu = payload["peer_updates"]
        assert [p["path"] for p in pu] == ["shared.py"]
        assert pu[0]["matched_by"] == "path"
        assert payload["other_peer_updates_count"] == 2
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
