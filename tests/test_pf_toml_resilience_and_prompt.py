"""Comprehensive tests for WP-1:
- Malformed `pf.toml` resilience (`Store.initialize`, `Store.resolve_policy`, `View.end_command`,
  direct FUSE write, atomic rename / `pf-fsop` path) + hot-reload recovery after fix
- `Store.validate_repo_policy()` & compact 1-line warning in `pf status` / `pf check` (text & JSON)
- Same-command `pf.toml` + scratch routing in `View.end_command()` (dirs, symlinks, dirty files,
  spilled large files, clean/renamed files, `.gitignore` semantics for pre-existing entries,
  and open-handle protection during mid-command `freeze_all()`) -> 0 rows in `versions`/`nodes`/`cas`/`pf_artifact_inputs`
- Real libfuse3 same-command shell test (`cat > pf.toml && mkdir -p .audit && ...`)
- Cross-session `w1` publish `pf.toml` -> `w2` `pf sync` hot-reload
- `pf --help` (`_TOP_HELP`) 2-line config note, symmetric PF/Git workspace prompts (< 60 chars), and Red Lines
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import stat
import subprocess
import tomllib
from pathlib import Path

import pytest

from pf_core.activity import ActivityRecorder
from pf_core.cli import _TOP_HELP, PFCliDispatcher
from pf_core.contracts import PolicySource, Tier
from pf_core.mount import MountedSession
from pf_core.observer import CommandObservation
from pf_core.policy import BUILTIN_TIER3_IGNORE, PolicyEngine, parse_pf_toml
from pf_core.publication import publish, sync
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_core.view import View
from pf_runner.git_runtime import build_git_workspace_prompt
from pf_runner.pf_runtime import build_pf_workspace_prompt

pytestmark = pytest.mark.real_stack


def _has_fuse3() -> bool:
    return bool(shutil.which("fusermount3")) and Path("/dev/fuse").exists()


def _make_store(
    tmp_path: Path,
    files: dict[str, str | bytes],
    *,
    host_task_toml: str | None = None,
) -> Store:
    seed = tmp_path / "seed"
    seed.mkdir(exist_ok=True)
    for rel, content in files.items():
        p = seed / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            p.write_bytes(content)
        else:
            p.write_text(content, encoding="utf-8")
    host_layer = (
        parse_pf_toml(host_task_toml, source=PolicySource.HOST_TASK, origin_label="host_task")
        if host_task_toml is not None
        else None
    )
    return Store.initialize(tmp_path / "store.sqlite3", seed, host_task_policy=host_layer)


def _write_file_view(view: View, relpath: str, data: str | bytes, *, freeze: bool = True) -> None:
    raw = data.encode("utf-8") if isinstance(data, str) else data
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
    if freeze and not view.in_command:
        view.freeze_all()


def _read_file_view(view: View, relpath: str) -> bytes:
    pid = os.getpid()
    fh = view.open(relpath, os.O_RDONLY, pid)
    try:
        size = int(view.node(fh=fh)["size"])
        return view.read(fh, size, 0, pid)
    finally:
        view.release(fh, pid)


def _count_cas_objects(store: Store) -> int:
    root = store.cas.root
    if not root.exists():
        return 0
    return sum(1 for p in root.rglob("*") if p.is_file())


# ---------------------------------------------------------------------------
# 1. Malformed `pf.toml` resilience across Store.initialize, resolve_policy,
#    CPR command, direct FUSE write, atomic rename (`pf-fsop`), + hot-reload
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bad_payload", "expected_exc"),
    [
        (b"[scratch\nignore = ['.audit/']\n", tomllib.TOMLDecodeError),
        (b'[scratch]\nignore = ".audit/"\n', ValueError),
        (b"[limits]\nmax_text_bytes = -5\n", ValueError),
        (b"\xff\xfe\x00invalid-utf8", UnicodeDecodeError),
    ],
)
def test_store_initialize_and_resolve_policy_resilient_to_malformed_pf_toml(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    bad_payload: bytes,
    expected_exc: type[BaseException],
) -> None:
    # `parse_pf_toml()` itself must stay strict so `tests/core/test_policy.py` stays green.
    with pytest.raises(expected_exc):
        parse_pf_toml(bad_payload, source=PolicySource.REPO_PF_TOML)

    host_toml = '[scratch]\nignore = ["host_tmp/"]\n'
    with caplog.at_level(logging.WARNING, logger="pf_core.store"):
        store = _make_store(
            tmp_path,
            {
                "pf.toml": bad_payload,
                "src/app.py": "print('ok')\n",
                "host_tmp/junk.txt": "ignored by host layer\n",
            },
            host_task_toml=host_toml,
        )
    try:
        assert any("pf.toml" in rec.message for rec in caplog.records)

        # Fallback policy preserves BUILTIN + HOST_TASK (host_tmp/ was treated as scratch, not seeded in SQLite).
        assert store.db.execute("SELECT COUNT(*) FROM versions WHERE path LIKE 'host_tmp%'").fetchone()[0] == 0
        assert store.db.execute("SELECT COUNT(*) FROM versions WHERE path = 'pf.toml'").fetchone()[0] == 1

        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="pf_core.store"):
            pol_trunk = store.resolve_policy()
        assert pol_trunk.classify_path("host_tmp/x.txt").tier == Tier.SCRATCH
        assert pol_trunk.classify_path("__pycache__/a.pyc").tier == Tier.SCRATCH
        assert pol_trunk.classify_path("src/app.py").tier == Tier.SOURCE
        assert any("pf.toml" in rec.message for rec in caplog.records)

        # `validate_repo_policy()` returns concise single-line error for trunk and dispatched session.
        err_trunk = store.validate_repo_policy()
        assert err_trunk is not None
        assert "\n" not in err_trunk
        assert "pf.toml" in err_trunk

        store.dispatch("w1", worker_id="w1")
        err_w1 = store.validate_repo_policy("w1")
        assert err_w1 == err_trunk
    finally:
        store.close()


def test_malformed_pf_toml_via_cpr_direct_and_atomic_rename_plus_hot_reload_and_cli_warnings(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    host_toml = '[scratch]\nignore = ["host_cache/"]\n'
    store = _make_store(
        tmp_path,
        {"src/app.py": "x = 1\n"},
        host_task_toml=host_toml,
    )
    try:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        runner = ValidationRunner(store, "w1", tmp_path, boundary=view)
        disp = PFCliDispatcher(runner)

        # Baseline: no `pf.toml` -> valid (`None`), no warning in `pf status` or `pf check`.
        assert store.validate_repo_policy("w1") is None
        st_clean = disp.dispatch(["status"])
        chk_clean = disp.dispatch(["check"])
        assert st_clean.exit_code == 0 and "WARNING:" not in st_clean.stdout
        assert chk_clean.exit_code == 0 and "WARNING:" not in chk_clean.stdout
        assert "policy_warning" not in json.loads(disp.dispatch(["status", "--json"]).stdout)
        assert "policy_warning" not in json.loads(disp.dispatch(["check", "--json"]).stdout)

        # Path A: Invalid TOML syntax written inside a CPR command window.
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            cid = view.begin_command("cmd-bad-syntax")
            _write_file_view(view, "pf.toml", "[scratch\nignore = ['.audit/']\n", freeze=False)
            res = view.end_command(cid)
        assert "pf.toml" in res.created_versions
        assert view.policy.classify_path("host_cache/a.log").tier == Tier.SCRATCH
        assert view.policy.classify_path(".audit/a.log").tier == Tier.SOURCE
        assert any("pf.toml" in r.message for r in caplog.records)

        err_msg = store.validate_repo_policy("w1")
        assert err_msg is not None and "invalid pf.toml:" in err_msg

        # `pf status` and `pf check` surface compact 1-line warning (text & JSON), preserving existing keys.
        st_bad = disp.dispatch(["status"])
        chk_bad = disp.dispatch(["check"])
        assert st_bad.exit_code == 0
        assert chk_bad.exit_code == 0
        st_warn_lines = [ln for ln in st_bad.stdout.splitlines() if ln.startswith("WARNING:")]
        chk_warn_lines = [ln for ln in chk_bad.stdout.splitlines() if ln.startswith("WARNING:")]
        assert len(st_warn_lines) == 1 and "invalid pf.toml:" in st_warn_lines[0]
        assert len(chk_warn_lines) == 1 and "invalid pf.toml:" in chk_warn_lines[0]

        st_json = json.loads(disp.dispatch(["status", "--json"]).stdout)
        chk_json = json.loads(disp.dispatch(["check", "--json"]).stdout)
        assert st_json["policy_warning"] == err_msg
        assert chk_json["policy_warning"] == err_msg
        assert st_json["session_id"] == "w1"
        assert "drafts" in st_json and "stale_artifacts" in chk_json

        # Path B: Wrong field type (`ignore` is a bare string, not a list) via direct FUSE write (outside CPR).
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            _write_file_view(view, "pf.toml", '[scratch]\nignore = ".audit/"\n', freeze=True)
        assert view.policy.classify_path("host_cache/b.log").tier == Tier.SCRATCH
        assert view.policy.classify_path(".audit/b.log").tier == Tier.SOURCE
        err_type = store.validate_repo_policy("w1")
        assert err_type is not None and "scratch.ignore" in err_type

        # Path C: Atomic `rename` (`pf-fsop` write-temp-then-rename path) with invalid UTF-8 bytes outside CPR.
        pid = os.getpid()
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            _write_file_view(view, ".pf.toml.tmp", b"\xff\xfe\x80\x81", freeze=True)
            view.rename(".pf.toml.tmp", "pf.toml", pid)
        assert view.policy.classify_path("host_cache/c.log").tier == Tier.SCRATCH
        assert store.validate_repo_policy("w1") is not None

        # Path D: Atomic `rename` (`pf-fsop`) with wrong type INSIDE CPR command window.
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            cid2 = view.begin_command("cmd-bad-rename")
            _write_file_view(view, ".pf.toml.tmp2", "[scratch]\nignore = 123\n", freeze=False)
            view.rename(".pf.toml.tmp2", "pf.toml", pid)
            view.end_command(cid2)
        assert view.policy.classify_path("host_cache/d.log").tier == Tier.SCRATCH
        assert store.validate_repo_policy("w1") is not None

        # Recovery: fix `pf.toml` via atomic rename -> immediate hot-reload & warnings vanish!
        _write_file_view(view, ".pf.toml.fixed", '[scratch]\nignore = [".audit/"]\n', freeze=True)
        view.rename(".pf.toml.fixed", "pf.toml", pid)

        assert store.validate_repo_policy("w1") is None
        assert view.policy.classify_path(".audit/recovered.txt").tier == Tier.SCRATCH
        assert view.policy.classify_path("host_cache/still_ok.txt").tier == Tier.SCRATCH

        st_ok = disp.dispatch(["status"])
        chk_ok = disp.dispatch(["check"])
        assert "WARNING:" not in st_ok.stdout
        assert "WARNING:" not in chk_ok.stdout
        assert "policy_warning" not in json.loads(disp.dispatch(["status", "--json"]).stdout)
        assert "policy_warning" not in json.loads(disp.dispatch(["check", "--json"]).stdout)

        # Creating a file under `.audit/` after recovery routes straight to scratch with 0 SQLite rows.
        _write_file_view(view, ".audit/after_fix.txt", "scratch!\n", freeze=True)
        assert (store.session_scratch_dir("w1") / ".audit" / "after_fix.txt").read_text() == "scratch!\n"
        assert store.db.execute("SELECT COUNT(*) FROM versions WHERE path LIKE '.audit%'").fetchone()[0] == 0
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 2. Same-command `pf.toml` + scratch routing (dirs, symlinks, dirty, spilled,
#    clean/renamed, `.gitignore` semantics, open handles during `freeze_all`)
# ---------------------------------------------------------------------------


def test_same_command_pf_toml_routes_all_new_scratch_entries_with_zero_db_or_cas_rows(tmp_path: Path) -> None:
    store = _make_store(
        tmp_path,
        {
            "src/app.py": "print('hello')\n",
            "src/move_me.txt": "moved-from-tracked\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        recorder = ActivityRecorder(store, "w1", boundary=view)
        pid = os.getpid()

        scope = recorder.begin_activity(
            'cat > pf.toml && mkdir -p .audit/sub && echo hi > .audit/sub/a.txt && ln -s a.txt .audit/sub/link',
            ".",
        )

        # 1. Create `pf.toml` ignoring `.audit/` inside the active CPR command.
        _write_file_view(view, "pf.toml", '[scratch]\nignore = [".audit/"]\n', freeze=False)

        # 2. Create nested scratch directories (`S_ISDIR`), small dirty text file,
        #    binary dirty file, large spilled file (> SPILL_THRESHOLD), symlink (`S_ISLNK`),
        #    and rename a clean pre-existing tracked file into `.audit/moved.txt`.
        view.create(".audit", stat.S_IFDIR | 0o755, pid)
        view.create(".audit/sub", stat.S_IFDIR | 0o755, pid)
        _write_file_view(view, ".audit/sub/note.txt", "audit-note\n", freeze=False)
        binary_payload = b"\x89PNG\r\n\x1a\n\x00\xff" + b"BIN" * 64
        _write_file_view(view, ".audit/sub/shot.png", binary_payload, freeze=False)
        large_payload = b"X" * (view.SPILL_THRESHOLD + 4096)
        _write_file_view(view, ".audit/sub/big.dat", large_payload, freeze=False)
        view.create(".audit/sub/link", stat.S_IFLNK | 0o777, pid, b"note.txt")
        view.rename("src/move_me.txt", ".audit/moved.txt", pid)

        # Finish activity with simulated trace events that mention the `.audit/` paths and `src/app.py` read.
        obs = CommandObservation(
            read_paths=("src/app.py", "src/move_me.txt"),
            write_paths=(
                "pf.toml",
                ".audit/sub/note.txt",
                ".audit/sub/shot.png",
                ".audit/sub/big.dat",
                ".audit/moved.txt",
            ),
        )
        act = recorder.finish_activity(scope, observation=obs, exit_code=0, duration_ms=10)

        # Verify all scratch items were materialized cleanly under `sessions/w1/scratch/.audit/`.
        sc_root = store.session_scratch_dir("w1")
        assert (sc_root / ".audit").is_dir()
        assert (sc_root / ".audit" / "sub").is_dir()
        assert (sc_root / ".audit" / "sub" / "note.txt").read_bytes() == b"audit-note\n"
        assert (sc_root / ".audit" / "sub" / "shot.png").read_bytes() == binary_payload
        assert (sc_root / ".audit" / "sub" / "big.dat").read_bytes() == large_payload
        assert (sc_root / ".audit" / "sub" / "link").is_symlink()
        assert os.readlink(sc_root / ".audit" / "sub" / "link") == "note.txt"
        assert (sc_root / ".audit" / "moved.txt").read_bytes() == b"moved-from-tracked\n"

        # Verify transparent POSIX access through `View`.
        assert ".audit" in view.children("/")
        assert view.children(".audit") == ["moved.txt", "sub"]
        assert view.children(".audit/sub") == ["big.dat", "link", "note.txt", "shot.png"]
        assert _read_file_view(view, ".audit/sub/note.txt") == b"audit-note\n"
        assert _read_file_view(view, ".audit/sub/shot.png") == binary_payload
        assert _read_file_view(view, ".audit/moved.txt") == b"moved-from-tracked\n"
        assert view.readlink(".audit/sub/link") == "note.txt"

        # Verify ZERO rows in `versions`, `nodes`, `changes`, `events`, `pf_activity_writes`,
        # `pf_activity_reads`, `pf_artifact_inputs`, and ZERO CAS objects for `.audit*`!
        assert store.db.execute("SELECT COUNT(*) FROM versions WHERE path LIKE '.audit%'").fetchone()[0] == 0
        assert store.db.execute("SELECT COUNT(*) FROM nodes WHERE path LIKE '.audit%'").fetchone()[0] == 0
        assert store.db.execute("SELECT COUNT(*) FROM changes WHERE path LIKE '.audit%'").fetchone()[0] == 0
        assert store.db.execute("SELECT COUNT(*) FROM events WHERE path LIKE '.audit%'").fetchone()[0] == 0
        assert (
            store.db.execute("SELECT COUNT(*) FROM pf_activity_writes WHERE path LIKE '.audit%'").fetchone()[0] == 0
        )
        assert store.db.execute("SELECT COUNT(*) FROM pf_activity_reads WHERE path LIKE '.audit%'").fetchone()[0] == 0
        assert (
            store.db.execute(
                "SELECT COUNT(*) FROM pf_artifact_inputs WHERE artifact_path LIKE '.audit%' OR input_path LIKE '.audit%'"
            ).fetchone()[0]
            == 0
        )
        assert (
            store.db.execute(
                "SELECT COUNT(*) FROM pf_artifact_input_groups WHERE input_path LIKE '.audit%'"
            ).fetchone()[0]
            == 0
        )
        assert _count_cas_objects(store) == 0

        # Meanwhile `pf.toml` itself IS tracked in Tier 1 and `src/move_me.txt` is deleted cleanly.
        assert store.db.execute("SELECT COUNT(*) FROM nodes WHERE session='w1' AND path='pf.toml'").fetchone()[0] == 1
        assert (
            store.db.execute("SELECT COUNT(*) FROM nodes WHERE session='w1' AND path='src/move_me.txt'").fetchone()[0]
            == 0
        )
        assert any(w.path == "pf.toml" for w in act.writes)
    finally:
        store.close()


def test_same_command_pf_toml_preserves_preexisting_tracked_entries_and_open_handles(tmp_path: Path) -> None:
    store = _make_store(
        tmp_path,
        {
            ".audit/preexisting.txt": "already-tracked\n",
            "src/app.py": "v = 1\n",
        },
    )
    try:
        store.dispatch("w1", worker_id="w1")
        view = View(store, "w1")
        pid = os.getpid()

        cid = view.begin_command("cmd-mixed")
        _write_file_view(view, "pf.toml", '[scratch]\nignore = [".audit/", "tmp/"]\n', freeze=False)

        # 1. Pre-existing tracked file (`pre is not None`) follows `.gitignore` semantics -> stays tracked.
        _write_file_view(view, ".audit/preexisting.txt", "updated-tracked\n", freeze=False)

        # 2. Brand-new closed scratch file under `tmp/` -> routed to scratch even during mid-command `freeze_all()`.
        view.create("tmp", stat.S_IFDIR | 0o755, pid)
        _write_file_view(view, "tmp/closed.txt", "closed-scratch\n", freeze=False)

        # 3. Brand-new file under `.audit/sub_open/live.txt` held OPEN during mid-command `freeze_all()`.
        view.create(".audit/sub_open", stat.S_IFDIR | 0o755, pid)
        open_fh = view.create(".audit/sub_open/live.txt", stat.S_IFREG | 0o644, pid)
        view.write(open_fh, b"part1-", 0, pid)

        # Trigger mid-command `freeze_all()` (as `pf status` does inside a compound shell command).
        view.freeze_all()

        # `tmp/closed.txt` was routed to scratch with 0 DB rows.
        assert (store.session_scratch_dir("w1") / "tmp" / "closed.txt").read_bytes() == b"closed-scratch\n"
        assert store.db.execute("SELECT COUNT(*) FROM versions WHERE path LIKE 'tmp%'").fetchone()[0] == 0

        # The open handle must remain 100% valid (no EBADF!) for further write/read/release.
        view.write(open_fh, b"part2\n", 6, pid)
        assert view.read(open_fh, 64, 0, pid) == b"part1-part2\n"
        view.release(open_fh, pid)

        view.end_command(cid)

        # Pre-existing `.audit/preexisting.txt` stayed tracked in SQLite.
        assert store.live_content("w1", ".audit/preexisting.txt") == b"updated-tracked\n"
        assert (
            store.db.execute("SELECT COUNT(*) FROM nodes WHERE session='w1' AND path='.audit/preexisting.txt'").fetchone()[
                0
            ]
            == 1
        )
        # Open handle file persisted cleanly without error.
        assert _read_file_view(view, ".audit/sub_open/live.txt") == b"part1-part2\n"
    finally:
        store.close()


@pytest.mark.skipif(not _has_fuse3(), reason="Linux fusermount3 / /dev/fuse unavailable")
def test_real_fuse_same_command_pf_toml_and_scratch_shell(tmp_path: Path) -> None:
    store = _make_store(tmp_path, {"README.md": "hello\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        mp = tmp_path / "mnt"
        mp.mkdir()
        with MountedSession(store.path, "w1", mp) as mounted:
            cid = mounted.begin_command("cmd-fuse-shell")
            proc = subprocess.run(
                [
                    "/bin/sh",
                    "-c",
                    (
                        "cat > pf.toml <<'EOF'\n"
                        "[scratch]\n"
                        'ignore = [".audit/"]\n'
                        "EOF\n"
                        "mkdir -p .audit/sub && "
                        "printf 'ok\\n' > .audit/sub/a.txt && "
                        "ln -s a.txt .audit/sub/link"
                    ),
                ],
                cwd=str(mp),
                capture_output=True,
                text=True,
                timeout=20.0,
                check=False,
            )
            assert proc.returncode == 0, proc.stderr
            mounted.end_command(cid)

            assert (mp / ".audit" / "sub" / "a.txt").read_text() == "ok\n"
            assert os.readlink(mp / ".audit" / "sub" / "link") == "a.txt"

        assert (store.session_scratch_dir("w1") / ".audit" / "sub" / "a.txt").read_text() == "ok\n"
        assert store.db.execute("SELECT COUNT(*) FROM versions WHERE path LIKE '.audit%'").fetchone()[0] == 0
        assert store.db.execute("SELECT COUNT(*) FROM nodes WHERE path LIKE '.audit%'").fetchone()[0] == 0
        assert _count_cas_objects(store) == 0
        assert store.db.execute("SELECT COUNT(*) FROM nodes WHERE session='w1' AND path='pf.toml'").fetchone()[0] == 1
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 3. Cross-session `w1` publish `pf.toml` -> `w2` `pf sync` hot-reload
# ---------------------------------------------------------------------------


def test_w1_publish_pf_toml_hot_reloads_on_w2_pf_sync(tmp_path: Path) -> None:
    store = _make_store(tmp_path, {"src/app.py": "x = 1\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
        v1 = View(store, "w1")
        v2 = View(store, "w2")

        # Initially `w2` does NOT ignore `.audit/`.
        assert v2.policy.classify_path(".audit/out.txt").tier == Tier.SOURCE

        # `w1` creates valid `pf.toml` and publishes to trunk.
        _write_file_view(v1, "pf.toml", '[scratch]\nignore = [".audit/"]\n', freeze=True)
        pub = publish(store, "w1", "Add repo pf.toml scratch ignore", boundary=v1)
        assert pub.state == "published"

        # `w2` runs `pf sync` (without manually calling `v2.reload_policy()`).
        disp_w2 = PFCliDispatcher(ValidationRunner(store, "w2", tmp_path, boundary=v2))
        r_sync = disp_w2.dispatch(["sync"])
        assert r_sync.exit_code == 0, r_sync.stdout

        # Next FUSE write on `w2` automatically hot-reloads `pf.toml` and routes `.audit/out.txt` to scratch!
        _write_file_view(v2, ".audit/out.txt", "peer-scratch\n", freeze=True)
        assert (store.session_scratch_dir("w2") / ".audit" / "out.txt").read_text() == "peer-scratch\n"
        assert store.db.execute("SELECT COUNT(*) FROM versions WHERE path LIKE '.audit%'").fetchone()[0] == 0
        assert v2.policy.classify_path(".audit/out.txt").tier == Tier.SCRATCH

        # Even if `w1` publishes a broken `pf.toml`, `w2` `pf sync` & `pf status` survive cleanly with warning.
        _write_file_view(v1, "pf.toml", "[scratch\nbroken\n", freeze=True)
        assert publish(store, "w1", "Broken pf.toml", boundary=v1).state == "published"
        res_sync = sync(store, "w2", boundary=v2)
        assert res_sync.state == "synced"
        st_w2 = disp_w2.dispatch(["status"])
        assert st_w2.exit_code == 0
        assert "WARNING: invalid pf.toml:" in st_w2.stdout
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 4. `pf --help`, symmetric workspace prompts, and Red Lines
# ---------------------------------------------------------------------------


def test_top_help_documents_repo_root_pf_toml_compactly(tmp_path: Path) -> None:
    store = _make_store(tmp_path, {"README.md": "hi\n"})
    try:
        store.dispatch("w1", worker_id="w1")
        disp = PFCliDispatcher(ValidationRunner(store, "w1", tmp_path))
        help_out = disp.dispatch(["--help"]).stdout
        assert help_out == _TOP_HELP

        tail_lines = [ln for ln in help_out.splitlines()[-2:]]
        assert len(tail_lines) == 2
        assert tail_lines[0] == "config:"
        assert "pf.toml" in tail_lines[1]
        assert '[scratch] ignore = ["..."]' in tail_lines[1]
        assert ".gitignore" in tail_lines[1]
    finally:
        store.close()


def test_symmetric_workspace_prompts_and_red_lines() -> None:
    pf_prompt = build_pf_workspace_prompt()
    git_prompt = build_git_workspace_prompt()

    # Exact structure: 4 lines, 3 bullets on both arms.
    pf_lines = pf_prompt.splitlines()
    git_lines = git_prompt.splitlines()
    assert len(pf_lines) == 4
    assert len(git_lines) == 4
    assert pf_prompt.count("\n- ") == 3
    assert git_prompt.count("\n- ") == 3

    # Symmetric ignore-file and test-tracking exposure.
    assert "`pf run --check -- <cmd>`" in pf_lines[2]
    assert pf_lines[3] == (
        '- Optional: `pf note <path> "<caveat>"` (per-file note, peer read/edit); '
        "`pf.toml` `[scratch] ignore`, `[tests] include`, "
        "`[shared] paths` (live-shared across workers on publish, no merge)."
    )
    assert git_lines[3].endswith("(use root `.gitignore` to ignore local scratch).")

    # Length symmetry < 60 chars.
    delta = abs(len(pf_prompt) - len(git_prompt))
    assert delta < 60, f"Prompt length delta must be < 60, got {delta} (pf={len(pf_prompt)}, git={len(git_prompt)})"

    # Zero mandatory / coercive words and zero task-specific wording.
    for text in (pf_prompt, git_prompt):
        lowered = text.lower()
        for coercive in ("must", "always", "required", "every publish", "every edit", "unlike", "scrolls off"):
            assert coercive not in lowered, f"coercive word {coercive!r} found in prompt"
        for task_specific in (".audit", "tmp/", "output/", ".probe", "solve.py", "rk4", "euler", "biped", "react"):
            assert task_specific not in lowered, f"task-specific word {task_specific!r} found in prompt"
        assert not re.search(r"\b(countdown|seconds? left|minutes? left|steps? left|turns? left)\b", text, re.I)

    # Red Line: never hardcode task-specific scratch directories into BUILTIN_TIER3_IGNORE.
    for forbidden in (".audit/", "tmp/", "output/", ".probe/"):
        assert forbidden not in BUILTIN_TIER3_IGNORE
    default_engine = PolicyEngine()
    for path in (".audit/a.txt", "tmp/a.txt", "output/a.txt", ".probe/a.txt"):
        assert default_engine.classify_path(path).tier != Tier.SCRATCH
