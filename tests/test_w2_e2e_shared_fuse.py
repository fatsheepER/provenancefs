"""Wave 2 cross-component real Linux libfuse3 end-to-end acceptance suite (NOTE-500 §4.9(3) & §4.8).

Exercises ALL 7 end-to-end scenarios across dual concurrent real `MountedSession`s (`w1`, `w2`)
wired with real `mount-ctl.sock` `on_policy_published` reload broadcasts, real `PFCliDispatcher`
/ `ValidationRunner` / `publish` / `sync` / `discard` / `reconcile` / `FileQueries` /
`StalenessEngine`, real `sqlite3` WAL, and real static C11 `native/build/pf-fsop` — ZERO mocks
and ZERO skipped tests:

1. Dynamic Promote & Zero-Sync Peer Visibility
2. Option A Peer Draft Blocking & Recovery (both `pf discard` and `pf publish`)
3. True Concurrent SQLite WAL Across Live Mounts
4. Concurrent Shared Log `O_APPEND` & Full Denoising
5. POSIX + `pf-fsop` + File-Glob First-Create Boundary (§4.8)
6. Demote Round-Trip With Uncheckpointed SQLite WAL
7. Unpublished Draft `pf.toml` Isolation
"""

from __future__ import annotations

import errno
import json
import os
import shutil
import sqlite3
import stat
import subprocess
import threading
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from pf_core.cli import PFCliDispatcher
from pf_core.mount import MountedSession, send_control_request
from pf_core.queries import FileQueries
from pf_core.staleness import StalenessEngine
from pf_core.store import Store
from pf_core.validation import ValidationRunner
from pf_core.view import SHARED_CREATE_INODE_BASE, SHARED_INODE_BASE

pytestmark = pytest.mark.real_stack

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "native"
FSOP_BIN = NATIVE_DIR / "build" / "pf-fsop"

PENDING_SHARED_HINT = (
    'pending [shared] change in pf.toml (run pf publish pf.toml -m "..." to activate workspace-wide)'
)


def _assert_fuse3_available() -> None:
    assert shutil.which("fusermount3"), "fusermount3 must be installed for real libfuse3 tests"
    assert Path("/dev/fuse").exists(), "/dev/fuse must exist for real libfuse3 tests"


@pytest.fixture(scope="module", autouse=True)
def _ensure_pf_fsop_binary() -> Path:
    """Ensure the real static C11 `native/build/pf-fsop` binary exists."""
    if not FSOP_BIN.is_file():
        proc = subprocess.run(
            ["make", "-C", str(NATIVE_DIR), "build/pf-fsop"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"failed to build pf-fsop:\n{proc.stdout}\n{proc.stderr}"
    assert FSOP_BIN.is_file() and os.access(FSOP_BIN, os.X_OK), f"missing executable {FSOP_BIN}"
    return FSOP_BIN


def _create_sqlite_db(
    db_file: Path,
    rows: Sequence[tuple[int, str]],
    *,
    wal_mode: bool = True,
) -> Path:
    """Create a real SQLite database file (optionally in persistent WAL journal mode)."""
    db_file.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_file), timeout=30.0)
    try:
        if wal_mode:
            mode = conn.execute("PRAGMA journal_mode=WAL").fetchone()[0]
            assert str(mode).lower() == "wal"
        conn.execute(
            "CREATE TABLE items (id INTEGER PRIMARY KEY, label TEXT NOT NULL)"
        )
        conn.executemany("INSERT INTO items(id, label) VALUES(?, ?)", rows)
        conn.commit()
        if wal_mode:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()
    # Ensure no transient companion files remain in the seed tree before Store.initialize.
    for suffix in ("-wal", "-shm", "-journal"):
        companion = db_file.parent / f"{db_file.name}{suffix}"
        companion.unlink(missing_ok=True)
    return db_file


def _init_dual_session_store(
    tmp_path: Path,
    *,
    seed_files: dict[str, str | bytes] | None = None,
    seed_dbs: dict[str, tuple[Sequence[tuple[int, str]], bool]] | None = None,
    pf_toml: str | None = None,
) -> Path:
    """Seed a repository and initialize a real Store with two sessions (`w1`, `w2`)."""
    seed = tmp_path / "seed"
    seed.mkdir(parents=True, exist_ok=True)
    (seed / "src").mkdir(exist_ok=True)
    (seed / "src" / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    (seed / "output").mkdir(exist_ok=True)
    if pf_toml is not None:
        (seed / "pf.toml").write_text(pf_toml, encoding="utf-8")
    for rel, content in (seed_files or {}).items():
        target = seed / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_text(content, encoding="utf-8")
    for rel, (rows, wal_mode) in (seed_dbs or {}).items():
        _create_sqlite_db(seed / rel, rows, wal_mode=wal_mode)

    db_path = tmp_path / "pf-state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="w2-e2e-shared-fuse")
    try:
        store.dispatch("w1", worker_id="w1")
        store.dispatch("w2", worker_id="w2")
    finally:
        store.close()
    return db_path


def _make_reload_broadcaster(
    mounts: Sequence[MountedSession],
    log: list[tuple[str, dict[str, object]]],
) -> Callable[[], None]:
    """Build a real `on_policy_published` callback broadcasting `reload_policy` over `mount-ctl.sock`."""

    def _broadcast() -> None:
        for mounted in mounts:
            resp = send_control_request(
                mounted.control_sock,
                {"op": "reload_policy"},
                timeout=2.0,
            )
            assert resp.get("ok") is True, f"reload_policy failed on {mounted.session}: {resp!r}"
            log.append((mounted.session, resp))

    return _broadcast


def _make_cli(
    store: Store,
    mounted: MountedSession,
    *,
    on_policy_published: Callable[[], None] | None = None,
) -> PFCliDispatcher:
    runner = ValidationRunner(store, mounted.session, mounted.mountpoint, boundary=mounted)
    return PFCliDispatcher(runner, on_policy_published=on_policy_published)


def _run_fsop(
    args: list[str],
    *,
    cwd: Path,
    shared_dir: Path,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PF_SHARED_DIR"] = str(shared_dir)
    return subprocess.run(
        [str(FSOP_BIN), *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=check,
    )


# ---------------------------------------------------------------------------
# 1. Dynamic Promote & Zero-Sync Peer Visibility
# ---------------------------------------------------------------------------


def test_e2e_1_dynamic_promote_and_zero_sync_peer_visibility(tmp_path: Path) -> None:
    _assert_fuse3_available()
    db_path = _init_dual_session_store(
        tmp_path,
        seed_files={"README.md": "hello\n"},
        seed_dbs={"data/erp.db": ([(1, "seed-erp-row")], True)},
    )

    mnt1 = tmp_path / "mnt-w1"
    mnt2 = tmp_path / "mnt-w2"
    broadcast_log: list[tuple[str, dict[str, object]]] = []

    with (
        MountedSession(db_path, "w1", mnt1, allow_other=False) as mounted1,
        MountedSession(db_path, "w2", mnt2, allow_other=False) as mounted2,
        Store(db_path) as store,
    ):
        broadcast = _make_reload_broadcaster((mounted1, mounted2), broadcast_log)
        cli1 = _make_cli(store, mounted1, on_policy_published=broadcast)
        cli2 = _make_cli(store, mounted2, on_policy_published=broadcast)

        # Pre-promote: data/erp.db is a regular tracked FUSE file on both mounts; output/audit.log does not exist.
        assert stat.S_ISREG(os.lstat(mnt1 / "data" / "erp.db").st_mode)
        assert stat.S_ISREG(os.lstat(mnt2 / "data" / "erp.db").st_mode)
        assert not (mnt2 / "output" / "audit.log").exists()
        assert not store.shared_dir.exists()

        # w1 locally creates an uncommitted draft output/audit.log and writes pf.toml promoting both paths.
        (mnt1 / "output" / "audit.log").write_text("w1-draft-line-1\n", encoding="utf-8")
        (mnt1 / "pf.toml").write_text(
            '[shared]\npaths = ["data/erp.db", "output/audit.log"]\n',
            encoding="utf-8",
        )
        # Before publish, w2 still cannot see w1's local draft.
        assert not (mnt2 / "output" / "audit.log").exists()

        # w1 publishes pf.toml via PFCliDispatcher with real mount-ctl.sock reload broadcast.
        pub_res = cli1.dispatch(["publish", "pf.toml", "-m", "enable shared"])
        assert pub_res.exit_code == 0, pub_res.stdout
        assert [sess for sess, _ in broadcast_log] == ["w1", "w2"]

        # Verify w1's local output/audit.log draft was smoothly promoted and cleaned from w1 drafts/nodes.
        shared_audit = store.shared_file_path("output/audit.log")
        shared_erp = store.shared_file_path("data/erp.db")
        assert shared_audit.read_text(encoding="utf-8") == "w1-draft-line-1\n"
        assert shared_erp.is_file()

        assert FileQueries(store, "w1").diff_drafts()["changes"] == []
        assert (
            store.db.execute(
                "SELECT COUNT(*) FROM changes WHERE session = 'w1' AND path = 'output/audit.log'"
            ).fetchone()[0]
            == 0
        )
        assert (
            store.db.execute(
                "SELECT COUNT(*) FROM nodes WHERE session = 'w1' AND path = 'output/audit.log'"
            ).fetchone()[0]
            == 0
        )
        st1 = json.loads(cli1.dispatch(["status", "--json"]).stdout)
        assert st1["drafts"] == []
        assert st1["shared_patterns"] == ["data/erp.db", "output/audit.log"]
        assert st1["pending_shared_change"] is False

        # Verify w2 did NOT call pf sync (still at basis #1 < trunk head #2) and did NOT remount,
        # yet IMMEDIATELY sees BOTH shared paths as virtual symlinks pointing into store.shared_dir!
        w2_basis = int(store.session("w2")["basis"])
        trunk_head = int(store.db.execute("SELECT MAX(id) FROM publications").fetchone()[0])
        assert w2_basis == 1
        assert trunk_head == 2

        for mnt in (mnt1, mnt2):
            st_erp = os.lstat(mnt / "data" / "erp.db")
            st_log = os.lstat(mnt / "output" / "audit.log")
            assert stat.S_ISLNK(st_erp.st_mode)
            assert stat.S_ISLNK(st_log.st_mode)
            assert os.readlink(mnt / "data" / "erp.db") == str(shared_erp)
            assert os.readlink(mnt / "output" / "audit.log") == str(shared_audit)

        # Peer w2 immediately reads w1's promoted audit.log and queries data/erp.db live without pf sync.
        assert (mnt2 / "output" / "audit.log").read_text(encoding="utf-8") == "w1-draft-line-1\n"
        c2 = sqlite3.connect(mnt2 / "data" / "erp.db", timeout=30.0)
        try:
            assert str(c2.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"
            assert c2.execute("SELECT id, label FROM items ORDER BY id").fetchall() == [
                (1, "seed-erp-row")
            ]
            c2.execute("INSERT INTO items(id, label) VALUES(2, 'live-from-w2-no-sync')")
            c2.commit()
        finally:
            c2.close()

        # Live bidirectional visibility with zero pf sync.
        with (mnt1 / "output" / "audit.log").open("a", encoding="utf-8") as fp:
            fp.write("w1-live-line-2\n")
        assert (mnt2 / "output" / "audit.log").read_text(encoding="utf-8") == (
            "w1-draft-line-1\nw1-live-line-2\n"
        )
        c1 = sqlite3.connect(mnt1 / "data" / "erp.db", timeout=30.0)
        try:
            assert c1.execute("SELECT id, label FROM items ORDER BY id").fetchall() == [
                (1, "seed-erp-row"),
                (2, "live-from-w2-no-sync"),
            ]
        finally:
            c1.close()

        # Even before sync, w2 status reports active SHARED patterns and zero drafts on shared paths.
        st2 = json.loads(cli2.dispatch(["status", "--json"]).stdout)
        assert st2["shared_patterns"] == ["data/erp.db", "output/audit.log"]
        assert st2["drafts"] == []


# ---------------------------------------------------------------------------
# 2. Option A Peer Draft Blocking & Recovery (`pf discard` AND `pf publish`)
# ---------------------------------------------------------------------------


def test_e2e_2_option_a_peer_draft_blocking_and_both_recoveries(tmp_path: Path) -> None:
    _assert_fuse3_available()
    db_path = _init_dual_session_store(
        tmp_path,
        seed_files={"output/audit.log": "trunk-audit-v1\n"},
        seed_dbs={"data/mes.db": ([(1, "mes-seed")], False)},
    )

    mnt1 = tmp_path / "mnt-w1"
    mnt2 = tmp_path / "mnt-w2"
    broadcast_log: list[tuple[str, dict[str, object]]] = []

    with (
        MountedSession(db_path, "w1", mnt1, allow_other=False) as mounted1,
        MountedSession(db_path, "w2", mnt2, allow_other=False) as mounted2,
        Store(db_path) as store,
    ):
        broadcast = _make_reload_broadcaster((mounted1, mounted2), broadcast_log)
        cli1 = _make_cli(store, mounted1, on_policy_published=broadcast)
        cli2 = _make_cli(store, mounted2, on_policy_published=broadcast)

        # ---- Recovery path (a): peer w2 dirty draft on output/audit.log -> blocked -> w2 discards -> succeeds ----
        (mnt2 / "output" / "audit.log").write_text("w2-uncommitted-audit\n", encoding="utf-8")
        (mnt1 / "pf.toml").write_text(
            '[shared]\npaths = ["output/audit.log"]\n',
            encoding="utf-8",
        )
        head_before = int(store.db.execute("SELECT MAX(id) FROM publications").fetchone()[0])

        blocked_a = cli1.dispatch(["publish", "pf.toml", "-m", "promote audit.log"])
        assert blocked_a.exit_code == 1
        assert "cannot promote to [shared]: uncommitted peer drafts block activation:" in blocked_a.stdout
        assert "w2 (output/audit.log)" in blocked_a.stdout
        assert int(store.db.execute("SELECT MAX(id) FROM publications").fetchone()[0]) == head_before
        assert not store.shared_dir.exists()
        assert broadcast_log == []

        # w2 discards its local draft on output/audit.log via PFCliDispatcher.
        disc_res = cli2.dispatch(
            ["discard", "output/audit.log", "-m", "drop draft before shared promote"]
        )
        assert disc_res.exit_code == 0, disc_res.stdout

        # w1 retries pf publish pf.toml -> succeeds atomically!
        ok_a = cli1.dispatch(["publish", "pf.toml", "-m", "promote audit.log"])
        assert ok_a.exit_code == 0, ok_a.stdout
        assert [sess for sess, _ in broadcast_log] == ["w1", "w2"]
        assert store.shared_file_path("output/audit.log").read_text(encoding="utf-8") == "trunk-audit-v1\n"
        assert stat.S_ISLNK(os.lstat(mnt1 / "output" / "audit.log").st_mode)
        assert stat.S_ISLNK(os.lstat(mnt2 / "output" / "audit.log").st_mode)

        # ---- Recovery path (b): peer w2 dirty draft on data/mes.db -> blocked -> w2 publishes -> succeeds ----
        broadcast_log.clear()
        mes_conn = sqlite3.connect(mnt2 / "data" / "mes.db", timeout=30.0)
        try:
            mes_conn.execute("INSERT INTO items(id, label) VALUES(2, 'w2-published-mes-row')")
            mes_conn.commit()
        finally:
            mes_conn.close()

        (mnt1 / "pf.toml").write_text(
            '[shared]\npaths = ["output/audit.log", "data/mes.db"]\n',
            encoding="utf-8",
        )
        head_before_b = int(store.db.execute("SELECT MAX(id) FROM publications").fetchone()[0])

        blocked_b = cli1.dispatch(["publish", "pf.toml", "-m", "promote mes.db"])
        assert blocked_b.exit_code == 1
        assert "cannot promote to [shared]: uncommitted peer drafts block activation:" in blocked_b.stdout
        assert "w2 (data/mes.db)" in blocked_b.stdout
        assert int(store.db.execute("SELECT MAX(id) FROM publications").fetchone()[0]) == head_before_b
        assert not store.shared_file_path("data/mes.db").exists()
        assert broadcast_log == []

        # w2 publishes its data/mes.db update to trunk via PFCliDispatcher.
        pub_w2 = cli2.dispatch(["publish", "data/mes.db", "-m", "publish mes.db update"])
        assert pub_w2.exit_code == 0, pub_w2.stdout
        assert broadcast_log == []

        # w1 retries pf publish pf.toml -> succeeds atomically with w2's published content promoted!
        ok_b = cli1.dispatch(["publish", "pf.toml", "-m", "promote mes.db"])
        assert ok_b.exit_code == 0, ok_b.stdout
        assert [sess for sess, _ in broadcast_log] == ["w1", "w2"]
        assert store.shared_file_path("data/mes.db").is_file()
        assert stat.S_ISLNK(os.lstat(mnt1 / "data" / "mes.db").st_mode)
        assert stat.S_ISLNK(os.lstat(mnt2 / "data" / "mes.db").st_mode)

        for mnt in (mnt1, mnt2):
            chk = sqlite3.connect(mnt / "data" / "mes.db", timeout=30.0)
            try:
                assert chk.execute("SELECT id, label FROM items ORDER BY id").fetchall() == [
                    (1, "mes-seed"),
                    (2, "w2-published-mes-row"),
                ]
                assert chk.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            finally:
                chk.close()


# ---------------------------------------------------------------------------
# 3. True Concurrent SQLite WAL Across Live Mounts
# ---------------------------------------------------------------------------


def test_e2e_3_true_concurrent_sqlite_wal_across_live_mounts(tmp_path: Path) -> None:
    _assert_fuse3_available()
    db_path = _init_dual_session_store(
        tmp_path,
        seed_dbs={"data/erp.db": ([(0, "seed")], True)},
    )

    mnt1 = tmp_path / "mnt-w1"
    mnt2 = tmp_path / "mnt-w2"
    broadcast_log: list[tuple[str, dict[str, object]]] = []

    with (
        MountedSession(db_path, "w1", mnt1, allow_other=False) as mounted1,
        MountedSession(db_path, "w2", mnt2, allow_other=False) as mounted2,
        Store(db_path) as store,
    ):
        broadcast = _make_reload_broadcaster((mounted1, mounted2), broadcast_log)
        cli1 = _make_cli(store, mounted1, on_policy_published=broadcast)

        # Dynamically promote data/erp.db via pf publish + reload broadcast.
        (mnt1 / "pf.toml").write_text('[shared]\npaths = ["data/erp.db"]\n', encoding="utf-8")
        pub_res = cli1.dispatch(["publish", "pf.toml", "-m", "promote erp.db"])
        assert pub_res.exit_code == 0, pub_res.stdout
        assert [sess for sess, _ in broadcast_log] == ["w1", "w2"]
        assert stat.S_ISLNK(os.lstat(mnt1 / "data" / "erp.db").st_mode)
        assert stat.S_ISLNK(os.lstat(mnt2 / "data" / "erp.db").st_mode)

        # Open persistent sqlite3.connect handles on BOTH mounts (NO reconnecting!).
        conn1 = sqlite3.connect(mnt1 / "data" / "erp.db", timeout=30.0, isolation_level=None)
        conn2 = sqlite3.connect(mnt2 / "data" / "erp.db", timeout=30.0, isolation_level=None)
        try:
            conn1.execute("PRAGMA busy_timeout=30000")
            conn2.execute("PRAGMA busy_timeout=30000")
            assert str(conn1.execute("PRAGMA journal_mode=WAL").fetchone()[0]).lower() == "wal"
            assert str(conn2.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"
            conn1.execute("PRAGMA synchronous=NORMAL")
            conn2.execute("PRAGMA synchronous=NORMAL")

            # Interleaved deterministic BEGIN IMMEDIATE + INSERT + COMMIT + immediate cross-mount SELECT.
            for seq in range(1, 26):
                w1_id = 100 + seq
                conn1.execute("BEGIN IMMEDIATE")
                conn1.execute("INSERT INTO items(id, label) VALUES(?, ?)", (w1_id, f"w1-{seq}"))
                conn1.execute("COMMIT")
                assert conn2.execute("SELECT label FROM items WHERE id=?", (w1_id,)).fetchone() == (
                    f"w1-{seq}",
                )

                w2_id = 200 + seq
                conn2.execute("BEGIN IMMEDIATE")
                conn2.execute("INSERT INTO items(id, label) VALUES(?, ?)", (w2_id, f"w2-{seq}"))
                conn2.execute("COMMIT")
                assert conn1.execute("SELECT label FROM items WHERE id=?", (w2_id,)).fetchone() == (
                    f"w2-{seq}",
                )

            # Concurrent multi-threaded writers across both mounts simultaneously.
            errors: list[BaseException] = []
            barrier = threading.Barrier(4)

            def _concurrent_writer(db_target: Path, base_id: int, tag: str) -> None:
                c = sqlite3.connect(db_target, timeout=30.0, isolation_level=None)
                try:
                    c.execute("PRAGMA busy_timeout=30000")
                    barrier.wait(timeout=10.0)
                    for idx in range(40):
                        c.execute("BEGIN IMMEDIATE")
                        c.execute(
                            "INSERT INTO items(id, label) VALUES(?, ?)",
                            (base_id + idx, f"{tag}-{idx}"),
                        )
                        c.execute("COMMIT")
                except BaseException as exc:  # pragma: no cover - captured for assertion
                    errors.append(exc)
                finally:
                    c.close()

            threads = [
                threading.Thread(target=_concurrent_writer, args=(mnt1 / "data" / "erp.db", 1000, "m1a")),
                threading.Thread(target=_concurrent_writer, args=(mnt1 / "data" / "erp.db", 2000, "m1b")),
                threading.Thread(target=_concurrent_writer, args=(mnt2 / "data" / "erp.db", 3000, "m2a")),
                threading.Thread(target=_concurrent_writer, args=(mnt2 / "data" / "erp.db", 4000, "m2b")),
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=30.0)
                assert not t.is_alive(), "concurrent WAL writer thread deadlocked"
            assert errors == []

            expected_total = 1 + 50 + 160
            assert conn1.execute("SELECT COUNT(*) FROM items").fetchone()[0] == expected_total
            assert conn2.execute("SELECT COUNT(*) FROM items").fetchone()[0] == expected_total
            assert str(conn1.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"
            assert str(conn2.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"
            assert conn1.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            assert conn2.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        finally:
            conn1.close()
            conn2.close()


# ---------------------------------------------------------------------------
# 4. Concurrent Shared Log `O_APPEND` & Full Denoising
# ---------------------------------------------------------------------------


def test_e2e_4_concurrent_shared_log_o_append_and_full_denoising(tmp_path: Path) -> None:
    _assert_fuse3_available()
    db_path = _init_dual_session_store(
        tmp_path,
        seed_files={"output/audit.log": "header:0000\n"},
    )

    mnt1 = tmp_path / "mnt-w1"
    mnt2 = tmp_path / "mnt-w2"
    broadcast_log: list[tuple[str, dict[str, object]]] = []

    with (
        MountedSession(db_path, "w1", mnt1, allow_other=False) as mounted1,
        MountedSession(db_path, "w2", mnt2, allow_other=False) as mounted2,
        Store(db_path) as store,
    ):
        broadcast = _make_reload_broadcaster((mounted1, mounted2), broadcast_log)
        cli1 = _make_cli(store, mounted1, on_policy_published=broadcast)
        cli2 = _make_cli(store, mounted2, on_policy_published=broadcast)

        (mnt1 / "pf.toml").write_text('[shared]\npaths = ["output/audit.log"]\n', encoding="utf-8")
        pub_res = cli1.dispatch(["publish", "pf.toml", "-m", "share audit.log"])
        assert pub_res.exit_code == 0, pub_res.stdout
        assert [sess for sess, _ in broadcast_log] == ["w1", "w2"]

        # Sync w2 so both sessions are cleanly at trunk head #2 before checking full denoising.
        sync_res = cli2.dispatch(["sync"])
        assert sync_res.exit_code == 0, sync_res.stdout

        # Concurrent high-frequency O_APPEND from both live mounts.
        log1 = mnt1 / "output" / "audit.log"
        log2 = mnt2 / "output" / "audit.log"
        per_worker = 250
        barrier = threading.Barrier(2)
        errors: list[BaseException] = []

        def _append_burst(target: Path, tag: str) -> None:
            try:
                barrier.wait(timeout=10.0)
                for idx in range(per_worker):
                    fd = os.open(target, os.O_WRONLY | os.O_APPEND)
                    try:
                        os.write(fd, f"{tag}:{idx:04d}\n".encode("ascii"))
                    finally:
                        os.close(fd)
            except BaseException as exc:  # pragma: no cover - captured for assertion
                errors.append(exc)

        t1 = threading.Thread(target=_append_burst, args=(log1, "w1"))
        t2 = threading.Thread(target=_append_burst, args=(log2, "w2"))
        t1.start()
        t2.start()
        t1.join(timeout=30.0)
        t2.join(timeout=30.0)
        assert not t1.is_alive() and not t2.is_alive()
        assert errors == []

        # Verify zero lost or corrupted lines across both mounts and store.shared_dir.
        lines1 = log1.read_text(encoding="utf-8").splitlines()
        lines2 = log2.read_text(encoding="utf-8").splitlines()
        host_lines = store.shared_file_path("output/audit.log").read_text(encoding="utf-8").splitlines()
        assert lines1 == lines2 == host_lines
        expected = (
            {"header:0000"}
            | {f"w1:{i:04d}" for i in range(per_worker)}
            | {f"w2:{i:04d}" for i in range(per_worker)}
        )
        assert len(lines1) == 1 + 2 * per_worker
        assert set(lines1) == expected

        # Verify full denoising via pf status (text & JSON), FileQueries, and StalenessEngine on BOTH mounts!
        for session_id, cli in (("w1", cli1), ("w2", cli2)):
            text_res = cli.dispatch(["status"])
            assert text_res.exit_code == 0, text_res.stdout
            assert "SHARED: output/audit.log" in text_res.stdout.splitlines()
            assert "CONFLICTS" not in text_res.stdout
            assert "IN-FLIGHT" not in text_res.stdout
            assert "PEER UPDATES" not in text_res.stdout
            assert "drafts: 0 | stale_artifacts: 0 | stale_tests: 0" in text_res.stdout

            j = json.loads(cli.dispatch(["status", "--json"]).stdout)
            assert j["shared_patterns"] == ["output/audit.log"]
            assert j["pending_shared_change"] is False
            assert j["drafts"] == []
            assert j["in_flight_peers"] == []
            assert j["peer_updates"] == []
            assert j["other_peer_updates_count"] == 0
            assert j["conflicts"] == []
            assert j["stale_artifacts"] == []
            assert j["stale_tests"] == []

            q = FileQueries(store, session_id)
            assert q.in_flight_peers(include_artifacts=True) == []
            assert q.pending_conflicts() == []
            assert q.diff_drafts()["changes"] == []
            peer_updates, other_cnt = q.peer_overlapping_updates(touched_paths=["output/audit.log"])
            assert peer_updates == []
            assert other_cnt == 0

            stale = StalenessEngine(store, session_id).analyze()
            assert stale.stale_artifacts == ()
            assert stale.stale_tests == ()


# ---------------------------------------------------------------------------
# 5. POSIX + `pf-fsop` + File-Glob First-Create Boundary (§4.8)
# ---------------------------------------------------------------------------


def test_e2e_5_posix_pf_fsop_and_file_glob_first_create_boundary(tmp_path: Path) -> None:
    _assert_fuse3_available()
    db_path = _init_dual_session_store(
        tmp_path,
        seed_files={
            "src/a.txt": "LOCAL_TRACKED_TOKEN\n",
            "output/local_src.txt": "from-local-tier1\n",
        },
        pf_toml='[shared]\npaths = ["*.db", "output/*.log", "shared_data/"]\n',
    )

    mnt1 = tmp_path / "mnt-w1"
    mnt2 = tmp_path / "mnt-w2"

    with (
        MountedSession(db_path, "w1", mnt1, allow_other=False),
        MountedSession(db_path, "w2", mnt2, allow_other=False),
        Store(db_path) as store,
    ):
        shared_root = store.shared_dir

        # ---- Part A: POSIX semantics (cp new/overwrite, O_CREAT|O_EXCL, 4-quadrant rename, non-empty dir refusal) ----
        src_v1 = tmp_path / "cp_v1.txt"
        src_v2 = tmp_path / "cp_v2.txt"
        src_v1.write_text("cp-v1-content\n", encoding="utf-8")
        src_v2.write_text("cp-v2-overwrite\n", encoding="utf-8")

        cp_dst1 = mnt1 / "output" / "cp_target.log"
        cp_dst2 = mnt2 / "output" / "cp_target.log"
        r1 = subprocess.run(["cp", str(src_v1), str(cp_dst1)], capture_output=True, text=True, check=False)
        assert r1.returncode == 0, r1.stderr
        assert stat.S_ISLNK(os.lstat(cp_dst1).st_mode)
        assert cp_dst2.read_text(encoding="utf-8") == "cp-v1-content\n"

        r2 = subprocess.run(["cp", str(src_v2), str(cp_dst1)], capture_output=True, text=True, check=False)
        assert r2.returncode == 0, r2.stderr
        assert stat.S_ISLNK(os.lstat(cp_dst1).st_mode)
        assert cp_dst2.read_text(encoding="utf-8") == "cp-v2-overwrite\n"

        # O_CREAT | O_EXCL succeeds once, then EEXIST on both mounts.
        excl1 = mnt1 / "output" / "excl.log"
        excl2 = mnt2 / "output" / "excl.log"
        fd = os.open(excl1, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o644)
        try:
            os.write(fd, b"excl-payload\n")
        finally:
            os.close(fd)
        assert stat.S_ISLNK(os.lstat(excl1).st_mode)
        for cand in (excl1, excl2):
            with pytest.raises(FileExistsError) as exist_err:
                os.open(cand, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            assert exist_err.value.errno == errno.EEXIST

        # 4-quadrant rename:
        # Q1: shared -> shared
        os.replace(mnt1 / "output" / "excl.log", mnt1 / "output" / "excl_moved.log")
        assert not (mnt1 / "output" / "excl.log").exists()
        assert stat.S_ISLNK(os.lstat(mnt1 / "output" / "excl_moved.log").st_mode)
        assert (mnt2 / "output" / "excl_moved.log").read_text(encoding="utf-8") == "excl-payload\n"

        # Q2: shared -> non_shared
        os.replace(mnt1 / "output" / "excl_moved.log", mnt1 / "output" / "demoted_local.txt")
        assert not (mnt1 / "output" / "excl_moved.log").exists()
        assert not (shared_root / "output" / "excl_moved.log").exists()
        assert stat.S_ISREG(os.lstat(mnt1 / "output" / "demoted_local.txt").st_mode)
        assert (mnt1 / "output" / "demoted_local.txt").read_text(encoding="utf-8") == "excl-payload\n"
        assert not (mnt2 / "output" / "demoted_local.txt").exists()

        # Q3: non_shared -> shared
        os.replace(mnt1 / "output" / "local_src.txt", mnt1 / "output" / "from_local.log")
        assert not (mnt1 / "output" / "local_src.txt").exists()
        assert stat.S_ISLNK(os.lstat(mnt1 / "output" / "from_local.log").st_mode)
        assert (mnt2 / "output" / "from_local.log").read_text(encoding="utf-8") == "from-local-tier1\n"

        # Q4: non_shared -> non_shared
        os.replace(mnt1 / "src" / "a.txt", mnt1 / "src" / "b.txt")
        assert not (mnt1 / "src" / "a.txt").exists()
        assert stat.S_ISREG(os.lstat(mnt1 / "src" / "b.txt").st_mode)
        assert (mnt1 / "src" / "b.txt").read_text(encoding="utf-8") == "LOCAL_TRACKED_TOKEN\n"

        # Refuse deleting non-empty shared directory.
        (mnt1 / "shared_data" / "keep.txt").write_text("SHARED_DIR_KEEP_TOKEN\n", encoding="utf-8")
        with pytest.raises(IsADirectoryError) as isdir_err:
            os.unlink(mnt1 / "shared_data")
        assert isdir_err.value.errno == errno.EISDIR
        rm_res = subprocess.run(["rm", "-rf", str(mnt1 / "shared_data")], capture_output=True, text=True, check=False)
        assert rm_res.returncode != 0
        with pytest.raises(NotADirectoryError) as rmdir_err:
            os.rmdir(mnt1 / "shared_data")
        assert rmdir_err.value.errno == errno.ENOTDIR
        assert (mnt2 / "shared_data" / "keep.txt").read_text(encoding="utf-8") == "SHARED_DIR_KEEP_TOKEN\n"

        # ---- Part B: Real native/build/pf-fsop against real FUSE mount (file-level AND dir-level [shared]) ----
        # 1. write_file on file-level shared & dir-level shared preserves symlinks and is visible to w2.
        w_file = _run_fsop(
            ["write_file", "output/from_local.log", "--content", "FSOP_FILE_TOKEN_V1\n", "--json"],
            cwd=mnt1,
            shared_dir=shared_root,
        )
        assert json.loads(w_file.stdout)["bytes_written"] == len("FSOP_FILE_TOKEN_V1\n")
        assert stat.S_ISLNK(os.lstat(mnt1 / "output" / "from_local.log").st_mode)
        assert (mnt2 / "output" / "from_local.log").read_text(encoding="utf-8") == "FSOP_FILE_TOKEN_V1\n"

        w_dir = _run_fsop(
            ["write_file", "shared_data/nested/report.txt", "--content", "FSOP_DIR_TOKEN_V1\n", "--json"],
            cwd=mnt1,
            shared_dir=shared_root,
        )
        assert json.loads(w_dir.stdout)["bytes_written"] == len("FSOP_DIR_TOKEN_V1\n")
        assert stat.S_ISLNK(os.lstat(mnt1 / "shared_data").st_mode)
        assert (mnt2 / "shared_data" / "nested" / "report.txt").read_text(encoding="utf-8") == "FSOP_DIR_TOKEN_V1\n"

        # 2. edit_file on both file-level shared & dir-level shared preserves symlinks and updates shared_dir.
        e_file = _run_fsop(
            [
                "edit_file",
                "output/from_local.log",
                "--old",
                "FSOP_FILE_TOKEN_V1",
                "--new",
                "FSOP_FILE_TOKEN_V2",
                "--json",
            ],
            cwd=mnt1,
            shared_dir=shared_root,
        )
        assert json.loads(e_file.stdout)["replacements"] == 1
        assert stat.S_ISLNK(os.lstat(mnt1 / "output" / "from_local.log").st_mode)
        assert (mnt2 / "output" / "from_local.log").read_text(encoding="utf-8") == "FSOP_FILE_TOKEN_V2\n"

        e_dir = _run_fsop(
            [
                "edit_file",
                "shared_data/nested/report.txt",
                "--old",
                "FSOP_DIR_TOKEN_V1",
                "--new",
                "FSOP_DIR_TOKEN_V2",
                "--json",
            ],
            cwd=mnt1,
            shared_dir=shared_root,
        )
        assert json.loads(e_dir.stdout)["replacements"] == 1
        assert stat.S_ISLNK(os.lstat(mnt1 / "shared_data").st_mode)
        assert (mnt2 / "shared_data" / "nested" / "report.txt").read_text(encoding="utf-8") == "FSOP_DIR_TOKEN_V2\n"

        # 3. glob_files & search_files traverse local + file-level shared + dir-level shared inside real FUSE mount.
        glob_res = _run_fsop(["glob_files", "**/*", "--path", ".", "--json"], cwd=mnt1, shared_dir=shared_root)
        found = set(json.loads(glob_res.stdout)["output"].splitlines())
        assert "src/b.txt" in found
        assert "output/from_local.log" in found
        assert "shared_data" in found
        assert "shared_data/keep.txt" in found
        assert "shared_data/nested/report.txt" in found

        search_res = _run_fsop(
            ["search_files", "TOKEN", "--path", ".", "--literal", "--json"],
            cwd=mnt1,
            shared_dir=shared_root,
        )
        search_data = json.loads(search_res.stdout)
        search_out = search_data["output"]
        assert "src/b.txt:1:LOCAL_TRACKED_TOKEN" in search_out
        assert "output/from_local.log:1:FSOP_FILE_TOKEN_V2" in search_out
        assert "shared_data/keep.txt:1:SHARED_DIR_KEEP_TOKEN" in search_out
        assert "shared_data/nested/report.txt:1:FSOP_DIR_TOKEN_V2" in search_out

        # ---- Part C: §4.8 Boundary — file-level glob `*.db` first-create vs trailing-slash `shared_data/` ----
        # 1. File-level glob `*.db`: before creation -> ENOENT (never dangling symlink).
        brand_new_1 = mnt1 / "brand_new.db"
        brand_new_2 = mnt2 / "brand_new.db"
        with pytest.raises(FileNotFoundError) as enoent_err:
            os.lstat(brand_new_1)
        assert enoent_err.value.errno == errno.ENOENT

        # First open(O_CREAT) goes through FUSE S_IFREG window (SHARED_CREATE_INODE_BASE), zero EIO.
        db_fd = os.open(brand_new_1, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o644)
        try:
            st_open = os.lstat(brand_new_1)
            assert stat.S_ISREG(st_open.st_mode)
            assert st_open.st_ino >= SHARED_CREATE_INODE_BASE
        finally:
            os.close(db_fd)

        # Immediately after close(), brand_new.db transitions to S_IFLNK (SHARED_INODE_BASE).
        st_closed = os.lstat(brand_new_1)
        assert stat.S_ISLNK(st_closed.st_mode)
        assert SHARED_INODE_BASE <= st_closed.st_ino < SHARED_CREATE_INODE_BASE
        assert os.readlink(brand_new_1) == str(shared_root / "brand_new.db")

        # Subsequent cross-mount SQLite WAL access on brand_new.db works cleanly on both mounts!
        g1 = sqlite3.connect(brand_new_1, timeout=30.0, isolation_level=None)
        g2 = sqlite3.connect(brand_new_2, timeout=30.0, isolation_level=None)
        try:
            assert str(g1.execute("PRAGMA journal_mode=WAL").fetchone()[0]).lower() == "wal"
            g1.execute("CREATE TABLE kv (k TEXT PRIMARY KEY, v TEXT NOT NULL)")
            g1.execute("BEGIN IMMEDIATE")
            g1.execute("INSERT INTO kv VALUES('from', 'glob-w1')")
            g1.execute("COMMIT")
            assert g2.execute("SELECT v FROM kv WHERE k='from'").fetchone() == ("glob-w1",)
            assert str(g2.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"
            assert g2.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        finally:
            g1.close()
            g2.close()

        # 2. Trailing-slash directory `shared_data/`: ALREADY native symlink on very first open!
        assert stat.S_ISLNK(os.lstat(mnt1 / "shared_data").st_mode)
        assert os.readlink(mnt1 / "shared_data") == str(shared_root / "shared_data")
        instant_db_1 = mnt1 / "shared_data" / "instant_wal.db"
        instant_db_2 = mnt2 / "shared_data" / "instant_wal.db"
        assert not instant_db_1.exists()

        # First-ever SQLite open directly creates WAL DB through native dir symlink with zero reopen needed!
        d1 = sqlite3.connect(instant_db_1, timeout=30.0, isolation_level=None)
        try:
            assert str(d1.execute("PRAGMA journal_mode=WAL").fetchone()[0]).lower() == "wal"
            d1.execute("CREATE TABLE events (id INTEGER PRIMARY KEY, msg TEXT NOT NULL)")
            d1.execute("BEGIN IMMEDIATE")
            d1.execute("INSERT INTO events VALUES(1, 'first-open-wal')")
            d1.execute("COMMIT")

            d2 = sqlite3.connect(instant_db_2, timeout=30.0, isolation_level=None)
            try:
                assert str(d2.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"
                assert d2.execute("SELECT msg FROM events WHERE id=1").fetchone() == ("first-open-wal",)
                assert d2.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            finally:
                d2.close()
        finally:
            d1.close()


# ---------------------------------------------------------------------------
# 6. Demote Round-Trip With Uncheckpointed SQLite WAL
# ---------------------------------------------------------------------------


def test_e2e_6_demote_round_trip_with_uncheckpointed_sqlite_wal(tmp_path: Path) -> None:
    _assert_fuse3_available()
    db_path = _init_dual_session_store(
        tmp_path,
        seed_files={"output/audit.log": "log-v1\n"},
        seed_dbs={
            "data/erp.db": ([(1, "seed-v1")], True),
            "data/legacy.db": ([(1, "legacy-v1")], False),
        },
    )

    mnt1 = tmp_path / "mnt-w1"
    mnt2 = tmp_path / "mnt-w2"
    broadcast_log: list[tuple[str, dict[str, object]]] = []

    with (
        MountedSession(db_path, "w1", mnt1, allow_other=False) as mounted1,
        MountedSession(db_path, "w2", mnt2, allow_other=False) as mounted2,
        Store(db_path) as store,
    ):
        broadcast = _make_reload_broadcaster((mounted1, mounted2), broadcast_log)
        cli1 = _make_cli(store, mounted1, on_policy_published=broadcast)
        cli2 = _make_cli(store, mounted2, on_policy_published=broadcast)

        # Promote data/erp.db, data/legacy.db, and output/audit.log.
        (mnt1 / "pf.toml").write_text(
            '[shared]\npaths = ["data/erp.db", "data/legacy.db", "output/audit.log"]\n',
            encoding="utf-8",
        )
        assert cli1.dispatch(["publish", "pf.toml", "-m", "promote"]).exit_code == 0
        assert [sess for sess, _ in broadcast_log] == ["w1", "w2"]

        # Append live shared log updates from both mounts.
        with (mnt1 / "output" / "audit.log").open("a", encoding="utf-8") as fp:
            fp.write("log-v2-w1\n")
        with (mnt2 / "output" / "audit.log").open("a", encoding="utf-8") as fp:
            fp.write("log-v3-w2\n")

        shared_db = store.shared_file_path("data/erp.db")
        wal_file = shared_db.parent / "erp.db-wal"
        shm_file = shared_db.parent / "erp.db-shm"
        shared_legacy = store.shared_file_path("data/legacy.db")
        legacy_journal = shared_legacy.parent / "legacy.db-journal"
        shared_log = store.shared_file_path("output/audit.log")

        # Update data/legacy.db with PRAGMA journal_mode=PERSIST so SQLite legitimately leaves
        # a real `-journal` companion file on disk in store.shared_dir to verify cleanup.
        legacy_conn = sqlite3.connect(mnt1 / "data" / "legacy.db", timeout=30.0)
        try:
            assert str(legacy_conn.execute("PRAGMA journal_mode=PERSIST").fetchone()[0]).lower() == "persist"
            legacy_conn.execute("INSERT INTO items(id, label) VALUES(2, 'legacy-v2')")
            legacy_conn.commit()
        finally:
            legacy_conn.close()
        assert legacy_journal.exists()

        # Write committed WAL rows while holding a reader snapshot AND disabling autocheckpoint,
        # guaranteeing uncheckpointed frames sit ONLY in `-wal` at the moment of Demote!
        writer = sqlite3.connect(mnt1 / "data" / "erp.db", timeout=30.0)
        reader_hold = sqlite3.connect(mnt2 / "data" / "erp.db", timeout=30.0)
        try:
            assert str(writer.execute("PRAGMA journal_mode=WAL").fetchone()[0]).lower() == "wal"
            writer.execute("PRAGMA wal_autocheckpoint=0")
            reader_hold.execute("BEGIN")
            assert reader_hold.execute("SELECT COUNT(*) FROM items").fetchone()[0] == 1

            writer.execute("INSERT INTO items(id, label) VALUES(2, 'wal-row-2')")
            writer.execute("INSERT INTO items(id, label) VALUES(3, 'wal-row-3-uncheckpointed')")
            writer.commit()

            assert wal_file.exists() and wal_file.stat().st_size > 0
            assert shm_file.exists()

            # Demote by publishing updated pf.toml removing all paths from [shared].
            broadcast_log.clear()
            (mnt1 / "pf.toml").write_text("[shared]\npaths = []\n", encoding="utf-8")
            demote_res = cli1.dispatch(["publish", "pf.toml", "-m", "demote back to tracked"])
            assert demote_res.exit_code == 0, demote_res.stdout
            assert [sess for sess, _ in broadcast_log] == ["w1", "w2"]
        finally:
            reader_hold.rollback()
            reader_hold.close()
            writer.close()

        # Verify store.shared_dir is completely cleaned (including -wal, -shm, -journal, and log).
        assert not shared_db.exists()
        assert not wal_file.exists()
        assert not shm_file.exists()
        assert not shared_legacy.exists()
        assert not legacy_journal.exists()
        assert not shared_log.exists()

        # Verify w2 syncs cleanly and BOTH mounts see the latest demoted versions as tracked S_IFREG files!
        sync_w2 = cli2.dispatch(["sync"])
        assert sync_w2.exit_code == 0, sync_w2.stdout

        for mnt in (mnt1, mnt2):
            assert stat.S_ISREG(os.lstat(mnt / "data" / "erp.db").st_mode)
            assert stat.S_ISREG(os.lstat(mnt / "data" / "legacy.db").st_mode)
            assert stat.S_ISREG(os.lstat(mnt / "output" / "audit.log").st_mode)
            assert (mnt / "output" / "audit.log").read_text(encoding="utf-8") == (
                "log-v1\nlog-v2-w1\nlog-v3-w2\n"
            )
            chk = sqlite3.connect(mnt / "data" / "erp.db", timeout=30.0)
            try:
                assert chk.execute("SELECT id, label FROM items ORDER BY id").fetchall() == [
                    (1, "seed-v1"),
                    (2, "wal-row-2"),
                    (3, "wal-row-3-uncheckpointed"),
                ]
                assert chk.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            finally:
                chk.close()
            chk_legacy = sqlite3.connect(mnt / "data" / "legacy.db", timeout=30.0)
            try:
                assert chk_legacy.execute("SELECT id, label FROM items ORDER BY id").fetchall() == [
                    (1, "legacy-v1"),
                    (2, "legacy-v2"),
                ]
                assert chk_legacy.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            finally:
                chk_legacy.close()


# ---------------------------------------------------------------------------
# 7. Unpublished Draft `pf.toml` Isolation
# ---------------------------------------------------------------------------


def test_e2e_7_unpublished_draft_pf_toml_isolation(tmp_path: Path) -> None:
    _assert_fuse3_available()
    db_path = _init_dual_session_store(
        tmp_path,
        seed_files={"output/audit.log": "seed-audit\n"},
        seed_dbs={"data/erp.db": ([(1, "seed-erp")], True)},
        pf_toml='[scratch]\nignore = ["scratch_tmp/"]\n',
    )

    mnt1 = tmp_path / "mnt-w1"
    mnt2 = tmp_path / "mnt-w2"

    with (
        MountedSession(db_path, "w1", mnt1, allow_other=False) as mounted1,
        MountedSession(db_path, "w2", mnt2, allow_other=False) as mounted2,
        Store(db_path) as store,
    ):
        cli1 = _make_cli(store, mounted1)
        cli2 = _make_cli(store, mounted2)

        # w1 runs a real CPR command editing pf.toml to add [shared] WITHOUT calling pf publish.
        mounted1.begin_command("cmd-edit-pf-toml-draft")
        (mnt1 / "pf.toml").write_text(
            '[scratch]\nignore = ["scratch_tmp/"]\n\n[shared]\npaths = ["data/erp.db", "output/audit.log"]\n',
            encoding="utf-8",
        )
        (mnt1 / "output" / "audit.log").write_text("w1-draft-inside-cmd\n", encoding="utf-8")
        cmd_res = mounted1.end_command("cmd-edit-pf-toml-draft")

        # View.end_command() MUST NOT prematurely activate [shared]!
        assert "pf.toml" in cmd_res["modified_versions"]
        assert "output/audit.log" in cmd_res["modified_versions"]
        assert stat.S_ISREG(os.lstat(mnt1 / "output" / "audit.log").st_mode)
        assert stat.S_ISREG(os.lstat(mnt1 / "data" / "erp.db").st_mode)
        assert not store.shared_dir.exists()

        # Subsequent writes in w1 remain isolated in w1; w2 still sees only seed content.
        (mnt1 / "output" / "audit.log").write_text("w1-isolated-after-cmd\n", encoding="utf-8")
        assert stat.S_ISREG(os.lstat(mnt1 / "output" / "audit.log").st_mode)
        assert stat.S_ISREG(os.lstat(mnt2 / "output" / "audit.log").st_mode)
        assert (mnt2 / "output" / "audit.log").read_text(encoding="utf-8") == "seed-audit\n"
        assert not store.shared_dir.exists()

        # pf status on w1 displays the EXACT 1-line pending [shared] hint and NO active SHARED: line.
        st1_text = cli1.dispatch(["status"])
        assert st1_text.exit_code == 0, st1_text.stdout
        assert "SHARED:" not in st1_text.stdout
        pending_lines = [ln for ln in st1_text.stdout.splitlines() if "pending [shared]" in ln]
        assert pending_lines == [PENDING_SHARED_HINT]

        st1_json = json.loads(cli1.dispatch(["status", "--json"]).stdout)
        assert st1_json["shared_patterns"] == []
        assert st1_json["pending_shared_change"] is True

        # Peer w2 sees neither SHARED: nor pending [shared].
        st2_text = cli2.dispatch(["status"])
        assert st2_text.exit_code == 0, st2_text.stdout
        assert "SHARED:" not in st2_text.stdout
        assert "pending [shared]" not in st2_text.stdout
