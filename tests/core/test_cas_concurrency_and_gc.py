"""Concurrency, rwlock, write-commit window, and opportunistic GC fault-isolation tests for CAS."""

from __future__ import annotations

import errno
import hashlib
import logging
import multiprocessing
import os
import stat
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from pf_core.cas import CasGcResult, CasStore
from pf_core.contracts import Tier
from pf_core.store import CasObjectMissingError, Store
from pf_core.view import View


def _make_seed_workspace(root: Path) -> Path:
    seed = root / "seed"
    (seed / "submission").mkdir(parents=True)
    (seed / "results").mkdir(parents=True)
    (seed / "submission" / "solve.py").write_text("def solve():\n    return 1\n", encoding="utf-8")
    (seed / "results" / "init.npz").write_bytes(b"PK\x03\x04\x00\x01initial-npz-payload")
    return seed


def _mp_writer_worker(
    db_path_str: str,
    session_id: str,
    worker_idx: int,
    iterations: int,
    result_queue: Any,
) -> None:
    """Spawned child process performing high-frequency Tier-2 end_command() + put_file() writes."""
    errors: list[str] = []
    expected_final: bytes | None = None
    store: Store | None = None
    view: View | None = None
    tmp_src = Path(db_path_str).parent / f"mp-put-src-{worker_idx}.bin"
    try:
        store = Store(db_path_str)
        view = View(store, session_id, auto_gc=True)
        for i in range(iterations):
            # Direct put_file() stress on CAS alongside View CPR commits.
            raw_direct = f"MP-DIRECT-{worker_idx}-{i}-".encode() + b"\x00\xff" * 64
            tmp_src.write_bytes(raw_direct)
            store.cas.put_file(tmp_src)

            # Tier-2 overwrite inside CPR command window (triggers auto_gc on superseded draft).
            payload = f"PK\x03\x04\x00MP-WORKER-{worker_idx}-ITER-{i}".encode() + b"\x00" * 32
            cid = view.begin_command(f"mp-{worker_idx}-{i}")
            fh = view.open("/results/init.npz", os.O_WRONLY | os.O_TRUNC, pid=2000 + worker_idx)
            view.write(fh, payload, 0, pid=2000 + worker_idx)
            view.release(fh, pid=2000 + worker_idx)
            view.end_command(cid)
            expected_final = payload

            # Verify our freshly committed object is immediately readable and intact.
            actual = store.live_content(session_id, "results/init.npz")
            if actual != payload:
                errors.append(f"content mismatch at iter {i}: got {len(actual)} bytes, expected {len(payload)}")
                break
    except BaseException as exc:  # noqa: BLE001
        errors.append(f"{type(exc).__name__}: {exc}")
    finally:
        if view is not None:
            try:
                view.destroy()
            except BaseException as exc:  # noqa: BLE001
                errors.append(f"view.destroy {type(exc).__name__}: {exc}")
        if store is not None:
            store.close()
        tmp_src.unlink(missing_ok=True)
        result_queue.put((session_id, expected_final, errors))


def _mp_gc_worker(db_path_str: str, stop_event: Any, result_queue: Any) -> None:
    """Spawned child process aggressively running blocking and non-blocking CAS GC."""
    errors: list[str] = []
    gc_runs = 0
    store: Store | None = None
    try:
        store = Store(db_path_str)
        i = 0
        while not stop_event.is_set():
            blocking = (i % 4) == 0
            res = store.gc_cas(blocking=blocking)
            if res is not None:
                gc_runs += 1
            i += 1
    except BaseException as exc:  # noqa: BLE001
        errors.append(f"{type(exc).__name__}: {exc}")
    finally:
        if store is not None:
            store.close()
        result_queue.put(("gc", gc_runs, errors))


def test_same_thread_reentrancy_and_self_deadlock_guard(tmp_path: Path) -> None:
    state_dir = tmp_path / "pf-state"
    cas1 = CasStore(state_dir)
    cas2 = CasStore(state_dir)

    # Lock file is lazily created under <state_dir>/cas/.cas.lock (outside cas/sha256/).
    with cas1.ingest_lock():
        assert cas1.lock_path == state_dir.resolve() / "cas" / ".cas.lock"
        assert cas1.lock_path.is_file()
        assert cas1.list_hashes() == []

        # Re-entrant ingest_lock() on same thread succeeds; nested exit does not drop outer lock.
        with cas1.ingest_lock():
            with cas1.gc_lock(blocking=False) as acquired:
                assert acquired is False
            with pytest.raises(RuntimeError, match="ingest_lock"), cas1.gc_lock(blocking=True):
                pass  # pragma: no cover

        # Cross-instance same-thread guard shares canonical lock path key.
        with cas2.gc_lock(blocking=False) as acquired:
            assert acquired is False
        with pytest.raises(RuntimeError, match="ingest_lock"), cas2.gc_lock(blocking=True):
            pass  # pragma: no cover

        # Another thread cannot acquire LOCK_EX while outer LOCK_SH is still held.
        other_acquired: list[bool] = []

        def _probe_other_thread() -> None:
            with cas2.gc_lock(blocking=False) as got:
                other_acquired.append(got)

        t = threading.Thread(target=_probe_other_thread)
        t.start()
        t.join(timeout=5.0)
        assert other_acquired == [False]

    # Once outermost ingest_lock exits, GC lock succeeds cleanly.
    with cas1.gc_lock(blocking=False) as acquired:
        assert acquired is True

    # Store.gc_cas() must refuse execution inside an active SQLite transaction.
    seed = _make_seed_workspace(tmp_path)
    store = Store.initialize(tmp_path / "pf-store" / "store.sqlite3", seed, origin="lock-guard-test")
    try:
        with store.transaction(), pytest.raises(RuntimeError, match="transaction"):
            store.gc_cas()
    finally:
        store.close()


def test_cas_gc_retains_empty_shards_and_put_retries_transient_enoent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cas = CasStore(tmp_path / "pf-state")
    cas.ensure_initialized()

    put = cas.put_bytes(b"ephemeral-object-for-shard-check")
    shard_bb = put.path.parent
    shard_aa = shard_bb.parent
    assert shard_bb.is_dir()

    gc_res = cas.gc(set())
    assert gc_res.removed_objects == 1
    assert not cas.contains(put.sha256)
    # Empty shard directories MUST remain in place (never rmdir'd by GC).
    assert shard_bb.is_dir()
    assert shard_aa.is_dir()

    # Simulate a transient FileNotFoundError on the first os.open(tmp) in put_bytes() and put_file().
    real_open = os.open
    fail_once = {"remaining": 1}

    def _flaky_open(path: Any, flags: int, mode: int = 0o777) -> int:
        if ".pf-cas-tmp-" in str(path) and fail_once["remaining"] > 0:
            fail_once["remaining"] -= 1
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(path))
        return real_open(path, flags, mode)

    monkeypatch.setattr(os, "open", _flaky_open)
    res_bytes = cas.put_bytes(b"retry-bytes-payload")
    assert cas.read_bytes(res_bytes.sha256) == b"retry-bytes-payload"

    fail_once["remaining"] = 1
    src = tmp_path / "retry_src.bin"
    src.write_bytes(b"retry-file-payload")
    res_file = cas.put_file(src, prefer_reflink=False)
    assert cas.read_bytes(res_file.sha256) == b"retry-file-payload"


def test_uncommitted_object_anti_deletion_barrier_end_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed = _make_seed_workspace(tmp_path)
    db_path = tmp_path / "pf-state" / "store.sqlite3"
    store1 = Store.initialize(db_path, seed, origin="barrier-test")
    store1.dispatch("w1", worker_id="w1")
    store2 = Store(db_path)
    store3 = Store(db_path)
    view = View(store1, "w1", auto_gc=False)

    try:
        ingested_evt = threading.Event()
        release_commit_evt = threading.Event()
        ingested_sha: list[str] = []

        real_ingest = store1.ingest_tier2_file

        def _hooked_ingest(*args: Any, **kwargs: Any) -> Any:
            put = real_ingest(*args, **kwargs)
            ingested_sha.append(put.sha256)
            ingested_evt.set()
            assert release_commit_evt.wait(timeout=10.0), "timed out waiting to release commit barrier"
            return put

        monkeypatch.setattr(store1, "ingest_tier2_file", _hooked_ingest)

        new_payload = b"PK\x03\x04\x00UNCOMMITTED-WINDOW-PROTECTED-PAYLOAD"
        writer_errors: list[BaseException] = []

        def _writer_thread() -> None:
            try:
                cid = view.begin_command("barrier-cmd")
                fh = view.open("/results/init.npz", os.O_WRONLY | os.O_TRUNC, pid=101)
                view.write(fh, new_payload, 0, pid=101)
                view.release(fh, pid=101)
                view.end_command(cid)
            except BaseException as exc:  # noqa: BLE001
                writer_errors.append(exc)

        writer = threading.Thread(target=_writer_thread)
        writer.start()

        # Wait until CAS object is written to disk, BEFORE SQLite BEGIN IMMEDIATE commit!
        assert ingested_evt.wait(timeout=5.0)
        assert len(ingested_sha) == 1
        sha = ingested_sha[0]
        assert store2.cas.contains(sha)
        assert sha not in store2.referenced_cas_hashes()

        # Concurrent non-blocking GC MUST skip immediately without deleting the uncommitted object.
        assert store2.gc_cas(blocking=False) is None
        assert store2.cas.contains(sha)

        # Concurrent blocking GC MUST wait until writer commits SQLite and releases LOCK_SH.
        blocking_gc_done = threading.Event()
        blocking_gc_result: list[CasGcResult | None] = []

        def _blocking_gc_thread() -> None:
            res = store3.gc_cas(blocking=True)
            blocking_gc_result.append(res)
            blocking_gc_done.set()

        gc_thread = threading.Thread(target=_blocking_gc_thread)
        gc_thread.start()
        assert blocking_gc_done.wait(timeout=0.2) is False
        assert store2.cas.contains(sha)

        # Release writer to commit SQLite and exit cas_ingest_guard().
        release_commit_evt.set()
        writer.join(timeout=5.0)
        assert not writer.is_alive()
        assert writer_errors == []

        # Blocking GC now proceeds AFTER commit and MUST keep the newly committed object!
        assert blocking_gc_done.wait(timeout=5.0)
        gc_thread.join(timeout=5.0)
        assert len(blocking_gc_result) == 1
        assert isinstance(blocking_gc_result[0], CasGcResult)
        assert store1.cas.contains(sha)
        assert store1.live_content("w1", "results/init.npz") == new_payload
    finally:
        view.destroy()
        store3.close()
        store2.close()
        store1.close()


def test_create_version_tier2_data_tx_hook_prevents_gc_deletion(tmp_path: Path) -> None:
    seed = _make_seed_workspace(tmp_path)
    db_path = tmp_path / "pf-state" / "store.sqlite3"
    store1 = Store.initialize(db_path, seed, origin="tx-hook-test")
    store1.dispatch("w1", worker_id="w1")
    store2 = Store(db_path)
    store3 = Store(db_path)

    try:
        payload = b"PK\x03\x04\x00DIRECT-CREATE-VERSION-TIER2-BYTES"
        expected_sha = hashlib.sha256(payload).hexdigest()

        created_in_tx = threading.Event()
        release_tx = threading.Event()
        vid_box: list[int] = []
        tx_errors: list[BaseException] = []

        def _tx_writer() -> None:
            try:
                # Explicitly NOT holding outer cas_ingest_guard() to test Store.transaction() exit hook.
                with store1.transaction():
                    vid = store1.create_version(
                        "results/direct.npz",
                        Tier.ARTIFACT,
                        stat.S_IFREG | 0o644,
                        time.time_ns(),
                        author="w1",
                        data=payload,
                    )
                    store1.db.execute(
                        "INSERT INTO nodes(session, path, parent, version) VALUES(?, ?, ?, ?)",
                        ("w1", "results/direct.npz", "results", vid),
                    )
                    vid_box.append(vid)
                    created_in_tx.set()
                    assert release_tx.wait(timeout=10.0)
            except BaseException as exc:  # noqa: BLE001
                tx_errors.append(exc)

        t_writer = threading.Thread(target=_tx_writer)
        t_writer.start()
        assert created_in_tx.wait(timeout=5.0)
        assert store2.cas.contains(expected_sha)
        assert expected_sha not in store2.referenced_cas_hashes()

        # Non-blocking GC skips while transaction is uncommitted.
        assert store2.gc_cas(blocking=False) is None
        assert store2.cas.contains(expected_sha)

        # Blocking GC waits until transaction COMMIT completes and exit hook releases LOCK_SH.
        gc_done = threading.Event()
        gc_res_box: list[CasGcResult] = []

        def _gc_blocker() -> None:
            gc_res_box.append(store3.gc_cas(blocking=True))
            gc_done.set()

        t_gc = threading.Thread(target=_gc_blocker)
        t_gc.start()
        assert gc_done.wait(timeout=0.2) is False
        assert store2.cas.contains(expected_sha)

        release_tx.set()
        t_writer.join(timeout=5.0)
        assert tx_errors == []
        assert gc_done.wait(timeout=5.0)
        t_gc.join(timeout=5.0)

        assert len(gc_res_box) == 1
        assert store1.cas.contains(expected_sha)
        assert store1.read_version_bytes(vid_box[0]) == payload

        # Rollback path must also release LOCK_SH cleanly so GC can collect the rolled-back object.
        rolled_back_payload = b"PK\x03\x04\x00ROLLED-BACK-TIER2-OBJECT"
        rolled_back_sha = hashlib.sha256(rolled_back_payload).hexdigest()
        with pytest.raises(ValueError, match="abort-tx"), store1.transaction():
            store1.create_version(
                "results/aborted.npz",
                Tier.ARTIFACT,
                stat.S_IFREG | 0o644,
                time.time_ns(),
                author="w1",
                data=rolled_back_payload,
            )
            raise ValueError("abort-tx")

        gc_after_rollback = store2.gc_cas(blocking=True)
        assert gc_after_rollback.removed_objects >= 1
        assert not store1.cas.contains(rolled_back_sha)
    finally:
        store3.close()
        store2.close()
        store1.close()


def test_non_cpr_write_sites_and_isolated_session_nonblocking_gc(tmp_path: Path) -> None:
    seed = _make_seed_workspace(tmp_path)
    db_path = tmp_path / "pf-state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="sites-test")
    store_other = Store(db_path)
    store.dispatch("w1", worker_id="w1")
    store.dispatch("w2", worker_id="w2")
    view = View(store, "w1", auto_gc=True)

    try:
        # Site 3: View.create() outside CPR window with Tier-2 payload.
        create_payload = b"PK\x03\x04\x00CREATED-OUTSIDE-CPR"
        fh = view.create("/results/created.npz", stat.S_IFREG | 0o644, pid=11, data=create_payload)
        view.release(fh, pid=11)
        assert store.live_content("w1", "results/created.npz") == create_payload

        # Site 2: View._freeze_inode() outside CPR window overwriting Tier-2 file.
        fh2 = view.open("/results/created.npz", os.O_WRONLY | os.O_TRUNC, pid=11)
        freeze_payload = b"PK\x03\x04\x00FROZEN-INODE-UPDATE"
        view.write(fh2, freeze_payload, 0, pid=11)
        view.release(fh2, pid=11)
        assert store.live_content("w1", "results/created.npz") == freeze_payload

        # Site 4: View.rename() outside CPR window converting Tier 1 -> Tier 2.
        fh3 = view.create("/results/plain.txt", stat.S_IFREG | 0o644, pid=11, data=b"promote-to-artifact")
        view.release(fh3, pid=11)
        view.rename("/results/plain.txt", "/results/promoted.npz", pid=11)
        assert store.live_content("w1", "results/promoted.npz") == b"promote-to-artifact"
        v_prom = store.versions_for_path("results/promoted.npz")[-1]
        assert int(v_prom["tier"]) == int(Tier.ARTIFACT)
        assert store.cas.contains(str(v_prom["sha256"]))

        # Isolated worker stop path: set_session_status(..., gc_blocking=False) never blocks on active writer.
        hold_evt = threading.Event()
        release_evt = threading.Event()

        def _hold_ingest_lock() -> None:
            with store_other.cas_ingest_guard():
                hold_evt.set()
                release_evt.wait(timeout=5.0)

        holder = threading.Thread(target=_hold_ingest_lock)
        holder.start()
        assert hold_evt.wait(timeout=5.0)
        try:
            res = store.set_session_status("w2", "superseded", run_gc=True, gc_blocking=False)
            assert res is None
            assert store.session_status("w2") == "superseded"
        finally:
            release_evt.set()
            holder.join(timeout=5.0)
    finally:
        view.destroy()
        store_other.close()
        store.close()


def test_opportunistic_gc_fault_isolation_and_lock_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    seed = _make_seed_workspace(tmp_path)
    db_path = tmp_path / "pf-state" / "store.sqlite3"
    store = Store.initialize(db_path, seed, origin="fault-iso-test")
    store.dispatch("w1", worker_id="w1")
    view = View(store, "w1", auto_gc=True)

    try:
        # 1. Mock gc_cas() raising OSError -> end_command() MUST succeed and log warning.
        gc_calls: list[bool] = []

        def _failing_gc_cas(blocking: bool = True) -> CasGcResult | None:
            gc_calls.append(blocking)
            raise OSError(errno.EIO, "simulated opportunistic GC I/O error")

        monkeypatch.setattr(store, "gc_cas", _failing_gc_cas)

        payload_v2 = b"PK\x03\x04\x00FAULT-ISOLATED-PAYLOAD-V2"
        with caplog.at_level(logging.WARNING, logger="pf_core.view"):
            cid = view.begin_command("fault-iso-1")
            fh = view.open("/results/init.npz", os.O_WRONLY | os.O_TRUNC, pid=55)
            view.write(fh, payload_v2, 0, pid=55)
            view.release(fh, pid=55)
            res = view.end_command(cid)

        assert res.modified_versions == {"results/init.npz": 2}
        assert res.gc_result is None
        assert gc_calls == [False]
        assert any("Opportunistic CAS GC skipped" in rec.message for rec in caplog.records)
        assert store.live_content("w1", "results/init.npz") == payload_v2

        # 2. Verify end_command() releases view._lock BEFORE calling _run_opportunistic_gc().
        view_lock_free_during_gc = threading.Event()

        def _probe_gc_cas(blocking: bool = True) -> CasGcResult | None:
            assert blocking is False
            ok: list[bool] = []

            def _reader() -> None:
                # Acquires view._lock; would deadlock/block if end_command still held view._lock.
                row = view.node("/results/init.npz")
                ok.append(row["size"] == len(payload_v3))

            t = threading.Thread(target=_reader)
            t.start()
            t.join(timeout=3.0)
            assert not t.is_alive(), "view._lock was still held during opportunistic GC!"
            assert ok == [True]
            view_lock_free_during_gc.set()
            return None

        monkeypatch.setattr(store, "gc_cas", _probe_gc_cas)

        payload_v3 = b"PK\x03\x04\x00UNLOCKED-GC-PAYLOAD-V3"
        cid2 = view.begin_command("fault-iso-2")
        fh2 = view.open("/results/init.npz", os.O_WRONLY | os.O_TRUNC, pid=55)
        view.write(fh2, payload_v3, 0, pid=55)
        view.release(fh2, pid=55)
        view.end_command(cid2)
        assert view_lock_free_during_gc.is_set()
    finally:
        view.destroy()
        store.close()


def test_multithread_concurrent_put_end_command_and_gc_stress(tmp_path: Path) -> None:
    seed = _make_seed_workspace(tmp_path)
    db_path = tmp_path / "pf-state" / "store.sqlite3"
    init_store = Store.initialize(db_path, seed, origin="mt-stress")
    num_workers = 4
    iterations = 25
    for idx in range(num_workers):
        init_store.dispatch(f"mt-w{idx}", worker_id=f"w{idx}")
    init_store.close()

    stop_gc = threading.Event()
    errors: list[BaseException] = []
    errors_lock = threading.Lock()
    expected_contents: dict[str, bytes] = {}
    expected_lock = threading.Lock()

    def _record_err(exc: BaseException) -> None:
        with errors_lock:
            errors.append(exc)

    def _worker(idx: int) -> None:
        sid = f"mt-w{idx}"
        store = Store(db_path)
        view = View(store, sid, auto_gc=True)
        tmp_src = tmp_path / f"mt-src-{idx}.bin"
        try:
            for i in range(iterations):
                raw_put = f"MT-PUT-{idx}-{i}-".encode() + b"\x00\xab" * 48
                tmp_src.write_bytes(raw_put)
                store.cas.put_file(tmp_src)

                payload = f"PK\x03\x04\x00MT-W{idx}-ITER-{i}".encode() + b"\x00" * 16
                cid = view.begin_command(f"mt-{idx}-{i}")
                fh = view.open("/results/init.npz", os.O_WRONLY | os.O_TRUNC, pid=300 + idx)
                view.write(fh, payload, 0, pid=300 + idx)
                view.release(fh, pid=300 + idx)
                view.end_command(cid)

                with expected_lock:
                    expected_contents[sid] = payload

                # Immediate read-back must never raise CasObjectMissingError or FileNotFoundError.
                assert store.live_content(sid, "results/init.npz") == payload
        except BaseException as exc:  # noqa: BLE001
            _record_err(exc)
        finally:
            view.destroy()
            store.close()
            tmp_src.unlink(missing_ok=True)

    def _gc_loop(blocking_stride: int) -> None:
        store = Store(db_path)
        try:
            step = 0
            while not stop_gc.is_set():
                store.gc_cas(blocking=(step % blocking_stride == 0))
                step += 1
        except BaseException as exc:  # noqa: BLE001
            _record_err(exc)
        finally:
            store.close()

    gc_threads = [
        threading.Thread(target=_gc_loop, args=(3,)),
        threading.Thread(target=_gc_loop, args=(5,)),
    ]
    worker_threads = [threading.Thread(target=_worker, args=(i,)) for i in range(num_workers)]

    for t in gc_threads + worker_threads:
        t.start()
    for t in worker_threads:
        t.join(timeout=60.0)
        assert not t.is_alive()
    stop_gc.set()
    for t in gc_threads:
        t.join(timeout=15.0)
        assert not t.is_alive()

    assert errors == [], f"unexpected errors during multithread stress: {errors!r}"

    verify_store = Store(db_path)
    try:
        final_gc = verify_store.gc_cas(blocking=True)
        assert isinstance(final_gc, CasGcResult)
        for sha in verify_store.referenced_cas_hashes():
            assert verify_store.cas.contains(sha), f"referenced CAS object missing: {sha}"
        for sid, expected in expected_contents.items():
            try:
                assert verify_store.live_content(sid, "results/init.npz") == expected
            except CasObjectMissingError as exc:
                pytest.fail(f"committed version missing CAS object: {exc}")
    finally:
        verify_store.close()


def test_multiprocess_concurrent_put_end_command_and_gc_stress(tmp_path: Path) -> None:
    seed = _make_seed_workspace(tmp_path)
    db_path = tmp_path / "pf-state" / "store.sqlite3"
    init_store = Store.initialize(db_path, seed, origin="mp-stress")
    num_workers = 3
    iterations = 20
    for idx in range(num_workers):
        init_store.dispatch(f"mp-w{idx}", worker_id=f"pw{idx}")
    init_store.close()

    ctx = multiprocessing.get_context("spawn")
    stop_event = ctx.Event()
    result_queue = ctx.Queue()

    gc_proc = ctx.Process(target=_mp_gc_worker, args=(str(db_path), stop_event, result_queue))
    writer_procs = [
        ctx.Process(
            target=_mp_writer_worker,
            args=(str(db_path), f"mp-w{idx}", idx, iterations, result_queue),
        )
        for idx in range(num_workers)
    ]

    gc_proc.start()
    for p in writer_procs:
        p.start()

    for p in writer_procs:
        p.join(timeout=60.0)
        assert not p.is_alive(), f"writer process {p.pid} timed out"
        assert p.exitcode == 0

    stop_event.set()
    gc_proc.join(timeout=15.0)
    assert not gc_proc.is_alive(), "GC process timed out"
    assert gc_proc.exitcode == 0

    expected_by_session: dict[str, bytes] = {}
    all_errors: list[str] = []
    for _ in range(num_workers + 1):
        tag, payload_or_runs, errs = result_queue.get(timeout=5.0)
        if errs:
            all_errors.extend(f"[{tag}] {e}" for e in errs)
        if tag != "gc":
            assert isinstance(payload_or_runs, bytes)
            expected_by_session[str(tag)] = payload_or_runs

    assert all_errors == [], f"multiprocess CAS/GC errors: {all_errors}"

    verify_store = Store(db_path)
    try:
        final_gc = verify_store.gc_cas(blocking=True)
        assert isinstance(final_gc, CasGcResult)
        referenced = verify_store.referenced_cas_hashes()
        assert len(referenced) >= 1
        for sha in referenced:
            assert verify_store.cas.contains(sha), f"referenced CAS object missing after MP stress: {sha}"
        for sid, expected in expected_by_session.items():
            actual = verify_store.live_content(sid, "results/init.npz")
            assert actual == expected
            assert hashlib.sha256(actual).hexdigest() in referenced
    finally:
        verify_store.close()
