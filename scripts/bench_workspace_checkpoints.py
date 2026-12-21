"""Paired offline capture benchmark. Run with uv run python -m scripts.bench_workspace_checkpoints."""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from pf_core.checkpoint_queries import CheckpointQueries
from pf_core.checkpoints import Checkpoints, Features
from pf_core.store import Store
from pf_core.view import View
from pf_plugins.harbor.results import VerificationResult
from pf_runner.contracts import VERIFIER_DIRNAME, SubmissionType
from pf_runner.delivery_checkpoints import DeliveryCheckpoints
from pf_runner.pf_runtime import materialize_pf_session
from pf_runner.step_verification import VerifierIdentity, resolve_or_verify_step_submission


def ms(start):
    return round((time.perf_counter() - start) * 1000, 3)


def inventory(store):
    db = store.db
    sqlite = db.execute("PRAGMA page_count").fetchone()[0] * db.execute("PRAGMA page_size").fetchone()[0]
    objects = {("t1", sha): n for sha, n in db.execute("SELECT sha256,size FROM blobs")}
    objects.update({("t2", sha): store.cas.stat_object(sha).st_size for sha in store.cas.list_hashes()})
    return sqlite, objects


def measure(base: Path, on: bool, n: int, size: int):
    with Store(base / "store.sqlite3") as store, ThreadPoolExecutor(1) as pool:
        view = View(store, "bench", auto_gc=False)
        cp = Checkpoints(store)
        bridge = DeliveryCheckpoints(store.path, "offline", "project", session="bench", features=Features(capture=on))
        bridge.mount = view
        before, original = inventory(store)
        samples = []
        cpu = time.process_time()
        for i, case in enumerate(("unchanged", "unchanged", "edit", "rename", "binary", "binary", "unchanged"), 1):
            if case == "edit":
                fh = view.open("main.py", os.O_RDWR, 1)
                view.write(fh, b"new", 0, 1)
                view.release(fh)
            elif case == "rename":
                for j in range(n // 2):
                    view.rename(f"src/mod{j}.py", f"src/moved{j}.py", 1)
            elif case == "binary":
                fh = view.open("result.bin", os.O_RDWR, 1)
                view.write(fh, bytes([i]) * size, 0, 1)
                view.release(fh)
            name = f"{i:02d}-{case}"
            step = base / "steps" / name
            row = {"case": case, "read_ms": None, "diff_ms": None}
            # A real contender for the same RLock as View.write. Signal only once
            # the barrier is held, so the reported wait excludes queue scheduling.
            ready = threading.Event()
            go = threading.Event()

            def writer(ready=ready, go=go):
                ready.set()
                assert go.wait(timeout=15)
                start = time.perf_counter()
                with view._lock:
                    return ms(start)

            waiter = pool.submit(writer)
            ready.wait()

            def barrier(go=go, row=row, **options):
                with view._lock:
                    go.set()
                    start = time.perf_counter()
                    value = view.capture_checkpoint(**options) if options else view.freeze_all()
                    row["save_ms"] = ms(start)
                    return value

            bridge.mount = SimpleNamespace(capture_checkpoint=barrier)

            def export(dst, barrier=barrier):
                if not on:
                    barrier()
                materialize_pf_session(store.path, "bench", dst, frozen=bridge.frozen)

            start = time.perf_counter()
            out = resolve_or_verify_step_submission(
                step_root=step,
                verifier_root=step / VERIFIER_DIRNAME,
                compat_workspace_path=step / "workspace",
                run_id="offline",
                task_slug="project",
                step_index=i,
                step_name=name,
                submission_type=SubmissionType.OFFICIAL_FINALIZED,
                verifier_identity=VerifierIdentity("fixture", {}, "bench"),
                export_fn=export,
                verify_fn=lambda *_: VerificationResult(verified=True, reward=1.0, exit_code=0),
                exclude_top_level_git=True,
                delivery_checkpoint=bridge.begin if on else None,
            )
            key = bridge.confirm(step, i, name)
            row["delivery_ms"] = ms(start)
            row["digest"] = out.manifest_digest
            row["writer_wait_ms"] = waiter.result()
            start = time.perf_counter()
            store.gc_cas()
            row["gc_ms"] = ms(start)
            if on:
                assert key
                row["key"] = key
            samples.append(row)
        capture_cpu = round((time.process_time() - cpu) * 1000, 3)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        after, objects = inventory(store)
        # Run read probes separately, after collection costs and storage have been recorded.
        if on:
            access = cp.expose(("bench",), [r["key"] for r in samples])
            q = CheckpointQueries(store, "bench", view, Features(read=True), lambda: access)
            for i, row in enumerate(samples, 1):
                row.pop("key")
                start = time.perf_counter()
                q.cat(f"cp:{i}", "result.bin", ".")
                row["read_ms"] = ms(start)
                start = time.perf_counter()
                q.diff(f"cp:{i}", "current", [], ".", True)
                row["diff_ms"] = ms(start)
        view.destroy()
        return {
            "capture": on,
            "samples": samples,
            "cpu_ms": capture_cpu,
            "peak_kib": peak,
            "sqlite_growth": after - before,
            "existing_bytes": sum(original.values()),
            "new_bytes": sum(v for k, v in objects.items() if k not in original),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=1)
    parser.add_argument("--scale", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--child", type=Path)
    parser.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    n, size = (12, 65536) if args.scale == "smoke" else (512, 8 * 1024**2)
    if args.child:
        print(json.dumps(measure(args.child, args.capture, n, size)))
        return
    work = Path.cwd() / "runs"
    work.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        seed = Path(tmp) / "seed"
        (seed / "src").mkdir(parents=True)
        (seed / "main.py").write_text("old\n")
        (seed / "pf.toml").write_text('[derived]\ninclude=["*.bin"]\n')
        (seed / "result.bin").write_bytes(bytes(size))
        for i in range(n):
            (seed / f"src/mod{i}.py").write_text(f"x = {i}\n" * 128)
        template = Path(tmp) / "template"
        template.mkdir()
        with Store.initialize(template / "store.sqlite3", seed) as store:
            store.dispatch("bench")
        for i in range(args.pairs):
            pair = []
            for enabled in (False, True) if i % 2 == 0 else (True, False):
                root = Path(tmp) / "run"
                shutil.copytree(template, root)
                cmd = [
                    sys.executable,
                    "-m",
                    "scripts.bench_workspace_checkpoints",
                    "--child",
                    str(root),
                    "--scale",
                    args.scale,
                ]
                pair.append(json.loads(subprocess.check_output(cmd + (["--capture"] if enabled else []))))
                shutil.rmtree(root)
            off, on = sorted(pair, key=lambda r: r["capture"])
            assert [r["digest"] for r in off["samples"]] == [r["digest"] for r in on["samples"]]
            assert on["new_bytes"] - off["new_bytes"] == size
            print(
                json.dumps({"pair": i + 1, "scale": args.scale, "extra_retained_bytes": size, "runs": pair}), flush=True
            )


if __name__ == "__main__":
    main()
