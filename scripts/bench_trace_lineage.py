"""Alternate an exhaustive and a dominance-pruned closure on identical trace events.

Use --trace FILE for a recorded stream. For large legacy graphs pass --baseline
with a trusted copy of the pre-change observer.py to compare historical output.
Without --trace, schedule identical independent jobs at varying concurrency.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import resource
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

from pf_core import observer
from pf_core.contracts import PF_TRACE_SCHEMA_VERSION, AccessMode, TraceEventFrame, TraceEventKind


def independent(jobs: int, width: int) -> list[TraceEventFrame]:
    def frame(kind, ts, pid, **kw):
        return TraceEventFrame(
            kind, ts, pid, ppid=1 if pid != 1 else None, schema_version=PF_TRACE_SCHEMA_VERSION, **kw
        )

    frames = [frame(TraceEventKind.CMD_START, 0, 1, cmd="sh")]
    for i in range(jobs):
        t = 10 * (i // width) + 1
        pid = i + 2
        path = f"/app/input{i}"
        frames.extend(
            [
                frame(TraceEventKind.EXEC, t, pid, path="/bin/cat"),
                frame(TraceEventKind.OPEN, t + 1, pid, path=path, mode=AccessMode.READ, extra={"open_id": pid}),
                frame(TraceEventKind.READ, t + 2, pid, path=path, extra={"open_id": pid, "bytes": 1, "result": "data"}),
                frame(TraceEventKind.OPEN, t + 3, pid, path=f"/app/output{i}", mode=AccessMode.TRUNCATE),
                frame(TraceEventKind.PROC_EXIT, t + 5, pid, exit_code=0),
            ]
        )
    frames.append(frame(TraceEventKind.CMD_END, 10 * jobs, 1, exit_code=0))
    return sorted(frames, key=lambda e: e.ts_ns)


def measure(args):
    impl = observer
    baseline = args.variant == "reference" and args.baseline
    if baseline:
        spec = importlib.util.spec_from_file_location("pf_core.baseline", args.baseline)
        impl = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = impl
        spec.loader.exec_module(impl)
    start = time.perf_counter()
    smoke = args.scale == "smoke"
    jobs = 32 if smoke else 1024
    if args.trace:
        parsed = impl.parse_trace_file(args.trace)
        if parsed.malformed_lines:
            raise ValueError("malformed trace")
        frames = parsed.events[:500] if smoke else parsed.events
        stdio = impl.read_stdio_frames(args.trace.with_suffix(".stdio"))
    else:
        frames = independent(jobs, args.width)
        stdio = None
    stats = {}
    options = {} if baseline else dict(graph_stats=stats, reference=args.variant == "reference")
    t0 = time.perf_counter()
    cpu = time.process_time()
    obs = impl.summarize_trace(frames, workspace_root=args.root, stdio_frames=stdio, **options)
    wall = time.perf_counter() - t0
    cpu = time.process_time() - cpu
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if not args.trace:
        expected = {f"output{i}": (f"input{i}",) for i in range(jobs)}
        if obs.artifact_causal_inputs_map != expected or stats["pipe_edges"]:
            raise AssertionError("independent job attribution changed")
    normalized = replace(obs, warnings=tuple(w for w in obs.warnings if w != "legacy_pipeline_inference"))
    return dict(
        events=len(frames),
        units=len(obs.exec_units),
        setup_s=t0 - start,
        wall_s=wall,
        cpu_s=cpu,
        rss_kib=peak,
        warnings=obs.warnings,
        stats=stats,
        source=hashlib.sha256(Path(impl.__file__).read_bytes()).hexdigest(),
        digest=hashlib.sha256(repr(normalized).encode()).hexdigest(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace", type=Path)
    p.add_argument("--root", default="/app")
    p.add_argument("--baseline", type=Path)
    p.add_argument("--scale", choices=("smoke", "full"), required=True)
    p.add_argument("--pairs", type=int, required=True)
    p.add_argument("--variant", choices=("reference", "optimized"), help=argparse.SUPPRESS)
    p.add_argument("--width", type=int, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.pairs < 1 or args.baseline and not args.trace:
        p.error("positive --pairs required, --baseline requires --trace")
    if args.variant:
        print(json.dumps(measure(args)))
        return
    order = ["reference", "optimized"]
    for width in [1] if args.trace else [1, 8, 32, 128, 512]:
        for pair in range(args.pairs):
            rows = []
            for variant in order:
                cmd = [sys.executable, *sys.argv, "--variant", variant, "--width", str(width)]
                row = json.loads(subprocess.check_output(cmd))
                print(
                    json.dumps(
                        dict(
                            platform=platform.platform(),
                            python=platform.python_version(),
                            width=width,
                            pair=pair,
                            variant=variant,
                            **row,
                        )
                    ),
                    flush=True,
                )
                rows.append(row["digest"])
            if rows[0] != rows[1]:
                raise AssertionError("trace summary mismatch")
            order.reverse()


if __name__ == "__main__":
    main()
