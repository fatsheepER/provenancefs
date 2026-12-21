"""Audit *closed* archives with explicit identities, without opening a live Store or exporting tool text."""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from typing import Any

from pf_core.contracts import CONTAINER_PF_BIN
from pf_core.observer import parse_trace_file, summarize_trace
from pf_core.plugin_api import extract_explicit_check_unit_ids

from .host_archive import load_frozen_body
from .pf_runtime import _detect_pf_subcommand


def _archive(path: Path) -> sqlite3.Connection:
    for suffix in ("-wal", "-journal"):
        journal = Path(str(path) + suffix)
        if journal.exists() and journal.stat().st_size:
            raise ValueError(f"Use a consistent closed copy of {path}")
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    db.row_factory = sqlite3.Row
    return db


def _run_kind(argv: list[str]) -> str:
    """Only inspect pf flags before the executed command."""
    i = 0
    while i < len(argv):
        token = argv[i]
        if token == "--":
            i += 1
            break
        if not token.startswith("-"):
            break
        i += 2 if token == "--cwd" else 1
    i += 1
    while i < len(argv):
        token = argv[i]
        if token == "--" or not token.startswith("-"):
            break
        if token in {"--at-base", "--at"} or token.startswith("--at="):
            return "isolated_run"
        i += 2 if token in {"--cwd", "--timeout"} else 1
    return "run"


def _receipt_visibility(db: sqlite3.Connection, turns: list[sqlite3.Row], wanted: set[tuple]) -> dict:
    """Look for the actual tool item in the next successful decision request of that step."""
    results = {}
    for prev, cur in zip(turns, turns[1:], strict=False):
        key = (prev["step_index"], prev["logical_id"])
        if key not in wanted or cur["step_index"] != key[0]:
            continue
        body = load_frozen_body(db, cur["body_hash"])
        if body is None:
            continue
        payload = json.loads(body)
        visible = {
            m.get("tool_call_id") or m.get("call_id")
            for m in (payload.get("messages") or payload.get("input", []))
            if m.get("role") == "tool" or m.get("type") == "function_call_output"
        }
        results[prev["id"]] = (cur["id"], visible)
    return results


def _executions(worker: Path):
    """Index real pf exec frames only. Never match words in shell source, argv of other tools, or output."""
    for trace in sorted((worker / "pf-trace").glob("*.jsonl")):
        runs = []
        with trace.open("rb") as stream:
            for line in stream:
                if b'"exec"' not in line or b'/pf"' not in line:
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get("kind") != "exec" or event.get("path") != CONTAINER_PF_BIN:
                    continue
                args = event.get("extra", {}).get("argv", [])[1:]
                cmd, _, help_requested = _detect_pf_subcommand(args)
                if cmd in ("run", "check"):
                    runs.append(
                        (
                            event.get("attempt_id"),
                            cmd,
                            "help" if help_requested else "query" if cmd == "check" else _run_kind(args),
                        )
                    )
        if not runs or not runs[0][0] or len({r[0] for r in runs}) != 1:
            continue
        parsed = parse_trace_file(trace)
        obs = summarize_trace(parsed)
        terminals = extract_explicit_check_unit_ids(obs.exec_units)
        for aid, cmd, kind in runs:
            yield aid, cmd, kind, None
        for unit in obs.exec_units:
            if unit.unit_id in terminals:
                yield (
                    runs[0][0],
                    "run",
                    "local_check",
                    dict(
                        unit=unit.unit_id,
                        exit_code=unit.effective_exit_code,
                        incomplete=bool(
                            obs.truncated or parsed.malformed_lines or trace.with_suffix(".jsonl.incomplete").exists()
                        ),
                    ),
                )


def audit_run(run: Path) -> dict[str, Any]:
    archive = json.loads((run / "cli_archive_state.json").read_text())
    windows = archive["windows"]
    counts = Counter()
    calls = []
    usage = Counter(known=0, estimated=0, unknown=0)
    costs = []
    activities = {}
    cases = defaultdict(Counter)
    inputs = Counter()
    store = run / "pf-state/store.sqlite3"
    if store.is_file():
        with closing(_archive(store)) as db:
            for r in db.execute("""SELECT a.act_id,s.worker_id,a.exit_code,a.ended_ns FROM activities a
                                LEFT JOIN sessions s ON a.session_id=s.id"""):
                activities[r["worker_id"], r["act_id"]] = dict(
                    exit_code=r["exit_code"], ended=r["ended_ns"] is not None
                )
            for aid, scope, status, n in db.execute(
                "SELECT act_id,scope,status,count(*) FROM pf_activity_test_cases GROUP BY 1,2,3"
            ):
                cases[aid][f"{scope}:{status}"] = n
            inputs.update(dict(db.execute("SELECT act_id,count(*) FROM pf_test_inputs GROUP BY 1")))
    checks = []
    for path in sorted((run / "workers").glob("*/session.sqlite3")):
        worker = path.parent.name
        attempts = defaultdict(list)
        receipts = defaultdict(list)
        by_activity = defaultdict(list)
        traces = defaultdict(list)
        for aid, cmd, kind, terminal in _executions(path.parent):
            if terminal:
                checks.append(
                    dict(
                        worker=worker,
                        activity=aid,
                        source=kind,
                        **terminal,
                        activity_cases=cases[aid],
                        input_rows=inputs[aid],
                    )
                )
            else:
                traces[aid, cmd].append(kind)
        with closing(_archive(path)) as db:
            turns = []
            for r in db.execute(
                """SELECT id,logical_id,step_index,purpose,status,input_tokens,output_tokens,usage_estimated,cost,body_hash FROM attempts ORDER BY id"""
            ):
                if r["status"] == "ok" and r["purpose"] == "turn":
                    attempts[r["step_index"], r["logical_id"]].append(r["id"])
                    turns.append(r)
                missing = r["input_tokens"] is None or r["output_tokens"] is None
                usage["unknown" if missing else "estimated" if r["usage_estimated"] else "known"] += 1
                costs.append(r["cost"])
            for r in db.execute("SELECT id,logical_id,step_index,call_id,result FROM receipts"):
                result = json.loads(r["result"])
                aid = result.get("act_id")
                receipts[r["step_index"], r["logical_id"], r["call_id"]].append(
                    (r["id"], aid, result.get("exit_code"), result.get("truncated"))
                )
                if aid:
                    by_activity[aid].append(
                        dict(receipt=r["id"], step=r["step_index"], requests=attempts[r["step_index"], r["logical_id"]])
                    )
            for check in checks:
                if check["worker"] == worker:
                    check["receipts"] = by_activity[check["activity"]]
            events = [
                json.loads(row[0])
                for row in db.execute("SELECT detail FROM events WHERE kind='cli_rpc_exec' ORDER BY id")
            ]
            visible = _receipt_visibility(db, turns, {(e.get("step_index"), e.get("logical_id")) for e in events})
            for event in events:
                win = windows.get(event.get("window_id"), {})
                verified = (
                    event.get("run_id") == archive["run_id"]
                    and event.get("worker_id") == worker
                    and all(event.get(k) == win.get(k) for k in ("segment_id", "worker_id", "step_index", "run_id"))
                )
                if verified:
                    counts[event["window_id"]] += 1
                step, lid, cid = (event.get(k) for k in ("step_index", "logical_id", "call_id"))
                matches = receipts[step, lid, cid] if verified and lid and cid else []
                rec, aid, outer, truncated = matches[0] if len(matches) == 1 else (None,) * 4
                if not verified:
                    link = "scope_mismatch"
                elif not lid or not cid:
                    link = event.get("link_status", "legacy_no_call_id")
                elif not matches:
                    link = "missing_receipt"
                elif len(matches) > 1:
                    link = "ambiguous"
                else:
                    link = "matched"
                requests = attempts[step, lid] if verified and lid else []
                after, included = (
                    visible.get(requests[0], (None, set())) if len(requests) == 1 and rec else (None, set())
                )
                label = event.get("subcommand", "")
                kind = None
                if event["family"] == "pf":
                    cmd = label.split(":")[0]
                    evidence = traces.get((aid, cmd), [])
                    if label.endswith(":help") or cmd in {"help", "version"}:
                        kind = "help"
                    elif cmd in {"run", "check"}:
                        # Old RPC rows did not encode help. Never assign an ordered guess in a composite tool.
                        kind = evidence[0] if len(set(evidence)) == 1 else "unknown"
                    else:
                        if cmd in {"publish", "discard", "sync", "note", "checkpoint"}:
                            kind = "mutation"
                        elif cmd in {"status", "log", "show", "diff", "cat", "impact", "checkpoints"}:
                            kind = "query"
                        else:
                            kind = "unknown"
                calls.append(
                    dict(
                        worker=worker,
                        step=step,
                        segment=event.get("segment_id"),
                        window=event.get("window_id"),
                        invocation=event["invocation_id"],
                        family=event["family"],
                        command=label,
                        kind=kind,
                        logical=lid,
                        call=cid,
                        requests=requests,
                        next_request=after,
                        tool_in_input=(cid in included) if after else None,
                        truncated=truncated,
                        result=event.get("result"),
                        receipt=rec,
                        activity=aid,
                        attempt=event.get("attempt_id"),
                        link=link,
                        exit_code=event.get("exit_code"),
                        shell_exit=outer,
                    )
                )
    bad_windows = [
        wid
        for wid, w in windows.items()
        if not (
            w.get("clean_close")
            and w.get("sqlite_verified")
            and w.get("state") == "closed"
            and w.get("committed_count") == counts[wid]
        )
    ]
    return dict(
        run=archive["run_id"],
        windows=len(windows),
        incomplete_windows=bad_windows,
        gaps=archive.get("gaps"),
        usage=usage,
        cost=sum(costs) if costs and None not in costs else None,
        activity_count=len(activities) if store.is_file() else None,
        incomplete_activities=[
            dict(worker=w, activity=a, **v)
            for (w, a), v in activities.items()
            if not v["ended"] or v["exit_code"] is None
        ],
        local_checks=checks,
        calls=calls,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    for directory in parser.parse_args().runs:
        print(json.dumps(audit_run(directory), separators=(",", ":")))
