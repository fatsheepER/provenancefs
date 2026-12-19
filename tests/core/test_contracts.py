"""Unit tests for pf_core.contracts."""

from __future__ import annotations

import base64

import pytest

from pf_core.contracts import (
    MAX_AT_BASE_STDIN_BYTES,
    PF_TRACE_LEGACY_SCHEMA_VERSION,
    PF_TRACE_SCHEMA_VERSION,
    RPC_SCHEMA_VERSION,
    AccessMode,
    CasObjectRef,
    DeadEndRecord,
    RpcCancelFrame,
    RpcRequestFrame,
    RpcResponseFrame,
    StaleArtifactRecord,
    Tier,
    TraceEventFrame,
    TraceEventKind,
    VersionedPathRef,
    cas_relpath_for_sha256,
    normalize_relpath,
    parse_rpc_client_frame,
    validate_identifier,
    validate_sha256,
)

SAMPLE_SHA = "a1b2c3d4" * 8


def test_identifier_and_sha256_validation() -> None:
    assert validate_identifier("TB4-R1-4.2-PF-001", field_name="run_id") == "TB4-R1-4.2-PF-001"
    assert validate_identifier("w1_session.01", field_name="session_id") == "w1_session.01"
    with pytest.raises(ValueError):
        validate_identifier("", field_name="run_id")
    with pytest.raises(ValueError):
        validate_identifier("../escape", field_name="run_id")

    assert validate_sha256(SAMPLE_SHA) == SAMPLE_SHA
    assert cas_relpath_for_sha256(SAMPLE_SHA) == f"cas/sha256/a1/b2/{SAMPLE_SHA}"
    with pytest.raises(ValueError):
        validate_sha256("A1" * 32)  # must be lowercase hex
    with pytest.raises(ValueError):
        validate_sha256("deadbeef")


def test_normalize_relpath() -> None:
    assert normalize_relpath("submission/solve.py") == "submission/solve.py"
    assert normalize_relpath("/results/./walk.npz") == "results/walk.npz"
    assert normalize_relpath("a/b/../c.py") == "a/c.py"
    with pytest.raises(ValueError):
        normalize_relpath("../outside.py")
    with pytest.raises(ValueError):
        normalize_relpath("/")
    with pytest.raises(ValueError):
        normalize_relpath("bad\x00name")


def test_tier_cas_version_stale_and_dead_end_records() -> None:
    assert (Tier.SOURCE.value, Tier.ARTIFACT.value, Tier.SCRATCH.value) == (1, 2, 3)
    assert Tier.ARTIFACT.label == "artifact"

    cas_ref = CasObjectRef(path="results/walk.npz", sha256=SAMPLE_SHA, size=4096, mtime_ns=123456)
    assert cas_ref.cas_relpath == f"cas/sha256/a1/b2/{SAMPLE_SHA}"

    vref = VersionedPathRef(path="results/walk.npz", version=2, tier=Tier.ARTIFACT, sha256=SAMPLE_SHA)
    assert vref.handle == "results/walk.npz@v2"
    with pytest.raises(ValueError):
        VersionedPathRef(path="__pycache__/x.pyc", version=1, tier=Tier.SCRATCH)

    stale = StaleArtifactRecord(
        artifact_path="results/walk.npz",
        artifact_version=1,
        producer_act_id="act_001",
        input_path="submission/solve.py",
        built_from_version=1,
        current_version=3,
    )
    assert stale.format_compact() == "results/walk.npz@v1 (from submission/solve.py@v1, now @v3)"

    noted = DeadEndRecord(
        dead_end_id="d1",
        session_id="w2",
        base_pub=4,
        target_paths=("submission/solve.py",),
        touched_symbols=("step_solver",),
        last_failed_act_id="act_010",
        last_exit_code=1,
        diff_blob_sha256=SAMPLE_SHA,
        note="explicit Euler diverged at t=0.4s",
        created_at="2026-12-03T06:00:00Z",
    )
    assert noted.eligible_for_passive_notice is True

    silent = DeadEndRecord(
        dead_end_id="d2",
        session_id="w2",
        base_pub=4,
        target_paths=("submission/solve.py",),
        touched_symbols=(),
        last_failed_act_id=None,
        last_exit_code=None,
        diff_blob_sha256=None,
        note="   ",
        created_at="2026-12-03T06:01:00Z",
    )
    assert silent.eligible_for_passive_notice is False

    with pytest.raises(ValueError):
        DeadEndRecord(
            dead_end_id="bad_id",
            session_id="w2",
            base_pub=0,
            target_paths=(),
            touched_symbols=(),
            last_failed_act_id=None,
            last_exit_code=None,
            diff_blob_sha256=None,
            note="",
            created_at="2026-12-03T06:01:00Z",
        )


def test_rpc_request_cancel_response_frames() -> None:
    stdin_raw = b"input payload\n"
    req = RpcRequestFrame(
        argv=("run", "--at-base", "--", "python3", "-"),
        cwd="/app",
        attempt_id="att_001",
        session_id="w1",
        worker_id="w1",
        stdin_b64=base64.b64encode(stdin_raw).decode("ascii"),
    )
    wire = req.to_jsonl()
    assert wire.endswith(b"\n")
    parsed = parse_rpc_client_frame(wire)
    assert isinstance(parsed, RpcRequestFrame)
    assert parsed == req
    assert parsed.decode_stdin() == stdin_raw
    assert parsed.schema_version == RPC_SCHEMA_VERSION

    # Legacy `attempt` key from SWE-Milestone C/Python clients remains accepted.
    legacy = parse_rpc_client_frame('{"argv":["status"],"cwd":"/app","attempt":"att_legacy"}\n')
    assert isinstance(legacy, RpcRequestFrame)
    assert legacy.attempt_id == "att_legacy"

    # Minimal cancel frame sent by C11 client on SIGTERM/SIGINT.
    cancel_min = parse_rpc_client_frame(b'{"cancel":true}\n')
    assert isinstance(cancel_min, RpcCancelFrame)
    assert cancel_min.cancel is True

    cancel_full = RpcCancelFrame(signal=15, reason="SIGTERM")
    assert parse_rpc_client_frame(cancel_full.to_jsonl()) == cancel_full

    resp = RpcResponseFrame(exit_code=0, stdout="ok\n", stderr="", cancelled=False)
    assert RpcResponseFrame.from_jsonl(resp.to_jsonl()) == resp

    oversized_b64 = base64.b64encode(b"x" * (MAX_AT_BASE_STDIN_BYTES + 1)).decode("ascii")
    with pytest.raises(ValueError):
        RpcRequestFrame(argv=("run", "--at-base"), cwd="/app", stdin_b64=oversized_b64)


def test_trace_event_frames_round_trip_and_validation() -> None:
    events = [
        TraceEventFrame(
            kind=TraceEventKind.CMD_START,
            ts_ns=1_000,
            pid=101,
            attempt_id="att_1",
            cmd="python3 solve.py",
            cwd="/app",
        ),
        TraceEventFrame(
            kind=TraceEventKind.OPEN,
            ts_ns=2_000,
            pid=102,
            ppid=101,
            attempt_id="att_1",
            syscall="openat",
            path="/app/results/walk.npz",
            mode=AccessMode.TRUNCATE,
            flags=0x241,
        ),
        TraceEventFrame(
            kind=TraceEventKind.RENAME,
            ts_ns=3_000,
            pid=102,
            syscall="renameat2",
            path="/app/results/walk.npz.tmp",
            dst_path="/app/results/walk.npz",
        ),
        TraceEventFrame(
            kind=TraceEventKind.CMD_END,
            ts_ns=4_000,
            pid=101,
            exit_code=0,
            duration_ms=12,
        ),
    ]
    for ev in events:
        line = ev.to_jsonl()
        assert line.endswith("\n")
        roundtrip = TraceEventFrame.from_jsonl(line)
        assert roundtrip == ev
        # Python-built frames without an explicit schema are legacy open-semantics frames.
        assert roundtrip.schema_version == PF_TRACE_LEGACY_SCHEMA_VERSION

    v3_frames = [
        TraceEventFrame(
            kind=TraceEventKind.READ,
            ts_ns=5_000,
            pid=102,
            syscall="pread64",
            path="/app/cfg.txt",
            extra={"open_id": 7, "fd": 3, "result": "data", "bytes": 12},
            schema_version=PF_TRACE_SCHEMA_VERSION,
        ),
        TraceEventFrame(
            kind=TraceEventKind.MAP,
            ts_ns=6_000,
            pid=102,
            syscall="mmap",
            path="/app/cfg.txt",
            extra={"open_id": 7, "fd": 3, "prot": 1, "map_flags": 2},
            schema_version=PF_TRACE_SCHEMA_VERSION,
        ),
    ]
    for ev in v3_frames:
        roundtrip = TraceEventFrame.from_jsonl(ev.to_jsonl())
        assert roundtrip == ev
        assert roundtrip.schema_version == PF_TRACE_SCHEMA_VERSION
    # A JSONL line without `schema_version` is a legacy frame.
    legacy_line = '{"kind":"proc_exit","ts_ns":1,"pid":2}'
    assert TraceEventFrame.from_jsonl(legacy_line).schema_version == PF_TRACE_LEGACY_SCHEMA_VERSION

    with pytest.raises(ValueError):
        TraceEventFrame(kind=TraceEventKind.OPEN, ts_ns=1, pid=10)
    with pytest.raises(ValueError):
        TraceEventFrame(kind=TraceEventKind.READ, ts_ns=1, pid=10)
    with pytest.raises(ValueError):
        TraceEventFrame(kind=TraceEventKind.MAP, ts_ns=1, pid=10)
    with pytest.raises(ValueError):
        TraceEventFrame(kind=TraceEventKind.RENAME, ts_ns=1, pid=10, path="/app/a")
    with pytest.raises(ValueError):
        TraceEventFrame(kind=TraceEventKind.CMD_END, ts_ns=1, pid=10)
