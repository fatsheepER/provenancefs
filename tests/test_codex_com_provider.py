"""Unit tests for OpenAI gpt-6.2-sol transport timeouts, presets, and Responses error classification."""

from __future__ import annotations

import http.client
import io
import json
import socket
import ssl
import threading
import time
from typing import Any

import pytest

import pf_runner.host_provider as hp
from pf_runner.host_provider import (
    DEFAULT_CONNECT_TIMEOUT_SECONDS,
    DEFAULT_IDLE_TIMEOUT_SECONDS,
    GoUsageLimitError,
    Provider,
    ProviderError,
    RequestCancelled,
    _CancelGuard,
    _CancellableHTTPConnection,
    _CancellableHTTPSConnection,
    incompatible_history_error,
    is_usage_limit_error,
    send,
    server_error,
)


def _local_provider(
    port: int,
    *,
    protocol: str = "responses",
    connect_timeout_seconds: float = 0.15,
    timeout_seconds: float = 2.0,
    max_request_seconds: float = 5.0,
) -> Provider:
    path = "/v1/responses" if protocol == "responses" else "/v1/chat/completions"
    return Provider(
        provider="openai" if protocol == "responses" else "opencode",
        endpoint=f"http://127.0.0.1:{port}{path}",
        model="gpt-6.2-sol" if protocol == "responses" else "deepseek-v4.1-flash",
        api_key_env="PF_TEST_API_KEY",
        reasoning_effort="high",
        reasoning_field=None if protocol == "responses" else "reasoning_content",
        protocol=protocol,
        allow_insecure_local=True,
        connect_timeout_seconds=connect_timeout_seconds,
        timeout_seconds=timeout_seconds,
        max_request_seconds=max_request_seconds,
    )


def _responses_ok_sse() -> bytes:
    event = {
        "type": "response.completed",
        "response": {
            "id": "resp_ok",
            "model": "gpt-6.2-sol",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "slow-ttfb-ok"}],
                }
            ],
            "usage": {"input_tokens": 100, "output_tokens": 12},
        },
    }
    body = f"event: response.completed\ndata: {json.dumps(event)}\n\n".encode()
    return (
        b"HTTP/1.1 200 OK\r\n"
        b"Content-Type: text/event-stream\r\n"
        b"Connection: close\r\n\r\n"
        + body
    )


def _chat_ok_sse() -> bytes:
    chunk = {
        "id": "chat_ok",
        "model": "deepseek-v4.1-flash",
        "choices": [{"index": 0, "delta": {"content": "slow-ttfb-ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 12},
    }
    body = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()
    return (
        b"HTTP/1.1 200 OK\r\n"
        b"Content-Type: text/event-stream\r\n"
        b"Connection: close\r\n\r\n"
        + body
    )


# ---------------------------------------------------------------------------
# 1. Separate connect vs response-header (TTFB) timeout (real sockets + mocks)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cancellable", [False, True])
@pytest.mark.parametrize("protocol", ["responses", "chat_completions"])
def test_send_ttfb_survives_past_connect_timeout_within_response_timeout(
    monkeypatch: pytest.MonkeyPatch,
    cancellable: bool,
    protocol: str,
) -> None:
    monkeypatch.setenv("PF_TEST_API_KEY", "test-secret")
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(1)

    payload = _responses_ok_sse() if protocol == "responses" else _chat_ok_sse()

    def _delayed_header_server() -> None:
        conn, _ = srv.accept()
        try:
            conn.recv(4096)
            # Exceed connect_timeout_seconds (0.15s) before sending HTTP headers,
            # while staying well within response_timeout (2.0s).
            time.sleep(0.35)
            conn.sendall(payload)
        finally:
            conn.close()
            srv.close()

    t = threading.Thread(target=_delayed_header_server, daemon=True)
    t.start()
    try:
        provider = _local_provider(
            port,
            protocol=protocol,
            connect_timeout_seconds=0.15,
            timeout_seconds=2.0,
            max_request_seconds=5.0,
        )
        observed: dict[str, Any] = {}
        cancel_fn = (lambda: False) if cancellable else None
        msg = send(provider, "sess-ttfb-ok", "{}", observed, should_cancel=cancel_fn)
        assert msg["content"] == "slow-ttfb-ok"
        assert observed["http_status"] == 200
        assert observed["done"] is True
    finally:
        t.join(timeout=3.0)


@pytest.mark.parametrize("cancellable", [False, True])
def test_send_ttfb_fails_when_exceeding_response_timeout(
    monkeypatch: pytest.MonkeyPatch,
    cancellable: bool,
) -> None:
    monkeypatch.setenv("PF_TEST_API_KEY", "test-secret")
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(1)

    release = threading.Event()

    def _stalled_header_server() -> None:
        conn, _ = srv.accept()
        try:
            conn.recv(4096)
            release.wait(timeout=5.0)
        finally:
            conn.close()
            srv.close()

    t = threading.Thread(target=_stalled_header_server, daemon=True)
    t.start()
    try:
        provider = _local_provider(
            port,
            protocol="responses",
            connect_timeout_seconds=0.15,
            timeout_seconds=0.35,
            max_request_seconds=5.0,
        )
        cancel_fn = (lambda: False) if cancellable else None
        t0 = time.monotonic()
        with pytest.raises(ProviderError) as exc_info:
            send(provider, "sess-ttfb-timeout", "{}", {}, should_cancel=cancel_fn)
        elapsed = time.monotonic() - t0
        assert exc_info.value.kind == "transient"
        assert exc_info.value.retryable is True
        # Must survive past connect_timeout (0.15s) and fail near response_timeout (0.35s).
        assert elapsed >= 0.25, f"Timed out too early ({elapsed:.3f}s); connect_timeout leaked into getresponse()"
        assert elapsed < 1.5, f"Timed out too late ({elapsed:.3f}s); response_timeout was not enforced"
    finally:
        release.set()
        t.join(timeout=3.0)


@pytest.mark.parametrize("cancellable", [False, True])
def test_send_ttfb_bounded_by_max_request_seconds_when_smaller(
    monkeypatch: pytest.MonkeyPatch,
    cancellable: bool,
) -> None:
    monkeypatch.setenv("PF_TEST_API_KEY", "test-secret")
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(1)

    release = threading.Event()

    def _stalled_header_server() -> None:
        conn, _ = srv.accept()
        try:
            conn.recv(4096)
            release.wait(timeout=5.0)
        finally:
            conn.close()
            srv.close()

    t = threading.Thread(target=_stalled_header_server, daemon=True)
    t.start()
    try:
        provider = _local_provider(
            port,
            protocol="responses",
            connect_timeout_seconds=0.15,
            timeout_seconds=5.0,
            max_request_seconds=0.35,
        )
        cancel_fn = (lambda: False) if cancellable else None
        t0 = time.monotonic()
        with pytest.raises(ProviderError) as exc_info:
            send(provider, "sess-max-req", "{}", {}, should_cancel=cancel_fn)
        elapsed = time.monotonic() - t0
        assert exc_info.value.kind == "transient"
        assert exc_info.value.retryable is True
        assert elapsed >= 0.25
        assert elapsed < 1.5
    finally:
        release.set()
        t.join(timeout=3.0)


@pytest.mark.parametrize("cancellable", [False, True])
def test_https_tls_handshake_bounded_by_connect_timeout_not_response_timeout(cancellable: bool) -> None:
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(1)

    release = threading.Event()

    def _stalled_tls_server() -> None:
        conn, _ = srv.accept()
        try:
            # Accept TCP immediately, then never send TLS ServerHello.
            release.wait(timeout=5.0)
        finally:
            conn.close()
            srv.close()

    t = threading.Thread(target=_stalled_tls_server, daemon=True)
    t.start()

    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    try:
        guard = _CancelGuard(lambda: False) if cancellable else None
        cm: Any = guard if guard is not None else _NullCM()
        with cm:
            conn = _CancellableHTTPSConnection(
                "127.0.0.1",
                port,
                timeout=0.15,
                context=ctx,
                _cancel_guard=guard,
                _response_timeout=5.0,
            )
            t0 = time.monotonic()
            with pytest.raises(TimeoutError):
                conn.connect()
            elapsed = time.monotonic() - t0
            conn.close()
        assert elapsed < 1.0, f"TLS handshake took {elapsed:.3f}s; expected connect_timeout=0.15s"
    finally:
        release.set()
        t.join(timeout=3.0)


class _NullCM:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_args: Any) -> None:
        return None


class _RecordingSocket:
    """Fake socket recording timeout transitions through connect -> TLS handshake -> request/getresponse."""

    def __init__(self, initial_timeout: float | None, response_bytes: bytes) -> None:
        self._timeout = initial_timeout
        self.timeout_history: list[tuple[str, float | None]] = [("connect", initial_timeout)]
        self._response_bytes = response_bytes
        self.closed = False
        self.shutdown_called = False

    def gettimeout(self) -> float | None:
        return self._timeout

    def settimeout(self, timeout: float | None) -> None:
        self._timeout = timeout
        self.timeout_history.append(("settimeout", timeout))

    def setsockopt(self, *_args: Any) -> None:
        return None

    def sendall(self, _data: bytes) -> None:
        self.timeout_history.append(("sendall", self._timeout))

    def send(self, data: bytes) -> int:
        self.timeout_history.append(("send", self._timeout))
        return len(data)

    def makefile(self, _mode: str) -> io.BytesIO:
        self.timeout_history.append(("makefile", self._timeout))
        return io.BytesIO(self._response_bytes)

    def do_handshake(self) -> None:
        self.timeout_history.append(("do_handshake", self._timeout))

    def shutdown(self, _how: int) -> None:
        self.shutdown_called = True

    def close(self) -> None:
        self.closed = True


@pytest.mark.parametrize("cancellable", [False, True])
def test_https_send_uses_30s_connect_and_300s_response_timeout_for_gpt_62_sol(
    monkeypatch: pytest.MonkeyPatch,
    cancellable: bool,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    recorded_sockets: list[_RecordingSocket] = []
    sse_wire = _responses_ok_sse()

    class _FakeSSLContext:
        check_hostname = True

        def wrap_socket(
            self,
            sock: _RecordingSocket,
            *,
            server_hostname: str | None = None,
            do_handshake_on_connect: bool = True,
        ) -> _RecordingSocket:
            _ = server_hostname
            sock.timeout_history.append(("wrap_socket", sock.gettimeout()))
            if do_handshake_on_connect:
                sock.do_handshake()
            return sock

    def _fake_cancellable_create_connection(
        _address: tuple[str, int],
        timeout: float | None,
        _source_address: tuple[str, int] | None = None,
        *,
        guard: _CancelGuard,
    ) -> _RecordingSocket:
        sock = _RecordingSocket(timeout, sse_wire)
        guard.register_socket(sock)
        recorded_sockets.append(sock)
        return sock

    def _fake_stdlib_create_connection(
        _address: tuple[str, int],
        timeout: float | None = None,
        _source_address: tuple[str, int] | None = None,
    ) -> _RecordingSocket:
        sock = _RecordingSocket(timeout, sse_wire)
        recorded_sockets.append(sock)
        return sock

    monkeypatch.setattr(hp, "_cancellable_create_connection", _fake_cancellable_create_connection)
    monkeypatch.setattr(socket, "create_connection", _fake_stdlib_create_connection)
    monkeypatch.setattr(http.client, "_create_https_context", lambda _vsn: _FakeSSLContext())

    provider = Provider.openai_gpt_62_sol()
    observed: dict[str, Any] = {}
    cancel_fn = (lambda: False) if cancellable else None
    msg = send(provider, "sess-https", "{}", observed, should_cancel=cancel_fn)

    assert msg["content"] == "slow-ttfb-ok"
    assert observed["http_status"] == 200
    assert len(recorded_sockets) == 1
    history = recorded_sockets[0].timeout_history

    # Connect and TLS handshake MUST both observe connect_timeout (30.0s).
    assert history[0] == ("connect", 30.0)
    assert ("wrap_socket", 30.0) in history
    assert ("do_handshake", 30.0) in history

    # Immediately after TLS handshake, socket timeout switches to response_timeout (480.0s)
    # before sending request bytes or reading response headers (makefile / getresponse).
    handshake_idx = history.index(("do_handshake", 30.0))
    set_resp_idx = history.index(("settimeout", 480.0))
    makefile_idx = history.index(("makefile", 480.0))
    send_events = [i for i, (op, val) in enumerate(history) if op in ("send", "sendall") and val == 480.0]
    assert handshake_idx < set_resp_idx < makefile_idx
    assert send_events and all(set_resp_idx < i < makefile_idx for i in send_events)


@pytest.mark.parametrize("cancellable", [False, True])
def test_http_connection_connect_updates_timeout_for_both_paths(
    monkeypatch: pytest.MonkeyPatch,
    cancellable: bool,
) -> None:
    sse_wire = _responses_ok_sse()
    sock = _RecordingSocket(30.0, sse_wire)
    if cancellable:
        monkeypatch.setattr(hp, "_cancellable_create_connection", lambda _a, _t, _s=None, *, guard: sock)
        guard = _CancelGuard(lambda: False)
        with guard:
            conn = _CancellableHTTPConnection(
                "127.0.0.1",
                80,
                timeout=30.0,
                _cancel_guard=guard,
                _response_timeout=300.0,
            )
            conn.connect()
            assert conn.sock is sock
            assert sock.gettimeout() == 300.0
            assert sock.timeout_history[:2] == [("connect", 30.0), ("settimeout", 300.0)]
    else:
        monkeypatch.setattr(socket, "create_connection", lambda _a, _t=None, _s=None: sock)
        conn = _CancellableHTTPConnection(
            "127.0.0.1",
            80,
            timeout=30.0,
            _cancel_guard=None,
            _response_timeout=300.0,
        )
        conn.connect()
        assert conn.sock is sock
        assert sock.gettimeout() == 300.0
        assert sock.timeout_history[:2] == [("connect", 30.0), ("settimeout", 300.0)]


def test_send_cancellable_still_aborts_promptly_during_extended_ttfb_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PF_TEST_API_KEY", "test-secret")
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(1)

    release = threading.Event()
    accepted = threading.Event()

    def _hanging_server() -> None:
        conn, _ = srv.accept()
        accepted.set()
        try:
            conn.recv(4096)
            release.wait(timeout=10.0)
        finally:
            conn.close()
            srv.close()

    t = threading.Thread(target=_hanging_server, daemon=True)
    t.start()

    cancel = threading.Event()

    def _trigger() -> None:
        accepted.wait(timeout=2.0)
        # Cancel after connect_timeout (0.15s) has already elapsed during TTFB wait.
        time.sleep(0.3)
        cancel.set()

    threading.Thread(target=_trigger, daemon=True).start()

    try:
        provider = _local_provider(
            port,
            protocol="responses",
            connect_timeout_seconds=0.15,
            timeout_seconds=30.0,
            max_request_seconds=60.0,
        )
        t0 = time.monotonic()
        with pytest.raises(RequestCancelled):
            send(provider, "sess-cancel-ttfb", "{}", {}, should_cancel=cancel.is_set)
        elapsed = time.monotonic() - t0
        assert elapsed >= 0.25
        assert elapsed < 1.5
    finally:
        release.set()
        t.join(timeout=3.0)


# ---------------------------------------------------------------------------
# 2. Provider preset idle timeouts
# ---------------------------------------------------------------------------


def test_provider_preset_idle_timeouts() -> None:
    assert DEFAULT_CONNECT_TIMEOUT_SECONDS == 30.0
    assert DEFAULT_IDLE_TIMEOUT_SECONDS == 180.0

    gpt = Provider.openai_gpt_62_sol()
    assert gpt.timeout_seconds == 480.0
    assert gpt.connect_timeout_seconds == 30.0

    gpt_custom = Provider.openai_gpt_62_sol(timeout_seconds=450.0)
    assert gpt_custom.timeout_seconds == 450.0

    ds = Provider.opencode_deepseek_v41_flash()
    assert ds.timeout_seconds == 180.0
    assert ds.connect_timeout_seconds == 30.0


# ---------------------------------------------------------------------------
# 3. Hardened Responses API error classification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "payload"),
    [
        (
            429,
            {
                "error": {
                    "type": "billing_not_active",
                    "code": "billing_hard_limit_reached",
                    "message": "Billing hard limit has been reached",
                }
            },
        ),
        (
            400,
            {
                "error": {
                    "type": "invalid_request_error",
                    "code": "billing_hard_limit_reached",
                    "message": "Your request was rejected as a result of billing limits.",
                }
            },
        ),
        (403, {"error": {"message": "Organization billing limit exceeded"}}),
        (429, {"error": {"message": "billing-hard-limit reached for project"}}),
        (429, {"error": {"message": "Monthly billing-limit reached"}}),
    ],
)
def test_billing_hard_limit_maps_to_usage_limit_error(status: int, payload: dict[str, Any]) -> None:
    err = server_error(status, payload)
    assert isinstance(err, GoUsageLimitError)
    assert err.kind == "usage_limit"
    assert err.retryable is False
    assert err.http_status == status


def test_unrelated_billing_wording_does_not_trigger_usage_limit() -> None:
    assert not is_usage_limit_error(400, "Invalid billing address provided")
    err = server_error(400, {"error": {"type": "invalid_request_error", "message": "Invalid billing address provided"}})
    assert not isinstance(err, GoUsageLimitError)
    assert err.kind == "rejected"


@pytest.mark.parametrize("status", [400, 422])
@pytest.mark.parametrize(
    "message",
    [
        "Unsupported field: reasoning_content",
        "Invalid reasoning_details payload",
        "Missing reasoning_signature for turn",
        "Corrupt encrypted_content blob",
        "The encrypted content for item rs_0123456789abcdef could not be verified.",
        "Item 'fc_6851abcd1234' of type 'function_call' was provided without its required 'reasoning' item: 'rs_6851abcd5678'.",
        "Item 'msg_123' of type 'message' was provided without its required 'reasoning' item.",
        "Item 'rs_6851abcd5678' of type 'reasoning' was provided without its required following item.",
        'Item of type "function_call" cannot be sent without a preceding reasoning item.',
        "Could not decrypt reasoning item from input history.",
        "Unable to decrypt payload for previous turn.",
        "Item with id 'rs_682f1a2b3c' not found.",
        "Item with id 'fc_682f1a2b3c-01' not found.",
        "Invalid input: item 'rs_abc123' is not allowed when store=false.",
        "Invalid input item 'fc_xyz_99' cannot be replayed.",
        "Missing required reasoning item for fc_abc123.",
        "Invalid value for 'input[3].id': 'rs_bad123' does not exist.",
    ],
)
def test_expanded_incompatible_history_classification(status: int, message: str) -> None:
    payload = {"error": {"type": "invalid_request_error", "message": message}}
    err = server_error(status, payload)
    assert err.kind == "incompatible_history", f"Expected incompatible_history for: {message!r}, got {err.kind!r}"
    assert err.retryable is False
    assert err.http_status == status


@pytest.mark.parametrize(
    "payload",
    [
        {"error": {"type": "invalid_request_error", "message": "Missing required parameter: 'model'"}},
        {
            "error": {
                "type": "invalid_request_error",
                "message": "Invalid value for 'reasoning.effort': 'ultra' is not supported.",
            }
        },
        {
            "error": {
                "type": "invalid_request_error",
                "message": "Unsupported parameter: 'temperature' is not supported with this model.",
            }
        },
        {
            "error": {
                "type": "invalid_request_error",
                "message": "Invalid type for 'tools[0].parameters': expected an object, but got a string instead.",
            }
        },
        {
            "error": {
                "type": "invalid_request_error",
                "message": "Invalid schema for function 'fc_helper': missing additionalProperties.",
            }
        },
        {
            "error": {
                "type": "invalid_request_error",
                "message": "Invalid value for 'input[0].role': 'bogus' is not valid.",
            }
        },
        {"error": {"type": "invalid_request_error", "message": "JSON parse error at line 1 column 12"}},
        {"error": {"type": "invalid_request_error", "message": "Unsupported value for 'reasoning.summary'"}},
    ],
)
def test_ordinary_400_validation_errors_remain_rejected(payload: dict[str, Any]) -> None:
    err = server_error(400, payload)
    assert err.kind == "rejected", f"False positive classification {err.kind!r} for {payload!r}"
    assert err.retryable is False
    assert not incompatible_history_error(payload["error"]["message"])


def test_context_length_400_takes_precedence_over_incompatible_history() -> None:
    err = server_error(
        400,
        {
            "error": {
                "type": "invalid_request_error",
                "code": "context_length_exceeded",
                "message": "Your input exceeds the context window of this model.",
            }
        },
    )
    assert err.kind == "context_length"
