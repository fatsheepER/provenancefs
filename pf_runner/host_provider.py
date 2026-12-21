"""Host-side streaming LLM provider transport (Chat Completions & Responses API).

Supports:
- OpenCode Go (`deepseek-v4.1-flash`, OpenAI-compatible Chat Completions SSE)
- OpenAI Responses API (`gpt-6.2-sol`, Responses SSE with encrypted reasoning)
- Canonical `ModelUsage` accounting across Chat Completions and Responses schemas
- Explicit `GoUsageLimitError` detection for quota/usage-limit exhaustion
- Layered timeouts (connect/open timeout -> idle stream timeout -> total request timeout)
- Infinite exponential-backoff network retry for transient failures (`max_retries=None`)
"""

from __future__ import annotations

import contextlib
import copy
import errno
import http.client
import inspect
import json
import os
import re
import selectors
import socket
import ssl
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

from pf_runner.contracts import DEFAULT_COMPACT_TAIL_TOKENS

SUPPORTED_PROTOCOLS = ("chat_completions", "responses")
VALID_REASONING_EFFORTS = ("low", "medium", "high", "xhigh", "max")
VALID_REASONING_SUMMARIES = ("auto", "concise", "detailed")
_CHAT_REASONING_EFFORTS = ("none", *VALID_REASONING_EFFORTS)

DEFAULT_COMPACT_FRACTION = 0.70
DEFAULT_COMPACT_MAX_TOKENS = 220_000
DEFAULT_CONNECT_TIMEOUT_SECONDS = 30.0
DEFAULT_IDLE_TIMEOUT_SECONDS = 180.0
DEFAULT_RESPONSES_IDLE_TIMEOUT_SECONDS = 480.0
DEFAULT_RESPONSES_REASONING_SUMMARY = "concise"
DEFAULT_MAX_REQUEST_SECONDS = 1200.0
DEFAULT_BACKOFF_SECONDS = 2.0
DEFAULT_MAX_BACKOFF_SECONDS = 60.0

# ---------------------------------------------------------------------------
# Base 6 tool schemas (shared between Chat Completions & Responses API)
# ---------------------------------------------------------------------------

TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "bash": {
        "description": (
            "Run a shell command from the workspace root (timeout-bounded; omit leading `cd`). "
            "Use bash for tests, builds, linters, and repository/CLI commands. "
            "Use read_file, search_files, glob_files, edit_file, and write_file for file inspection and edits."
        ),
        "properties": {
            "command": {"type": "string", "description": "Shell command to execute"},
            "timeout_sec": {
                "type": "integer",
                "description": "Optional timeout in seconds (default 120, max 600)",
            },
        },
        "required": ["command"],
    },
    "read_file": {
        "description": (
            "Read a UTF-8 text file with 1-based line numbers (`<line>\\t<text>`). "
            "Supports optional start_line/end_line pagination (defaults to 250 lines from start_line)."
        ),
        "properties": {
            "path": {"type": "string", "description": "Workspace-relative file path"},
            "start_line": {"type": "integer", "description": "Optional 1-based starting line number (default 1)"},
            "end_line": {
                "type": "integer",
                "description": "Optional 1-based inclusive ending line number (default start_line + 249)",
            },
        },
        "required": ["path"],
    },
    "write_file": {
        "description": "Create or atomically overwrite a UTF-8 file.",
        "properties": {
            "path": {"type": "string", "description": "Workspace-relative file path"},
            "content": {"type": "string", "description": "Full UTF-8 contents to write"},
        },
        "required": ["path", "content"],
    },
    "edit_file": {
        "description": (
            "Edit a UTF-8 file using either single replacement (`old`, `new`, optional `replace_all`) "
            "or atomic multi-hunk replacements (`edits: [{old, new, replace_all?}]`)."
        ),
        "properties": {
            "path": {"type": "string", "description": "Workspace-relative file path"},
            "old": {"type": "string", "description": "Exact old text (single-edit mode; mutually exclusive with edits)"},
            "new": {"type": "string", "description": "Replacement text (single-edit mode; mutually exclusive with edits)"},
            "replace_all": {
                "type": "boolean",
                "description": "Replace all occurrences instead of requiring a unique match (default false)",
            },
            "edits": {
                "type": "array",
                "description": "Atomic ordered list of edits (mutually exclusive with old/new)",
                "items": {
                    "type": "object",
                    "properties": {
                        "old": {"type": "string", "description": "Exact old text to replace"},
                        "new": {"type": "string", "description": "Replacement text"},
                        "replace_all": {
                            "type": "boolean",
                            "description": "Replace all occurrences for this edit (default false)",
                        },
                    },
                    "required": ["old", "new"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["path"],
    },
    "search_files": {
        "description": (
            "Search workspace text files by regular expression with optional path, glob, context_lines, "
            "ignore_case, and max_results filters. Automatically skips Tier 3/VCS directories and binaries."
        ),
        "properties": {
            "pattern": {"type": "string", "description": "Regular expression pattern"},
            "path": {"type": "string", "description": "Optional relative subdirectory or single file path"},
            "glob": {"type": "string", "description": "Optional filename/path glob filter such as '*.py' or '*.{c,h}'"},
            "context_lines": {
                "type": "integer",
                "description": "Optional context lines before and after each match (0-5, default 0)",
            },
            "ignore_case": {"type": "boolean", "description": "Case-insensitive matching (default false)"},
            "max_results": {
                "type": "integer",
                "description": "Maximum matching lines to return (default 100, max 500)",
            },
        },
        "required": ["pattern"],
    },
    "glob_files": {
        "description": (
            "List workspace paths matching a glob, sorted deterministically. "
            "Automatically skips Tier 3/VCS directories."
        ),
        "properties": {
            "pattern": {"type": "string", "description": "Relative glob such as **/*.py or *.c"},
            "path": {"type": "string", "description": "Optional relative subdirectory to search within"},
            "max_results": {
                "type": "integer",
                "description": "Maximum number of matching paths to return (default 200, max 1000)",
            },
        },
        "required": ["pattern"],
    },
}

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": spec["description"],
            "parameters": {
                "type": "object",
                "properties": spec["properties"],
                "required": list(spec["required"]),
                "additionalProperties": False,
            },
        },
    }
    for name, spec in TOOL_SCHEMAS.items()
]


def _make_nullable(schema: dict[str, Any]) -> dict[str, Any]:
    prop_type = schema.get("type")
    if isinstance(prop_type, str) and prop_type != "null":
        schema["type"] = [prop_type, "null"]
    elif isinstance(prop_type, list) and "null" not in prop_type:
        schema["type"] = [*prop_type, "null"]
    return schema


def _strictify_schema(schema: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(schema, dict):
        return schema
    schema_type = schema.get("type")
    is_object = schema_type == "object" or (isinstance(schema_type, list) and "object" in schema_type)
    if is_object and isinstance(schema.get("properties"), dict):
        orig_required = set(schema.get("required") or ())
        props = schema["properties"]
        for key, prop_schema in props.items():
            if isinstance(prop_schema, dict):
                _strictify_schema(prop_schema)
                if key not in orig_required:
                    _make_nullable(prop_schema)
        schema["required"] = list(props.keys())
        schema["additionalProperties"] = False
    elif is_object:
        schema["additionalProperties"] = False
    items = schema.get("items")
    if isinstance(items, dict):
        _strictify_schema(items)
    elif isinstance(items, list):
        for sub in items:
            if isinstance(sub, dict):
                _strictify_schema(sub)
    for combiner in ("anyOf", "oneOf", "allOf"):
        branches = schema.get(combiner)
        if isinstance(branches, list):
            for sub in branches:
                if isinstance(sub, dict):
                    _strictify_schema(sub)
    return schema


def _has_object_properties(params: Any) -> bool:
    return (
        isinstance(params, dict)
        and params.get("type") == "object"
        and isinstance(params.get("properties"), dict)
    )


def responses_tools(tools: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Convert Chat Completions tool schemas to OpenAI Responses API strict tool format."""
    source = TOOLS if tools is None else tools
    converted: list[dict[str, Any]] = []
    for tool in source:
        if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            fn = tool["function"]
            explicit_strict = fn.get("strict")
            params = fn.get("parameters")
            can_strictify = _has_object_properties(params)
            if explicit_strict is False:
                strict = False
            elif can_strictify:
                strict = True
            else:
                strict = bool(explicit_strict) if explicit_strict is not None else False
            item: dict[str, Any] = {"type": "function", "name": fn["name"], "strict": strict}
            if "description" in fn:
                item["description"] = fn["description"]
            if "parameters" in fn:
                item["parameters"] = (
                    _strictify_schema(copy.deepcopy(params)) if strict and can_strictify else copy.deepcopy(params)
                )
            converted.append(item)
        elif tool.get("type") == "function":
            item = copy.deepcopy(tool)
            explicit_strict = item.get("strict")
            params = item.get("parameters")
            can_strictify = _has_object_properties(params)
            if explicit_strict is False:
                item["strict"] = False
            elif can_strictify:
                item["strict"] = True
                item["parameters"] = _strictify_schema(copy.deepcopy(params))
            elif "strict" not in item or item["strict"] is None:
                item["strict"] = False
            else:
                item["strict"] = bool(item["strict"])
            converted.append(item)
        else:
            converted.append(copy.deepcopy(tool))
    return converted


RESPONSES_TOOLS = responses_tools(TOOLS)


# ---------------------------------------------------------------------------
# ModelUsage accounting
# ---------------------------------------------------------------------------


OBSERVED_RESPONSE_HEADER_ALLOWLIST: tuple[str, ...] = (
    "x-request-id",
    "openai-version",
    "openai-processing-ms",
)


def _valid_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _valid_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _capture_whitelisted_response_headers(headers: Any, observed: dict[str, Any]) -> None:
    """Record ONLY non-secret whitelisted provider response headers into `observed`."""
    if headers is None:
        return
    captured: dict[str, str] = {}
    existing = observed.get("response_headers")
    if isinstance(existing, dict):
        for k, v in existing.items():
            lk = str(k).strip().lower()
            if lk in OBSERVED_RESPONSE_HEADER_ALLOWLIST and isinstance(v, str) and v.strip():
                captured[lk] = v.strip()
    items: list[tuple[Any, Any]] = []
    if hasattr(headers, "items") and callable(headers.items):
        with contextlib.suppress(Exception):
            items = list(headers.items())
    for raw_k, raw_v in items:
        lk = str(raw_k).strip().lower()
        if lk in OBSERVED_RESPONSE_HEADER_ALLOWLIST and raw_v is not None:
            val = str(raw_v).strip()
            if val:
                captured[lk] = val
    if captured:
        observed["response_headers"] = captured


@dataclass(frozen=True, slots=True)
class ModelUsage:
    """Normalized token and cost accounting across Chat Completions and Responses API."""

    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    cost: float | None = None
    cache_write_tokens: int = 0
    cache_write_ttl_30m_tokens: int = 0
    cache_write_ttl_12h_tokens: int = 0
    billing_source: str | None = None
    opencode_list_cost: float | None = None
    opencode_allowance: float | None = None

    @property
    def uncached_input_tokens(self) -> int:
        return max(0, self.input_tokens - self.cached_tokens)

    @property
    def regular_uncached_input_tokens(self) -> int:
        return max(0, self.input_tokens - self.cached_tokens - self.cache_write_tokens)

    @property
    def visible_output_tokens(self) -> int:
        return max(0, self.output_tokens - self.reasoning_tokens)

    @property
    def fuse_charge(self) -> int:
        """Uncached input tokens plus output tokens (used for token fuse accounting)."""
        if self.input_tokens > 0 or self.output_tokens > 0:
            return self.uncached_input_tokens + max(0, self.output_tokens)
        if self.total_tokens > 0:
            return max(0, self.total_tokens - self.cached_tokens)
        return 0

    def __add__(self, other: ModelUsage) -> ModelUsage:
        if not isinstance(other, ModelUsage):
            return NotImplemented
        # Blank-when-missing invariant (DEF-1.1-02): never fold `None + 0.0 -> 0.0`.
        combined_cost = (
            (self.cost + other.cost) if (self.cost is not None and other.cost is not None) else None
        )
        combined_oc_list = (
            (self.opencode_list_cost + other.opencode_list_cost)
            if (self.opencode_list_cost is not None and other.opencode_list_cost is not None)
            else None
        )
        combined_oc_allowance = (
            (self.opencode_allowance + other.opencode_allowance)
            if (self.opencode_allowance is not None and other.opencode_allowance is not None)
            else None
        )
        if self.billing_source == other.billing_source:
            combined_billing = self.billing_source
        elif self.billing_source is None:
            combined_billing = other.billing_source
        elif other.billing_source is None:
            combined_billing = self.billing_source
        else:
            combined_billing = "mixed"
        return ModelUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            cost=combined_cost,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            cache_write_ttl_30m_tokens=self.cache_write_ttl_30m_tokens + other.cache_write_ttl_30m_tokens,
            cache_write_ttl_12h_tokens=self.cache_write_ttl_12h_tokens + other.cache_write_ttl_12h_tokens,
            billing_source=combined_billing,
            opencode_list_cost=combined_oc_list,
            opencode_allowance=combined_oc_allowance,
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cached_tokens": self.cached_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total_tokens,
            "uncached_input_tokens": self.uncached_input_tokens,
            "regular_uncached_input_tokens": self.regular_uncached_input_tokens,
            "visible_output_tokens": self.visible_output_tokens,
            "fuse_charge": self.fuse_charge,
        }
        if self.cache_write_ttl_30m_tokens or self.cache_write_ttl_12h_tokens:
            payload["cache_write_ttl_30m_tokens"] = self.cache_write_ttl_30m_tokens
            payload["cache_write_ttl_12h_tokens"] = self.cache_write_ttl_12h_tokens
        if self.cost is not None:
            payload["cost"] = self.cost
        if self.billing_source is not None:
            payload["billing_source"] = self.billing_source
        if self.opencode_list_cost is not None:
            payload["opencode_list_cost"] = self.opencode_list_cost
        if self.opencode_allowance is not None:
            payload["opencode_allowance"] = self.opencode_allowance
        return payload

    @classmethod
    def from_usage_dict(cls, usage: dict[str, Any] | None) -> ModelUsage:
        """Parse usage from OpenAI Chat Completions, Responses API, or OpenCode Go payloads."""
        if not isinstance(usage, dict):
            return cls()

        # Extract cached & cache-write tokens from nested details or top-level keys.
        cached = 0
        cache_write = 0
        cache_write_30m = 0
        cache_write_12h = 0
        for details_key in ("prompt_tokens_details", "input_tokens_details"):
            details = usage.get(details_key)
            if isinstance(details, dict):
                v = _valid_int(details.get("cached_tokens"))
                if v is not None:
                    cached = max(0, v)
                cw = _valid_int(details.get("cache_write_tokens"))
                if cw is not None:
                    cache_write = max(0, cw)
                cw_details = details.get("cache_write_tokens_details")
                if isinstance(cw_details, dict):
                    t30 = _valid_int(cw_details.get("ttl_30m_tokens"))
                    t12 = _valid_int(cw_details.get("ttl_12h_tokens"))
                    if t30 is not None:
                        cache_write_30m = max(0, t30)
                    if t12 is not None:
                        cache_write_12h = max(0, t12)
                break
        else:
            for key in ("cached_tokens", "prompt_cache_hit_tokens"):
                v = _valid_int(usage.get(key))
                if v is not None:
                    cached = max(0, v)
                    break

        # Extract OpenCode Go subscription metadata & fallback cache-write counts if present.
        billing_source: str | None = None
        opencode_list_cost: float | None = None
        opencode_allowance: float | None = None
        oc = usage.get("opencode")
        if isinstance(oc, dict):
            raw_bs = oc.get("billing_source")
            if isinstance(raw_bs, str) and raw_bs.strip():
                billing_source = raw_bs.strip().lower()
            opencode_list_cost = _valid_float(oc.get("list_cost"))
            opencode_allowance = _valid_float(oc.get("allowance"))
            oc_tokens = oc.get("tokens")
            if isinstance(oc_tokens, dict) and cache_write == 0:
                cw5 = _valid_int(oc_tokens.get("cache_write_5m")) or 0
                cw1 = _valid_int(oc_tokens.get("cache_write_1h")) or 0
                if cw5 > 0 or cw1 > 0:
                    cache_write = max(0, cw5) + max(0, cw1)

        # Extract reasoning tokens from completion/output details if present.
        reasoning = 0
        for details_key in ("completion_tokens_details", "output_tokens_details"):
            details = usage.get(details_key)
            if isinstance(details, dict):
                v = _valid_int(details.get("reasoning_tokens"))
                if v is not None:
                    reasoning = max(0, v)
                    break
        else:
            v = _valid_int(usage.get("reasoning_tokens"))
            if v is not None:
                reasoning = max(0, v)

        prompt_tokens = _valid_int(usage.get("prompt_tokens"))
        completion_tokens = _valid_int(usage.get("completion_tokens"))
        input_tokens = _valid_int(usage.get("input_tokens"))
        output_tokens = _valid_int(usage.get("output_tokens"))
        total_tokens = _valid_int(usage.get("total_tokens"))

        if prompt_tokens is not None or completion_tokens is not None:
            inp = max(0, prompt_tokens or 0)
            out = max(0, completion_tokens or 0)
        elif input_tokens is not None or output_tokens is not None:
            inp = max(0, input_tokens or 0)
            out = max(0, output_tokens or 0)
        else:
            inp = 0
            out = 0

        tot = max(0, total_tokens) if total_tokens is not None else (inp + out)
        # DEF-1.1-02: OpenCode Go subscription returns `usage.cost = 0` (meaning zero per-call
        # overage within subscription), NOT `$0.00` marginal cash spend. Keep `cost = None`
        # and report `opencode_list_cost` / `opencode_allowance` separately.
        cost = None if billing_source == "go" else _valid_float(usage.get("cost"))

        return cls(
            input_tokens=inp,
            output_tokens=out,
            cached_tokens=cached,
            reasoning_tokens=reasoning,
            total_tokens=tot,
            cost=cost,
            cache_write_tokens=cache_write,
            cache_write_ttl_30m_tokens=cache_write_30m,
            cache_write_ttl_12h_tokens=cache_write_12h,
            billing_source=billing_source,
            opencode_list_cost=opencode_list_cost,
            opencode_allowance=opencode_allowance,
        )


# ---------------------------------------------------------------------------
# Provider configuration
# ---------------------------------------------------------------------------


def _messages_to_responses_input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert canonical session messages to OpenAI Responses API input items."""
    items: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role")
        if role == "system":
            items.append({"role": "developer", "content": msg.get("content", "")})
        elif role == "user":
            items.append({"role": "user", "content": msg.get("content", "")})
        elif role == "assistant":
            outputs = msg.get("responses_output")
            if isinstance(outputs, list):
                items.extend(outputs)
            else:
                content = msg.get("content")
                if content:
                    items.append({"role": "assistant", "content": content})
                for tc in msg.get("tool_calls") or ():
                    fn = tc.get("function") or {}
                    items.append(
                        {
                            "type": "function_call",
                            "call_id": tc["id"],
                            "name": fn["name"],
                            "arguments": fn["arguments"],
                        }
                    )
        elif role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": msg["tool_call_id"],
                    "output": msg["content"],
                }
            )
    return items


@dataclass(frozen=True)
class Provider:
    """Host-side LLM provider endpoint, protocol, timeout, retry, and compaction settings."""

    provider: str
    endpoint: str
    model: str
    api_key_env: str
    reasoning_effort: str | None = "high"
    context_window: int = 200_000
    compact_fraction: float = DEFAULT_COMPACT_FRACTION
    compact_threshold_tokens: int | None = None
    compact_tail_tokens: int = DEFAULT_COMPACT_TAIL_TOKENS
    max_input_messages: int = 800
    token_fuse: int | None = None
    max_output_tokens: int = 32_768
    max_retries: int | None = None  # None => infinite exponential-backoff retry on transient errors
    max_incomplete_retries: int = 2
    backoff_seconds: float = DEFAULT_BACKOFF_SECONDS
    max_backoff_seconds: float = DEFAULT_MAX_BACKOFF_SECONDS
    connect_timeout_seconds: float = DEFAULT_CONNECT_TIMEOUT_SECONDS
    timeout_seconds: float = DEFAULT_IDLE_TIMEOUT_SECONDS
    max_request_seconds: float = DEFAULT_MAX_REQUEST_SECONDS
    replay_family: str = "deepseek-chat"
    reasoning_field: str | None = "reasoning_content"
    protocol: str = "chat_completions"
    prompt_cache_ttl: str | None = None
    allow_insecure_local: bool = False
    reasoning_summary: str | None = None

    @classmethod
    def load(cls, path: str | Path) -> Provider:
        with Path(path).open(encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        if not isinstance(data, dict):
            raise ValueError(f"Expected mapping in provider config: {path}")
        return cls(**data)

    @classmethod
    def opencode_deepseek_v41_flash(
        cls,
        *,
        endpoint: str = "https://opencode.ai/inference/go/openai/v1/chat/completions",
        api_key_env: str = "OPENCODE_API_KEY",
        context_window: int = 1_000_000,
        compact_threshold_tokens: int | None = None,
        compact_tail_tokens: int = DEFAULT_COMPACT_TAIL_TOKENS,
        max_retries: int | None = None,
    ) -> Provider:
        """Preset for OpenCode Go `deepseek-v4.1-flash` via Chat Completions."""
        return cls(
            provider="opencode",
            endpoint=endpoint,
            model="deepseek-v4.1-flash",
            api_key_env=api_key_env,
            protocol="chat_completions",
            replay_family="deepseek-chat",
            reasoning_effort="high",
            reasoning_field="reasoning_content",
            context_window=context_window,
            compact_fraction=DEFAULT_COMPACT_FRACTION,
            compact_threshold_tokens=compact_threshold_tokens,
            compact_tail_tokens=compact_tail_tokens,
            max_output_tokens=65_536,
            max_retries=max_retries,
        )

    @classmethod
    def openai_gpt_62_sol(
        cls,
        *,
        endpoint: str = "https://api.openai.com/v1/responses",
        api_key_env: str = "OPENAI_API_KEY",
        context_window: int = 1_000_000,
        compact_threshold_tokens: int | None = None,
        compact_tail_tokens: int = DEFAULT_COMPACT_TAIL_TOKENS,
        max_retries: int | None = None,
        timeout_seconds: float = DEFAULT_RESPONSES_IDLE_TIMEOUT_SECONDS,
        reasoning_summary: str | None = DEFAULT_RESPONSES_REASONING_SUMMARY,
    ) -> Provider:
        """Preset for OpenAI `gpt-6.2-sol` via Responses API."""
        return cls(
            provider="openai",
            endpoint=endpoint,
            model="gpt-6.2-sol",
            api_key_env=api_key_env,
            protocol="responses",
            replay_family="openai-responses",
            reasoning_effort="medium",
            reasoning_field=None,
            context_window=context_window,
            compact_fraction=DEFAULT_COMPACT_FRACTION,
            compact_threshold_tokens=compact_threshold_tokens,
            compact_tail_tokens=compact_tail_tokens,
            max_output_tokens=65_536,
            max_retries=max_retries,
            timeout_seconds=timeout_seconds,
            reasoning_summary=reasoning_summary,
        )

    def __post_init__(self) -> None:
        url = urlsplit(self.endpoint)
        is_local = url.hostname in ("127.0.0.1", "localhost", "::1")
        valid_scheme = url.scheme == "https" or (self.allow_insecure_local and is_local and url.scheme == "http")
        if not valid_scheme or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError("Expected a credential-free HTTPS provider endpoint")
        if self.protocol not in SUPPORTED_PROTOCOLS:
            raise ValueError(f"Unsupported protocol: {self.protocol!r}")
        if self.protocol == "responses":
            if self.reasoning_effort is not None and self.reasoning_effort not in VALID_REASONING_EFFORTS:
                raise ValueError(f"Unsupported reasoning_effort for responses protocol: {self.reasoning_effort!r}")
            if self.reasoning_summary is not None and self.reasoning_summary not in VALID_REASONING_SUMMARIES:
                raise ValueError(f"Unsupported reasoning_summary for responses protocol: {self.reasoning_summary!r}")
        else:
            if self.reasoning_effort is not None and self.reasoning_effort not in _CHAT_REASONING_EFFORTS:
                raise ValueError(f"Unsupported reasoning_effort: {self.reasoning_effort!r}")
            if self.reasoning_summary is not None:
                raise ValueError(
                    f"Unsupported reasoning_summary for {self.protocol} protocol: {self.reasoning_summary!r}"
                )
            if self.reasoning_field not in (None, "reasoning_content", "reasoning"):
                raise ValueError("Unsupported assistant reasoning field")
        if self.prompt_cache_ttl is not None and (
            not isinstance(self.prompt_cache_ttl, str) or not self.prompt_cache_ttl.strip()
        ):
            raise ValueError("Invalid prompt_cache_ttl")
        if (
            not 0 < self.compact_fraction < 1
            or min(self.max_output_tokens, self.context_window) <= 0
            or (
                self.token_fuse is not None
                and (isinstance(self.token_fuse, bool) or self.token_fuse < 0)
            )
            or (self.compact_threshold_tokens is not None and self.compact_threshold_tokens <= 0)
            or self.compact_tail_tokens < 0
            or self.max_input_messages <= 4
            or (self.max_retries is not None and self.max_retries < 0)
            or self.max_incomplete_retries < 0
            or self.connect_timeout_seconds <= 0
            or self.timeout_seconds <= 0
            or self.max_request_seconds <= 0
            or self.backoff_seconds < 0
            or self.max_backoff_seconds < 0
        ):
            raise ValueError("Invalid host-loop provider limits")

    @property
    def effective_compact_threshold_tokens(self) -> int:
        """Return effective Tier 2 compaction token threshold (explicit override or min(70% window, 220K))."""
        if self.compact_threshold_tokens is not None:
            return int(self.compact_threshold_tokens)
        return max(1, min(int(self.context_window * self.compact_fraction), DEFAULT_COMPACT_MAX_TOKENS))

    @property
    def identity(self) -> dict[str, Any]:
        ident: dict[str, Any] = {
            "provider": self.provider,
            "model": self.model,
            "endpoint": self.endpoint,
            "effort": self.reasoning_effort,
            "replay_family": self.replay_family,
            "reasoning_field": self.reasoning_field,
        }
        if self.protocol != "chat_completions":
            ident["protocol"] = self.protocol
        return ident

    def render_clock(self, payload, refs, step, remaining):
        from pf_runner.cache_observations import digest, join_clock

        supported = (
            self.protocol == "responses"
            and self.provider == "openai"
            and self.endpoint == "https://api.openai.com/v1/responses"
            and self.model in {"gpt-6.2-sol", "gpt-6.2-astra"}
        )
        field = "input" if "input" in payload else "messages"
        n = len(payload[field]) - len(refs.get("notice_inputs") or []) - int(bool(refs.get("review")))
        base = payload.get("instructions")
        refs["render"] = dict(
            version=1,
            carrier="instructions" if supported else "message",
            instructions=base,
            persistent=digest(payload[field][:n]),
            size=n,
        )
        if remaining is None or step is None:
            return
        clock = {
            "role": "user",
            "content": (
                f"Step {step} budget remaining at dispatch: {remaining:.3f} s. "
                "This host clock supersedes process timers. Tool timeouts and operator wall limits are separate."
            ),
        }
        refs["render"]["timed"] = True
        refs["step_clock"] = clock
        if supported:
            payload["instructions"] = join_clock(base, clock)
        else:
            payload[field] = [*payload[field], clock]

    def body(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        max_output_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Build a wire-ready Chat Completions or Responses API request payload."""
        out_limit = self.max_output_tokens if max_output_tokens is None else int(max_output_tokens)
        if self.protocol == "responses":
            payload: dict[str, Any] = {
                "model": self.model,
                "stream": True,
                "store": False,
                "include": ["reasoning.encrypted_content"],
                "max_output_tokens": out_limit,
                "input": _messages_to_responses_input(messages),
            }
            if tools:
                payload["tools"] = responses_tools(tools)
            reasoning_cfg: dict[str, Any] = {}
            if self.reasoning_effort is not None:
                reasoning_cfg["effort"] = self.reasoning_effort
            if self.reasoning_summary is not None:
                reasoning_cfg["summary"] = self.reasoning_summary
            if reasoning_cfg:
                payload["reasoning"] = reasoning_cfg
            if self.prompt_cache_ttl is not None:
                payload["prompt_cache_options"] = {"ttl": self.prompt_cache_ttl}
            return payload

        payload = {
            "model": self.model,
            "thinking": {"type": "enabled"},
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": out_limit,
            "messages": messages,
        }
        if tools:
            payload["tools"] = tools
        if self.reasoning_effort is not None:
            payload = {
                "model": self.model,
                "reasoning_effort": self.reasoning_effort,
                **{k: v for k, v in payload.items() if k != "model"},
            }
        return payload


# ---------------------------------------------------------------------------
# Error classification (including GoUsageLimitError)
# ---------------------------------------------------------------------------


class ProviderError(RuntimeError):
    """Typed provider/network failure raised by host transport."""

    def __init__(
        self,
        kind: str,
        message: str,
        partial_response: dict[str, Any] | None = None,
        *,
        retryable: bool = False,
        http_status: int | None = None,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.partial_response = partial_response
        self.retryable = bool(retryable)
        self.http_status = http_status
        self.retry_after_s = retry_after_s


class GoUsageLimitError(ProviderError):
    """Explicit OpenCode Go / provider usage or quota limit exhaustion error.

    Never retried as a transient network error; transitions the run cleanly to
    `PauseReason.USAGE_LIMIT` after full checkpoint persistence.
    """

    def __init__(
        self,
        message: str,
        partial_response: dict[str, Any] | None = None,
        *,
        http_status: int | None = None,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(
            "usage_limit",
            message,
            partial_response=partial_response,
            retryable=False,
            http_status=http_status,
            retry_after_s=retry_after_s,
        )


class RequestCancelled(ProviderError):
    """Raised when an in-flight provider HTTP/SSE request is cancelled via `should_cancel`."""

    def __init__(
        self,
        message: str = "request cancelled",
        partial_response: dict[str, Any] | None = None,
        *,
        http_status: int | None = None,
    ) -> None:
        super().__init__(
            "interrupted",
            message,
            partial_response=partial_response,
            retryable=False,
            http_status=http_status,
        )


def input_item_limit_error(description: str) -> bool:
    """Return True when a gateway error reports exceeding the input item or message count limit."""
    return bool(
        re.search(
            r"too many (?:input[_ -])?(?:items|messages)|"
            r"(?:exceed(?:s|ed)? (?:the )?(?:maximum|limit)(?: of)?|maximum(?: number)? of) "
            r"(?:[\d,]+ )?(?:input[_ -])?(?:items|messages)|"
            r"(?:input[_ -])?(?:items|messages) (?:count )?(?:limit|exceed(?:s|ed)?|(?:is |are )?too (?:long|many))|"
            r"\b1[,]?000 (?:input[_ -])?(?:items|messages)",
            description,
            re.IGNORECASE,
        )
    )


def context_limit_error(description: str) -> bool:
    """Return True when an error indicates model context window or message count overflow."""
    return bool(
        re.search(
            r"context[_ -](?:length|window)[_ -](?:exceed(?:ed|s)|overflow|limit|(?:is )?too (?:long|large))|"
            r"maximum context (?:length|window)|(?:input|prompt)(?: is| was)?[_ -]too[_ -]long|"
            r"exceed(?:s|ed)? (?:the |this )?(?:model(?:'s)? )?context (?:window|length)",
            description,
            re.IGNORECASE,
        )
        or input_item_limit_error(description)
    )


_USAGE_LIMIT_RE = re.compile(
    r"GoUsageLimitError|FreeUsageLimitError|"
    r"insufficient[_ -](?:quota|balance|credit)s?|"
    r"quota[_ -](?:exceeded|exhausted)|"
    r"billing[_ -](?:hard[_ -])?limit|"
    r"(?:usage|spend|subscription|plan|go|daily|weekly|monthly)[_ -]limit[_ -](?:reached|exceeded|exhausted)|"
    r"usage[_ -]limit[_ -]for|out of credits|"
    r"opencode\s+go.{0,40}limit|"
    r"(?:余额|额度)(?:不足|用尽|耗尽)",
    re.IGNORECASE,
)

_INCOMPATIBLE_HISTORY_RE = re.compile(
    r"reasoning_content|reasoning_details|reasoning_signature|encrypted[_ -]content|"
    r"without its required\b.{0,80}\breasoning\b|"
    r"of type ['\"]?(?:reasoning|function_call|message)['\"]?.{0,120}\b(?:reasoning|without its required)\b|"
    r"\b(?:could not|unable to|failed to)\s+decrypt\b",
    re.IGNORECASE | re.DOTALL,
)

_RESPONSES_ITEM_ID_RE = re.compile(r"(?<![A-Za-z0-9_-])(?:rs|fc)_[A-Za-z0-9_-]+(?![A-Za-z0-9_-])")

_RESPONSES_ITEM_CONTEXT_RE = re.compile(
    r"(?:^|\b|_)(?:"
    r"invalid[_ -](?:input|item)|"
    r"not[_ -]found|"
    r"does not exist|"
    r"missing[_ -]reasoning|"
    r"without its required|"
    r"unrecognized[_ -]item|unknown[_ -]item|"
    r"(?:could not|cannot)\s+be\s+(?:verified|decrypted)"
    r")\b|"
    r"\bmissing\b.{0,40}\b(?:reasoning|item)\b|"
    r"\b(?:item|input(?:\[\d+\])?)\b.{0,40}\b(?:invalid|not valid|not[_ -]found|missing|unrecognized|unknown)\b|"
    r"\breasoning\b",
    re.IGNORECASE | re.DOTALL,
)


_REASONING_SUMMARY_UNSUPPORTED_RE = re.compile(
    r"verified to generate reasoning summar(?:y|ies)|"
    r"(?:unsupported|invalid|unknown|unrecognized).{0,80}reasoning[._]summary|"
    r"reasoning[._]summary.{0,80}(?:not supported|unsupported|does not support|not allowed|not permitted|not available|requires verification|must be verified)",
    re.IGNORECASE | re.DOTALL,
)


def reasoning_summary_unsupported_error(description: str) -> bool:
    """Return True when a 400/422 error indicates unverified org or unsupported `reasoning.summary`."""
    return bool(_REASONING_SUMMARY_UNSUPPORTED_RE.search(description))


def incompatible_history_error(description: str) -> bool:
    """Return True when a 400/422 error indicates incompatible reasoning or Responses item history."""
    if _INCOMPATIBLE_HISTORY_RE.search(description):
        return True
    return bool(_RESPONSES_ITEM_ID_RE.search(description) and _RESPONSES_ITEM_CONTEXT_RE.search(description))

_NON_TRANSIENT_HTTP_STATUSES = frozenset({401, 403, 404, 405, 413, 415})

_TRANSIENT_ERROR_CODES = frozenset(
    {
        "upstream_error",
        "upstream_timeout",
        "upstream_unavailable",
        "upstream_overloaded",
        "upstream_failure",
        "upstream_failed",
        "upstream_connect_error",
        "upstream_connection_error",
        "upstream_gateway_error",
        "upstream_server_error",
        "upstream_rate_limit",
        "bad_gateway",
        "gateway_error",
        "gateway_timeout",
        "service_unavailable",
        "temporarily_unavailable",
        "server_error",
        "internal_server_error",
        "internal_error",
        "overloaded",
        "overloaded_error",
        "rate_limit_error",
        "rate_limit_exceeded",
        "too_many_requests",
        "request_timeout",
        "timeout_error",
        "transient_error",
    }
)

_TRANSIENT_GATEWAY_RE = re.compile(
    r"\bupstream[_ -](?:"
    r"error|timeout|timed[_ -]?out|unavailable|overloaded|failure|failed|"
    r"gateway|server[_ -]error|rate[_ -]?limit|"
    r"connect(?:ion)?[_ -](?:error|refused|reset|closed|failed|timeout)|"
    r"request[_ -](?:failed|timed[_ -]?out|timeout)|"
    r"service[_ -](?:error|unavailable|timeout)"
    r")\b|"
    r"\bupstream\b.{0,40}\b(?:(?:returned|responded(?:\s+with)?|status(?:\s+code)?)\s+(?:http\s+)?|http\s+)(?:408|425|429|5\d\d)\b|"
    r"\b(?:bad[_ -]gateway|gateway[_ -](?:timeout|error)|"
    r"(?:service[_ -](?:is[_ -])?)?temporarily[_ -]unavailable|service[_ -]unavailable|"
    r"internal[_ -]server[_ -]error|"
    r"too[_ -]many[_ -]requests|rate[_ -]limit(?:[_ -](?:error|exceeded|reached))|"
    r"overloaded(?:[_ -]error)?|"
    r"connection[_ -](?:reset|refused|closed|aborted|timed[_ -]?out)|"
    r"context[_ -]deadline[_ -]exceeded)\b",
    re.IGNORECASE,
)


def _is_transient_status_code(value: Any) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    if isinstance(value, int):
        code = value
    elif isinstance(value, str) and value.strip().isdigit():
        code = int(value.strip())
    else:
        return False
    return code in (408, 425, 429) or 500 <= code < 600


def transient_gateway_error(description: str, fields: dict[str, Any] | None = None) -> bool:
    """Return True when a structured error payload or message indicates a transient upstream failure."""
    if isinstance(fields, dict):
        for key in ("code", "status", "status_code"):
            if _is_transient_status_code(fields.get(key)):
                return True
        for key in ("type", "code", "name"):
            val = fields.get(key)
            if isinstance(val, str):
                normalized = re.sub(r"[\s-]+", "_", val.strip().lower())
                if normalized in _TRANSIENT_ERROR_CODES:
                    return True
    return bool(_TRANSIENT_GATEWAY_RE.search(description))


def _extract_error_fields(data: Any) -> dict[str, Any]:
    if isinstance(data, dict):
        nested = data.get("error")
        if isinstance(nested, dict):
            merged: dict[str, Any] = {}
            for key in ("type", "code", "name", "message", "detail", "status", "status_code", "retry_after", "reset_after"):
                val = nested.get(key)
                if val in (None, ""):
                    val = data.get(key)
                if val not in (None, ""):
                    merged[key] = val
            return merged
        fields = dict(data)
        if nested not in (None, "") and not isinstance(nested, bool):
            nested_str = str(nested)
            existing = fields.get("message")
            if existing in (None, ""):
                fields["message"] = nested_str
            elif nested_str not in str(existing):
                fields["message"] = f"{nested_str}: {existing}"
        return fields
    if isinstance(data, str) and data.strip():
        return {"message": data}
    return {}


def _parse_retry_after(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return max(0.0, float(value))
    if isinstance(value, str):
        s = value.strip()
        try:
            return max(0.0, float(s))
        except ValueError:
            return None
    return None


def is_usage_limit_error(status: int, description: str, fields: dict[str, Any] | None = None) -> bool:
    """Detect OpenCode Go usage limits and quota exhaustion across HTTP statuses & payloads."""
    if status == 402:
        return True
    if _USAGE_LIMIT_RE.search(description):
        return True
    if isinstance(fields, dict):
        for key in ("type", "code", "name"):
            val = fields.get(key)
            if isinstance(val, str) and _USAGE_LIMIT_RE.search(val):
                return True
    return False


def server_error(status: int, data: Any, *, retry_after_s: float | None = None) -> ProviderError:
    """Classify an HTTP or SSE error payload into `GoUsageLimitError` or typed `ProviderError`."""
    fields = _extract_error_fields(data)
    description = " ".join(
        str(fields[k]) for k in ("type", "code", "name", "message", "detail") if fields.get(k) not in (None, "")
    ).strip()
    effective_retry_after = retry_after_s
    if effective_retry_after is None:
        effective_retry_after = _parse_retry_after(fields.get("retry_after") or fields.get("reset_after"))

    msg = f"HTTP {status} {description[:1000]}".strip()
    if is_usage_limit_error(status, description, fields):
        return GoUsageLimitError(msg, http_status=status, retry_after_s=effective_retry_after)
    if (
        status in (408, 425, 429)
        or status >= 500
        or (status not in _NON_TRANSIENT_HTTP_STATUSES and "overloaded" in description.lower())
    ):
        return ProviderError("transient", msg, retryable=True, http_status=status, retry_after_s=effective_retry_after)
    if status in (400, 413, 422) and context_limit_error(description):
        return ProviderError("context_length", msg, http_status=status)
    if status in (400, 422) and incompatible_history_error(description):
        return ProviderError("incompatible_history", msg, http_status=status)
    if status not in _NON_TRANSIENT_HTTP_STATUSES and transient_gateway_error(description, fields):
        return ProviderError("transient", msg, retryable=True, http_status=status, retry_after_s=effective_retry_after)
    return ProviderError("rejected", msg, http_status=status)


def compute_backoff_delay(
    retry_index: int,
    *,
    base_seconds: float = DEFAULT_BACKOFF_SECONDS,
    max_seconds: float = DEFAULT_MAX_BACKOFF_SECONDS,
    retry_after_s: float | None = None,
) -> float:
    """Compute capped exponential backoff delay in seconds (`base * 2**retry_index`)."""
    exp_delay = min(float(max_seconds), float(base_seconds) * (2 ** max(0, int(retry_index))))
    if retry_after_s is not None and retry_after_s > 0:
        return min(float(max_seconds), max(exp_delay, float(retry_after_s)))
    return exp_delay


# ---------------------------------------------------------------------------
# SSE streaming readers (Chat Completions & Responses API)
# ---------------------------------------------------------------------------


def events(lines: Iterable[bytes]) -> Iterator[str]:
    data: list[str] = []
    for raw in lines:
        line = raw.decode("utf-8").rstrip("\r\n")
        if not line:
            if data:
                yield "\n".join(data)
                data.clear()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip(" "))
    if data:
        yield "\n".join(data)


def sse_events(lines: Iterable[bytes]) -> Iterator[tuple[str | None, str]]:
    """Yield `(event_name, data_str)` pairs from an SSE byte stream."""
    event_name: str | None = None
    data: list[str] = []
    for raw in lines:
        line = raw.decode("utf-8").rstrip("\r\n")
        if not line:
            if data:
                yield event_name, "\n".join(data)
                event_name = None
                data.clear()
        elif line.startswith("event:"):
            event_name = line[6:].lstrip(" ")
        elif line.startswith("data:"):
            data.append(line[5:].lstrip(" "))
    if data:
        yield event_name, "\n".join(data)


def _partial_chat_message(message: dict[str, Any], calls: dict[int, dict[str, Any]]) -> dict[str, Any] | None:
    partial = dict(message)
    if calls:
        partial["tool_calls"] = [call for _, call in sorted(calls.items())]
    has_output = bool(
        partial.get("content")
        or partial.get("reasoning_content")
        or partial.get("reasoning")
        or partial.get("tool_calls")
    )
    return partial if has_output else None


_KNOWN_DELTA_KEYS = frozenset({"role", "content", "reasoning_content", "reasoning", "tool_calls"})
_MAX_UNKNOWN_DELTA_CHARS = 1024


def _record_unknown_delta(unknown_deltas: dict[str, str], key: str, value: Any) -> None:
    if value is None or value == "" or value == [] or value == {}:
        return
    chunk = value if isinstance(value, str) else json.dumps(value, ensure_ascii=True, separators=(",", ":"), default=str)
    existing = unknown_deltas.get(key, "")
    if len(existing) >= _MAX_UNKNOWN_DELTA_CHARS:
        return
    remaining = _MAX_UNKNOWN_DELTA_CHARS - len(existing)
    if existing and not isinstance(value, str):
        chunk = "\n" + chunk
    if len(chunk) > remaining:
        unknown_deltas[key] = existing + chunk[: max(0, remaining - 3)] + "..."
    else:
        unknown_deltas[key] = existing + chunk


def _get_response_socket(response: Any) -> Any | None:
    fp = getattr(response, "fp", None)
    raw = getattr(fp, "raw", None)
    sock = getattr(raw, "_sock", None)
    if sock is not None:
        return sock
    for attr in ("_sock", "sock"):
        candidate = getattr(response, attr, None)
        if candidate is not None and hasattr(candidate, "shutdown"):
            return candidate
    return None


def _close_response(response: Any) -> None:
    close_fn = getattr(response, "close", None)
    if callable(close_fn):
        with contextlib.suppress(Exception):
            close_fn()


def _set_response_timeout(response: Any, seconds: float) -> None:
    sock = _get_response_socket(response)
    if sock is not None and hasattr(sock, "settimeout"):
        with contextlib.suppress(OSError):
            sock.settimeout(seconds)


_CANCEL_POLL_INTERVAL_SECONDS = 0.1


class _CancelGuard:
    """Watches `should_cancel()` in the background and aborts active sockets/streams promptly."""

    def __init__(
        self,
        should_cancel: Callable[[], bool],
        *,
        poll_interval: float = _CANCEL_POLL_INTERVAL_SECONDS,
    ) -> None:
        self._should_cancel = should_cancel
        self._poll_interval = max(0.02, float(poll_interval))
        self._lock = threading.Lock()
        self._done = threading.Event()
        self._cancelled = False
        self._sockets: set[Any] = set()
        self._closers: list[Callable[[], None]] = []
        self._thread: threading.Thread | None = None

    def is_cancelled(self) -> bool:
        with self._lock:
            if self._cancelled:
                return True
        if self._should_cancel():
            self.abort_all()
            return True
        return False

    def register_socket(self, sock: Any) -> None:
        if sock is None:
            return
        with self._lock:
            self._sockets.add(sock)
            already = self._cancelled
        if already:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)

    def unregister_socket(self, sock: Any) -> None:
        if sock is None:
            return
        with self._lock:
            self._sockets.discard(sock)

    def register_closer(self, fn: Callable[[], None]) -> None:
        with self._lock:
            self._closers.append(fn)
            already = self._cancelled
        if already:
            with contextlib.suppress(Exception):
                fn()

    def abort_all(self) -> None:
        with self._lock:
            self._cancelled = True
            sockets = list(self._sockets)
            closers = list(self._closers)
        for sock in sockets:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
        for fn in closers:
            with contextlib.suppress(Exception):
                fn()

    def _watch(self) -> None:
        while not self._done.wait(self._poll_interval):
            try:
                if self._should_cancel():
                    self.abort_all()
                    return
            except Exception:
                return

    def __enter__(self) -> _CancelGuard:
        if self.is_cancelled():
            raise RequestCancelled("request cancelled")
        self._thread = threading.Thread(target=self._watch, name="pf-http-cancel-watch", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self._done.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)


def _cancellable_create_connection(
    address: tuple[str, int],
    timeout: float | None,
    source_address: tuple[str, int] | None = None,
    *,
    guard: _CancelGuard,
) -> socket.socket:
    host, port = address
    last_err: OSError | None = None
    infos = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
    if not infos:
        raise OSError("getaddrinfo returns an empty list")
    for af, socktype, proto, _canonname, sa in infos:
        if guard.is_cancelled():
            raise RequestCancelled("request cancelled")
        sock: socket.socket | None = None
        try:
            sock = socket.socket(af, socktype, proto)
            if source_address:
                sock.bind(source_address)
            sock.setblocking(False)
            err = sock.connect_ex(sa)
            if err in (errno.EINPROGRESS, errno.EWOULDBLOCK, errno.EAGAIN):
                deadline = (time.monotonic() + float(timeout)) if timeout is not None else None
                sel = selectors.DefaultSelector()
                try:
                    sel.register(sock, selectors.EVENT_WRITE)
                    while True:
                        if guard.is_cancelled():
                            raise RequestCancelled("request cancelled")
                        if deadline is not None:
                            rem = deadline - time.monotonic()
                            if rem <= 0:
                                raise TimeoutError("timed out")
                            slice_s = min(_CANCEL_POLL_INTERVAL_SECONDS, rem)
                        else:
                            slice_s = _CANCEL_POLL_INTERVAL_SECONDS
                        if sel.select(timeout=slice_s):
                            break
                finally:
                    sel.close()
                if guard.is_cancelled():
                    raise RequestCancelled("request cancelled")
                so_err = sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR)
                if so_err != 0:
                    raise OSError(so_err, os.strerror(so_err))
            elif err != 0:
                raise OSError(err, os.strerror(err))
            if timeout is None:
                sock.setblocking(True)
            else:
                sock.settimeout(timeout)
            guard.register_socket(sock)
            if guard.is_cancelled():
                raise RequestCancelled("request cancelled")
            return sock
        except RequestCancelled:
            if sock is not None:
                guard.unregister_socket(sock)
                with contextlib.suppress(OSError):
                    sock.close()
            raise
        except OSError as exc:
            last_err = exc
            if sock is not None:
                guard.unregister_socket(sock)
                with contextlib.suppress(OSError):
                    sock.close()
    if last_err is not None:
        raise last_err
    raise OSError("Unable to connect to remote host")


class _CancellableHTTPConnection(http.client.HTTPConnection):
    def __init__(
        self,
        *args: Any,
        _cancel_guard: _CancelGuard | None = None,
        _response_timeout: float | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._cancel_guard = _cancel_guard
        self._response_timeout = _response_timeout

    def connect(self) -> None:
        if self._cancel_guard is not None:
            self.sock = _cancellable_create_connection(
                (self.host, self.port),
                self.timeout,
                self.source_address,
                guard=self._cancel_guard,
            )
            if self._tunnel_host:
                self._tunnel()
            if self._cancel_guard.is_cancelled():
                with contextlib.suppress(OSError):
                    self.sock.close()
                raise RequestCancelled("request cancelled")
        else:
            super().connect()
        if self._response_timeout is not None and self.sock is not None:
            self.sock.settimeout(self._response_timeout)


class _CancellableHTTPSConnection(http.client.HTTPSConnection):
    def __init__(
        self,
        *args: Any,
        _cancel_guard: _CancelGuard | None = None,
        _response_timeout: float | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._cancel_guard = _cancel_guard
        self._response_timeout = _response_timeout

    def connect(self) -> None:
        if self._cancel_guard is not None:
            raw_sock = _cancellable_create_connection(
                (self.host, self.port),
                self.timeout,
                self.source_address,
                guard=self._cancel_guard,
            )
            self.sock = raw_sock
            if self._tunnel_host:
                self._tunnel()
                server_hostname = self._tunnel_host
            else:
                server_hostname = self.host
            if self._cancel_guard.is_cancelled():
                with contextlib.suppress(OSError):
                    raw_sock.close()
                raise RequestCancelled("request cancelled")
            wrapped = self._context.wrap_socket(
                raw_sock,
                server_hostname=server_hostname,
                do_handshake_on_connect=False,
            )
            self.sock = wrapped
            self._cancel_guard.register_socket(wrapped)
            self._cancel_guard.unregister_socket(raw_sock)
            if self._cancel_guard.is_cancelled():
                with contextlib.suppress(OSError):
                    wrapped.close()
                raise RequestCancelled("request cancelled")
            try:
                wrapped.do_handshake()
            except BaseException:
                if self._cancel_guard.is_cancelled():
                    with contextlib.suppress(OSError):
                        wrapped.close()
                    raise RequestCancelled("request cancelled") from None
                raise
            if self._cancel_guard.is_cancelled():
                with contextlib.suppress(OSError):
                    wrapped.close()
                raise RequestCancelled("request cancelled")
        else:
            super().connect()
        if self._response_timeout is not None and self.sock is not None:
            self.sock.settimeout(self._response_timeout)


class _CancellableHTTPHandler(urllib.request.HTTPHandler):
    def __init__(
        self,
        guard: _CancelGuard | None = None,
        *,
        response_timeout: float | None = None,
    ) -> None:
        super().__init__()
        self._guard = guard
        self._response_timeout = response_timeout

    def http_open(self, req: urllib.request.Request) -> http.client.HTTPResponse:
        return self.do_open(
            lambda host, **kw: _CancellableHTTPConnection(
                host,
                _cancel_guard=self._guard,
                _response_timeout=self._response_timeout,
                **kw,
            ),
            req,
        )


class _CancellableHTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(
        self,
        guard: _CancelGuard | None = None,
        *,
        response_timeout: float | None = None,
        context: ssl.SSLContext | None = None,
    ) -> None:
        super().__init__(context=context)
        self._guard = guard
        self._response_timeout = response_timeout

    def https_open(self, req: urllib.request.Request) -> http.client.HTTPResponse:
        return self.do_open(
            lambda host, **kw: _CancellableHTTPSConnection(
                host,
                _cancel_guard=self._guard,
                _response_timeout=self._response_timeout,
                **kw,
            ),
            req,
            context=self._context,
        )


def _accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _sleep_cancellable(
    delay: float,
    *,
    wait: Callable[[float], None],
    should_cancel: Callable[[], bool] | None,
) -> None:
    if delay <= 0:
        return
    if should_cancel is None:
        wait(delay)
        return
    if wait is not time.sleep:
        if should_cancel():
            raise RequestCancelled("request cancelled")
        wait(delay)
        if should_cancel():
            raise RequestCancelled("request cancelled")
        return
    end = time.monotonic() + delay
    while True:
        if should_cancel():
            raise RequestCancelled("request cancelled")
        rem = end - time.monotonic()
        if rem <= 0:
            return
        wait(min(_CANCEL_POLL_INTERVAL_SECONDS, rem))


def read_stream(
    lines: Iterable[bytes],
    observed: dict[str, Any],
    *,
    idle_timeout: float | None = None,
    total_timeout: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    started: float | None = None,
    should_cancel: Callable[[], bool] | None = None,
    _cancel_guard: _CancelGuard | None = None,
) -> dict[str, Any]:
    """Read an OpenAI-compatible Chat Completions SSE stream with layered timeouts and cancellation."""
    message: dict[str, Any] = {"role": "assistant", "content": ""}
    calls: dict[int, dict[str, Any]] = {}
    seen_delta_keys: set[str] = set()
    unknown_deltas: dict[str, str] = {}
    stream_started = clock()
    request_started = stream_started if started is None else started
    last_progress = stream_started
    total_deadline = (request_started + total_timeout) if total_timeout is not None else None
    stats: dict[str, Any] = {
        "raw_lines": 0,
        "comment_lines": 0,
        "sse_events": 0,
        "progress_events": 0,
        "empty_delta_events": 0,
        "first_progress_s": None,
    }
    own_guard = _CancelGuard(should_cancel) if (should_cancel is not None and _cancel_guard is None) else None
    active_guard = _cancel_guard or own_guard

    def _is_cancelled() -> bool:
        if active_guard is not None and active_guard.is_cancelled():
            return True
        return should_cancel is not None and bool(should_cancel())

    def _raise_if_cancelled() -> None:
        if _is_cancelled():
            _close_response(lines)
            raise RequestCancelled("request cancelled", _partial_chat_message(message, calls))

    def _attach_stream_diagnostics() -> None:
        now = clock()
        observed["stream_stats"] = {
            "raw_lines": stats["raw_lines"],
            "comment_lines": stats["comment_lines"],
            "sse_events": stats["sse_events"],
            "progress_events": stats["progress_events"],
            "empty_delta_events": stats["empty_delta_events"],
            "elapsed_s": round(max(0.0, now - request_started), 3),
            "first_progress_s": stats["first_progress_s"],
            "last_progress_age_s": round(max(0.0, now - last_progress), 3),
            "partial_content_chars": len(message.get("content") or ""),
            "partial_reasoning_chars": len(message.get("reasoning") or message.get("reasoning_content") or ""),
            "partial_tool_calls": len(calls),
        }
        if seen_delta_keys:
            observed["delta_keys"] = sorted(seen_delta_keys)
        if unknown_deltas:
            observed["unknown_delta"] = unknown_deltas

    def _check_deadlines() -> None:
        _raise_if_cancelled()
        now = clock()
        limits: list[float] = []
        if total_deadline is not None:
            remaining_total = total_deadline - now
            if remaining_total <= 0:
                raise ProviderError(
                    "transient",
                    f"Stream exceeded max_request_seconds ({total_timeout:g}s)",
                    _partial_chat_message(message, calls),
                    retryable=True,
                )
            limits.append(remaining_total)
        if idle_timeout is not None:
            remaining_idle = (last_progress + idle_timeout) - now
            if remaining_idle <= 0:
                raise ProviderError(
                    "transient",
                    f"Stream stalled without model progress for {idle_timeout:g}s",
                    _partial_chat_message(message, calls),
                    retryable=True,
                )
            limits.append(remaining_idle)
        if limits:
            _set_response_timeout(lines, max(0.05, min(limits)))

    def _timed_lines() -> Iterator[bytes]:
        iterator = iter(lines)
        while True:
            _check_deadlines()
            try:
                raw = next(iterator)
            except StopIteration:
                _raise_if_cancelled()
                return
            except BaseException:
                _raise_if_cancelled()
                raise
            _raise_if_cancelled()
            stats["raw_lines"] += 1
            if raw.startswith(b":"):
                stats["comment_lines"] += 1
            yield raw
            _check_deadlines()

    def _incomplete(reason: str, *, retryable: bool = False) -> ProviderError:
        if seen_delta_keys:
            observed["delta_keys"] = sorted(seen_delta_keys)
        if unknown_deltas:
            observed["unknown_delta"] = unknown_deltas
        return ProviderError("incomplete", reason, _partial_chat_message(message, calls), retryable=retryable)

    entered_own_guard = False
    try:
        if own_guard is not None:
            own_guard.__enter__()
            entered_own_guard = True
        if active_guard is not None:
            sock = _get_response_socket(lines)
            if sock is not None:
                active_guard.register_socket(sock)
            elif callable(getattr(lines, "close", None)):
                active_guard.register_closer(lambda: _close_response(lines))
        _raise_if_cancelled()
        for ev in events(_timed_lines()):
            stats["sse_events"] += 1
            if ev == "[DONE]":
                observed["done"] = True
                now = clock()
                last_progress = now
                stats["progress_events"] += 1
                if stats["first_progress_s"] is None:
                    stats["first_progress_s"] = round(max(0.0, now - request_started), 3)
                break
            chunk = json.loads(ev)
            if "error" in chunk:
                raw_status = chunk.get("status")
                try:
                    err_status = int(raw_status) if raw_status is not None and not isinstance(raw_status, bool) else 400
                except (TypeError, ValueError):
                    err_status = 400
                err = server_error(err_status, chunk)
                err.partial_response = _partial_chat_message(message, calls)
                raise err
            made_progress = False
            observed["model"] = chunk.get("model") or observed.get("model")
            if chunk.get("system_fingerprint"):
                observed["system_fingerprint"] = chunk["system_fingerprint"]
            if chunk.get("usage") is not None:
                observed["usage"] = chunk["usage"]
                made_progress = True
            if chunk.get("id"):
                observed["id"] = chunk["id"]
            for choice in chunk.get("choices", []):
                if choice.get("index", 0) != 0:
                    continue
                if choice.get("finish_reason"):
                    observed["finish"] = choice["finish_reason"]
                    made_progress = True
                delta = choice.get("delta") or {}
                for key, value in delta.items():
                    seen_delta_keys.add(key)
                    if key not in _KNOWN_DELTA_KEYS:
                        _record_unknown_delta(unknown_deltas, key, value)
                    elif (
                        key in ("content", "reasoning_content", "reasoning")
                        and value is not None
                        and not isinstance(value, str)
                    ):
                        _record_unknown_delta(unknown_deltas, f"{key}:{type(value).__name__}", value)
                for key in ("content", "reasoning_content", "reasoning"):
                    val = delta.get(key)
                    if isinstance(val, str):
                        message[key] = message.get(key, "") + val
                        if val:
                            made_progress = True
                tool_calls = delta.get("tool_calls")
                if isinstance(tool_calls, list):
                    for part in tool_calls:
                        index = part["index"]
                        call = calls.setdefault(
                            index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                        )
                        part_id = part.get("id")
                        if part_id:
                            call["id"] += part_id
                            made_progress = True
                        fn = part.get("function") or {}
                        for key in ("name", "arguments"):
                            piece = fn.get(key) or ""
                            if piece:
                                call["function"][key] += piece
                                made_progress = True
                elif tool_calls is not None:
                    _record_unknown_delta(unknown_deltas, f"tool_calls:{type(tool_calls).__name__}", tool_calls)
            if made_progress:
                now = clock()
                last_progress = now
                stats["progress_events"] += 1
                if stats["first_progress_s"] is None:
                    stats["first_progress_s"] = round(max(0.0, now - request_started), 3)
            else:
                stats["empty_delta_events"] += 1
                _check_deadlines()

        _raise_if_cancelled()
        if not observed.get("done") or not observed.get("finish"):
            raise ProviderError(
                "transient",
                "Stream ended before finish_reason and [DONE]",
                _partial_chat_message(message, calls),
                retryable=True,
            )
        if observed["finish"] not in ("stop", "tool_calls"):
            raise _incomplete(f"finish_reason={observed['finish']}")
        if bool(calls) != (observed["finish"] == "tool_calls"):
            raise _incomplete("Tool calls disagree with stream finish", retryable=True)
        if calls:
            ordered = [call for _, call in sorted(calls.items())]
            ids = [call["id"] for call in ordered]
            if not all(ids) or len(set(ids)) != len(ids):
                raise _incomplete("Tool IDs missing or duplicated", retryable=True)
            message["tool_calls"] = ordered
        if not calls and not message["content"].strip():
            raise _incomplete("Empty final assistant response", retryable=True)
        if unknown_deltas:
            observed["unknown_delta"] = unknown_deltas
        return message
    except RequestCancelled:
        _close_response(lines)
        _attach_stream_diagnostics()
        raise
    except TimeoutError:
        if _is_cancelled():
            _close_response(lines)
            _attach_stream_diagnostics()
            raise RequestCancelled("request cancelled", _partial_chat_message(message, calls)) from None
        now = clock()
        _attach_stream_diagnostics()
        if total_deadline is not None and now >= total_deadline - 0.05:
            raise ProviderError(
                "transient",
                f"Stream exceeded max_request_seconds ({total_timeout:g}s)",
                _partial_chat_message(message, calls),
                retryable=True,
            ) from None
        if idle_timeout is not None and now - last_progress >= idle_timeout - 0.05:
            raise ProviderError(
                "transient",
                f"Stream stalled without model progress for {idle_timeout:g}s",
                _partial_chat_message(message, calls),
                retryable=True,
            ) from None
        raise
    except BaseException:
        if _is_cancelled():
            _close_response(lines)
            _attach_stream_diagnostics()
            raise RequestCancelled("request cancelled", _partial_chat_message(message, calls)) from None
        _attach_stream_diagnostics()
        raise
    finally:
        if entered_own_guard and own_guard is not None:
            own_guard.__exit__(None, None, None)


_RESPONSES_PROGRESS_EVENTS = frozenset(
    {
        "response.output_item.added",
        "response.output_text.delta",
        "response.reasoning_summary_text.delta",
        "response.reasoning_text.delta",
        "response.function_call_arguments.delta",
        "response.output_item.done",
        "response.completed",
        "response.incomplete",
        "response.failed",
    }
)


def _extract_responses_text(output_items: list[Any]) -> str:
    parts: list[str] = []
    for item in output_items:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        content = item.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for entry in content:
                if (
                    isinstance(entry, dict)
                    and entry.get("type") in ("output_text", "text")
                    and isinstance(entry.get("text"), str)
                ):
                    parts.append(entry["text"])
    return "".join(parts)


def _extract_responses_tool_calls(output_items: list[Any]) -> list[dict[str, Any]]:
    tool_calls: list[dict[str, Any]] = []
    for item in output_items:
        if not isinstance(item, dict) or item.get("type") != "function_call":
            continue
        raw_args = item.get("arguments")
        if isinstance(raw_args, str):
            arguments = raw_args
        elif raw_args is None:
            arguments = ""
        else:
            arguments = json.dumps(raw_args, ensure_ascii=True, separators=(",", ":"))
        tool_calls.append(
            {
                "id": item.get("call_id") or "",
                "type": "function",
                "function": {
                    "name": item.get("name") or "",
                    "arguments": arguments,
                },
            }
        )
    return tool_calls


def _extract_int_status(*candidates: Any, default: int = 400) -> int:
    for candidate in candidates:
        if isinstance(candidate, int) and not isinstance(candidate, bool):
            return candidate
        if isinstance(candidate, str) and candidate.strip().isdigit():
            return int(candidate.strip())
    return default


def read_responses_stream(
    lines: Iterable[bytes],
    observed: dict[str, Any],
    *,
    idle_timeout: float | None = None,
    total_timeout: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    started: float | None = None,
    should_cancel: Callable[[], bool] | None = None,
    _cancel_guard: _CancelGuard | None = None,
) -> dict[str, Any]:
    """Read an OpenAI Responses API SSE stream with layered timeouts and cancellation."""
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    items_by_index: dict[int, dict[str, Any]] = {}
    stream_started = clock()
    request_started = stream_started if started is None else started
    last_progress = stream_started
    total_deadline = (request_started + total_timeout) if total_timeout is not None else None
    stats: dict[str, Any] = {
        "raw_lines": 0,
        "comment_lines": 0,
        "sse_events": 0,
        "progress_events": 0,
        "empty_delta_events": 0,
        "first_progress_s": None,
    }
    own_guard = _CancelGuard(should_cancel) if (should_cancel is not None and _cancel_guard is None) else None
    active_guard = _cancel_guard or own_guard

    def _current_output_items() -> list[dict[str, Any]]:
        return [item for _, item in sorted(items_by_index.items())]

    def _partial_message(override_items: Any = None) -> dict[str, Any] | None:
        items = override_items if isinstance(override_items, list) else _current_output_items()
        text = (
            _extract_responses_text(items)
            if override_items is not None
            else ("".join(text_parts) or _extract_responses_text(items))
        )
        calls = _extract_responses_tool_calls(items)
        reasoning_text = "".join(reasoning_parts)
        if not (text or reasoning_text or calls or items):
            return None
        partial: dict[str, Any] = {"role": "assistant", "content": text}
        if reasoning_text:
            partial["reasoning"] = reasoning_text
        if items:
            partial["responses_output"] = items
        if calls:
            partial["tool_calls"] = calls
        return partial

    def _is_cancelled() -> bool:
        if active_guard is not None and active_guard.is_cancelled():
            return True
        return should_cancel is not None and bool(should_cancel())

    def _raise_if_cancelled() -> None:
        if _is_cancelled():
            _close_response(lines)
            raise RequestCancelled("request cancelled", _partial_message())

    def _attach_stream_diagnostics() -> None:
        now = clock()
        items = _current_output_items()
        observed["stream_stats"] = {
            "raw_lines": stats["raw_lines"],
            "comment_lines": stats["comment_lines"],
            "sse_events": stats["sse_events"],
            "progress_events": stats["progress_events"],
            "empty_delta_events": stats["empty_delta_events"],
            "elapsed_s": round(max(0.0, now - request_started), 3),
            "first_progress_s": stats["first_progress_s"],
            "last_progress_age_s": round(max(0.0, now - last_progress), 3),
            "partial_content_chars": len("".join(text_parts)),
            "partial_reasoning_chars": len("".join(reasoning_parts)),
            "partial_tool_calls": len(_extract_responses_tool_calls(items)),
        }

    def _check_deadlines() -> None:
        _raise_if_cancelled()
        now = clock()
        limits: list[float] = []
        if total_deadline is not None:
            remaining_total = total_deadline - now
            if remaining_total <= 0:
                raise ProviderError(
                    "transient",
                    f"Stream exceeded max_request_seconds ({total_timeout:g}s)",
                    _partial_message(),
                    retryable=True,
                )
            limits.append(remaining_total)
        if idle_timeout is not None:
            remaining_idle = (last_progress + idle_timeout) - now
            if remaining_idle <= 0:
                raise ProviderError(
                    "transient",
                    f"Stream stalled without model progress for {idle_timeout:g}s",
                    _partial_message(),
                    retryable=True,
                )
            limits.append(remaining_idle)
        if limits:
            _set_response_timeout(lines, max(0.05, min(limits)))

    def _timed_lines() -> Iterator[bytes]:
        iterator = iter(lines)
        while True:
            _check_deadlines()
            try:
                raw = next(iterator)
            except StopIteration:
                _raise_if_cancelled()
                return
            except BaseException:
                _raise_if_cancelled()
                raise
            _raise_if_cancelled()
            stats["raw_lines"] += 1
            if raw.startswith(b":"):
                stats["comment_lines"] += 1
            yield raw
            _check_deadlines()

    def _mark_progress() -> None:
        nonlocal last_progress
        now = clock()
        last_progress = now
        stats["progress_events"] += 1
        if stats["first_progress_s"] is None:
            stats["first_progress_s"] = round(max(0.0, now - request_started), 3)

    entered_own_guard = False
    try:
        if own_guard is not None:
            own_guard.__enter__()
            entered_own_guard = True
        if active_guard is not None:
            sock = _get_response_socket(lines)
            if sock is not None:
                active_guard.register_socket(sock)
            elif callable(getattr(lines, "close", None)):
                active_guard.register_closer(lambda: _close_response(lines))
        _raise_if_cancelled()
        for event_name, payload in sse_events(_timed_lines()):
            stats["sse_events"] += 1
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if not isinstance(chunk, dict):
                raise ProviderError(
                    "transient",
                    "Expected JSON object in Responses SSE event",
                    _partial_message(),
                    retryable=True,
                )
            event_type = chunk.get("type") or event_name or ""

            if event_type == "error" or (
                chunk.get("error") is not None
                and event_type not in ("response.completed", "response.incomplete", "response.failed")
            ):
                err_obj = chunk.get("error") if isinstance(chunk.get("error"), dict) else {}
                err_status = _extract_int_status(
                    chunk.get("status"),
                    chunk.get("status_code"),
                    err_obj.get("status"),
                    err_obj.get("status_code"),
                )
                err = server_error(err_status, chunk)
                err.partial_response = _partial_message()
                raise err

            resp = chunk.get("response") if isinstance(chunk.get("response"), dict) else None
            if resp is not None:
                if resp.get("id"):
                    observed["id"] = resp["id"]
                if resp.get("model"):
                    observed["model"] = resp["model"]
                if resp.get("service_tier"):
                    observed["service_tier"] = resp["service_tier"]
                if resp.get("system_fingerprint"):
                    observed["system_fingerprint"] = resp["system_fingerprint"]
                if resp.get("usage") is not None:
                    observed["usage"] = resp["usage"]

            if event_type in _RESPONSES_PROGRESS_EVENTS:
                _mark_progress()
            else:
                stats["empty_delta_events"] += 1
                _check_deadlines()

            if event_type == "response.output_item.added":
                idx = int(chunk.get("output_index", len(items_by_index)))
                item = chunk.get("item")
                if isinstance(item, dict):
                    items_by_index[idx] = dict(item)
            elif event_type == "response.output_text.delta":
                delta = chunk.get("delta")
                if isinstance(delta, str) and delta:
                    text_parts.append(delta)
            elif event_type in ("response.reasoning_summary_text.delta", "response.reasoning_text.delta"):
                delta = chunk.get("delta")
                if isinstance(delta, str) and delta:
                    reasoning_parts.append(delta)
            elif event_type == "response.function_call_arguments.delta":
                delta = chunk.get("delta")
                if isinstance(delta, str) and delta:
                    idx_raw = chunk.get("output_index")
                    target = items_by_index.get(int(idx_raw)) if idx_raw is not None else None
                    if target is None and chunk.get("item_id"):
                        for candidate in items_by_index.values():
                            if candidate.get("id") == chunk["item_id"]:
                                target = candidate
                                break
                    if isinstance(target, dict):
                        target["arguments"] = (target.get("arguments") or "") + delta
            elif event_type == "response.output_item.done":
                idx = int(chunk.get("output_index", len(items_by_index)))
                item = chunk.get("item")
                if isinstance(item, dict):
                    items_by_index[idx] = item
            elif event_type == "response.failed":
                err_obj = (resp or {}).get("error")
                err_dict = err_obj if isinstance(err_obj, dict) else {}
                err_status = _extract_int_status(
                    chunk.get("status"),
                    chunk.get("status_code"),
                    (resp or {}).get("status_code"),
                    err_dict.get("status"),
                    err_dict.get("status_code"),
                )
                err_data = {"error": err_obj} if err_obj is not None else chunk
                err = server_error(err_status, err_data)
                err.partial_response = _partial_message((resp or {}).get("output"))
                raise err
            elif event_type == "response.incomplete":
                observed["done"] = True
                details = (resp or {}).get("incomplete_details")
                reason = details.get("reason") if isinstance(details, dict) and details.get("reason") else "incomplete"
                observed["finish"] = reason
                partial = _partial_message((resp or {}).get("output"))
                raise ProviderError("incomplete", f"response.incomplete: {reason}", partial, retryable=False)
            elif event_type == "response.completed":
                if resp and "prompt_cache_diagnostics" in resp:
                    from pf_runner.cache_observations import diagnostic

                    observed["prompt_cache_diagnostics"] = diagnostic(resp["prompt_cache_diagnostics"])
                observed["done"] = True
                resp_dict = resp or {}
                if resp_dict.get("status") == "failed":
                    err_obj = resp_dict.get("error")
                    err_data = {"error": err_obj} if err_obj is not None else resp_dict
                    err = server_error(400, err_data)
                    err.partial_response = _partial_message(resp_dict.get("output"))
                    raise err
                if resp_dict.get("status") == "incomplete":
                    details = resp_dict.get("incomplete_details")
                    reason = details.get("reason") if isinstance(details, dict) and details.get("reason") else "incomplete"
                    observed["finish"] = reason
                    raise ProviderError(
                        "incomplete",
                        f"response.incomplete: {reason}",
                        _partial_message(resp_dict.get("output")),
                        retryable=False,
                    )
                raw_output = resp_dict.get("output")
                output_items = list(raw_output) if isinstance(raw_output, list) else _current_output_items()
                text = _extract_responses_text(output_items)
                if not text and text_parts and not any(
                    isinstance(i, dict) and i.get("type") == "message" for i in output_items
                ):
                    text = "".join(text_parts)
                tool_calls = _extract_responses_tool_calls(output_items)
                observed["finish"] = "tool_calls" if tool_calls else "stop"
                if tool_calls:
                    ids = [c["id"] for c in tool_calls]
                    names = [c["function"]["name"] for c in tool_calls]
                    if not all(ids) or len(set(ids)) != len(ids) or not all(names):
                        raise ProviderError(
                            "incomplete",
                            "Tool IDs missing or duplicated",
                            _partial_message(output_items),
                            retryable=True,
                        )
                elif not text.strip():
                    raise ProviderError(
                        "incomplete",
                        "Empty final assistant response",
                        _partial_message(output_items),
                        retryable=True,
                    )
                message: dict[str, Any] = {
                    "role": "assistant",
                    "content": text,
                    "responses_output": output_items,
                }
                if tool_calls:
                    message["tool_calls"] = tool_calls
                return message

        _raise_if_cancelled()
        raise ProviderError(
            "transient",
            "Stream ended before response.completed",
            _partial_message(),
            retryable=True,
        )
    except RequestCancelled:
        _close_response(lines)
        _attach_stream_diagnostics()
        raise
    except TimeoutError:
        if _is_cancelled():
            _close_response(lines)
            _attach_stream_diagnostics()
            raise RequestCancelled("request cancelled", _partial_message()) from None
        now = clock()
        _attach_stream_diagnostics()
        if total_deadline is not None and now >= total_deadline - 0.05:
            raise ProviderError(
                "transient",
                f"Stream exceeded max_request_seconds ({total_timeout:g}s)",
                _partial_message(),
                retryable=True,
            ) from None
        if idle_timeout is not None and now - last_progress >= idle_timeout - 0.05:
            raise ProviderError(
                "transient",
                f"Stream stalled without model progress for {idle_timeout:g}s",
                _partial_message(),
                retryable=True,
            ) from None
        raise
    except BaseException:
        if _is_cancelled():
            _close_response(lines)
            _attach_stream_diagnostics()
            raise RequestCancelled("request cancelled", _partial_message()) from None
        _attach_stream_diagnostics()
        raise
    finally:
        if entered_own_guard and own_guard is not None:
            own_guard.__exit__(None, None, None)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
        return None


def send(
    provider: Provider,
    session_id: str,
    body: str,
    observed: dict[str, Any],
    *,
    should_cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Execute one streaming HTTP request against `provider` with layered timeouts and cancellation."""
    if should_cancel is not None and should_cancel():
        observed["confirmed_zero_usage"] = True
        observed["zero_usage_reason"] = "cancelled_before_http_dispatch"
        raise RequestCancelled("request cancelled")
    key = os.environ.get(provider.api_key_env)
    if not key:
        observed["confirmed_zero_usage"] = True
        observed["zero_usage_reason"] = "missing_api_key_before_http_dispatch"
        raise ProviderError("configuration", f"Set host variable {provider.api_key_env}")
    headers = {
        "Authorization": "Bearer " + key,
        "Accept": "text/event-stream",
        "Content-Type": "application/json",
        "Connection": "close",
        "User-Agent": "ProvenanceFS/pf-runner-2",
    }
    if provider.provider == "opencode":
        headers["x-opencode-session"] = session_id
    req = urllib.request.Request(provider.endpoint, data=body.encode("utf-8"), headers=headers, method="POST")
    started = time.monotonic()
    connect_timeout = min(provider.connect_timeout_seconds, provider.timeout_seconds, provider.max_request_seconds)
    response_timeout = min(provider.timeout_seconds, provider.max_request_seconds)
    guard = _CancelGuard(should_cancel) if should_cancel is not None else None
    guard_cm: Any = guard if guard is not None else contextlib.nullcontext()
    try:
        with guard_cm:
            opener = urllib.request.build_opener(
                NoRedirect(),
                _CancellableHTTPHandler(guard, response_timeout=response_timeout),
                _CancellableHTTPSHandler(guard, response_timeout=response_timeout),
            )
            with opener.open(req, timeout=connect_timeout) as response:
                observed["http_status"] = response.status
                _capture_whitelisted_response_headers(getattr(response, "headers", None), observed)
                if guard is not None:
                    guard.register_socket(_get_response_socket(response))
                    if guard.is_cancelled():
                        _close_response(response)
                        raise RequestCancelled("request cancelled")
                reader = read_responses_stream if provider.protocol == "responses" else read_stream
                return reader(
                    response,
                    observed,
                    idle_timeout=provider.timeout_seconds,
                    total_timeout=provider.max_request_seconds,
                    started=started,
                    should_cancel=should_cancel,
                    _cancel_guard=guard,
                )
    except RequestCancelled:
        raise
    except urllib.error.HTTPError as e:
        if (guard is not None and guard.is_cancelled()) or (should_cancel is not None and should_cancel()):
            with contextlib.suppress(Exception):
                e.close()
            raise RequestCancelled("request cancelled", http_status=e.code) from None
        observed["http_status"] = e.code
        _capture_whitelisted_response_headers(e.headers, observed)
        retry_after_header = _parse_retry_after(e.headers.get("Retry-After")) if e.headers else None
        raw = b""
        read_error: BaseException | None = None
        try:
            raw = e.read(8192)
        except http.client.IncompleteRead as err:
            raw = (err.partial or b"")[:8192]
            read_error = err
        except (OSError, ssl.SSLError, http.client.HTTPException) as err:
            read_error = err
            raw = b""
        finally:
            e.close()
        if (guard is not None and guard.is_cancelled()) or (should_cancel is not None and should_cancel()):
            raise RequestCancelled("request cancelled", http_status=e.code) from None
        if read_error is not None:
            observed["error_body_read_error"] = f"{type(read_error).__name__}: {read_error}"
        if raw:
            try:
                error_payload: Any = json.loads(raw)
            except ValueError:
                error_payload = {"message": raw.decode("utf-8", "replace")}
        elif read_error is not None:
            error_payload = {"message": f"error body unreadable ({type(read_error).__name__}: {read_error})"}
        else:
            error_payload = {"message": ""}
        err = server_error(e.code, error_payload, retry_after_s=retry_after_header)
        if read_error is not None and err.kind == "rejected" and e.code not in _NON_TRANSIENT_HTTP_STATUSES:
            raise ProviderError(
                "transient",
                f"HTTP {e.code} (error body {type(read_error).__name__}: {read_error})",
                retryable=True,
                http_status=e.code,
                retry_after_s=retry_after_header,
            ) from None
        raise err from None
    except (OSError, ssl.SSLError, http.client.HTTPException, UnicodeError, ValueError, KeyError) as e:
        if (guard is not None and guard.is_cancelled()) or (should_cancel is not None and should_cancel()):
            raise RequestCancelled("request cancelled") from None
        raise ProviderError("transient", f"{type(e).__name__}: {e}", retryable=True) from None


def send_with_retry(
    provider: Provider,
    session_id: str,
    body: str,
    observed: dict[str, Any],
    *,
    transport: Callable[..., dict[str, Any]] = send,
    wait: Callable[[float], None] = time.sleep,
    should_stop: Callable[[], bool] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    on_retry: Callable[[int, float, ProviderError], None] | None = None,
) -> dict[str, Any]:
    """Send a provider request with infinite (or configured) exponential-backoff retry on transient errors.

    `GoUsageLimitError`, `RequestCancelled`, and non-transient errors are raised immediately without retry.
    """
    transient_retries = 0
    incomplete_retries = 0
    effective_cancel: Callable[[], bool] | None = None
    if should_cancel is not None or should_stop is not None:
        def _combined_cancel() -> bool:
            return bool(
                (should_cancel is not None and should_cancel())
                or (should_stop is not None and should_stop())
            )

        effective_cancel = _combined_cancel
    pass_cancel = effective_cancel is not None and _accepts_kwarg(transport, "should_cancel")

    while True:
        if should_cancel is not None and should_cancel():
            raise RequestCancelled("request cancelled")
        observed.clear()
        observed.update({"done": False, "finish": None, "model": None, "usage": None})
        try:
            if pass_cancel:
                return transport(provider, session_id, body, observed, should_cancel=effective_cancel)
            return transport(provider, session_id, body, observed)
        except (GoUsageLimitError, RequestCancelled):
            raise
        except ProviderError as err:
            if should_cancel is not None and should_cancel():
                raise RequestCancelled("request cancelled", err.partial_response, http_status=err.http_status) from None
            if should_stop is not None and should_stop():
                raise
            if err.kind == "transient":
                if provider.max_retries is not None and transient_retries >= provider.max_retries:
                    raise
                delay = compute_backoff_delay(
                    transient_retries,
                    base_seconds=provider.backoff_seconds,
                    max_seconds=provider.max_backoff_seconds,
                    retry_after_s=err.retry_after_s,
                )
                transient_retries += 1
                if on_retry is not None:
                    on_retry(transient_retries, delay, err)
                _sleep_cancellable(delay, wait=wait, should_cancel=should_cancel)
                continue
            if err.kind == "incomplete" and err.retryable and incomplete_retries < provider.max_incomplete_retries:
                delay = compute_backoff_delay(
                    incomplete_retries,
                    base_seconds=provider.backoff_seconds,
                    max_seconds=provider.max_backoff_seconds,
                )
                incomplete_retries += 1
                if on_retry is not None:
                    on_retry(incomplete_retries, delay, err)
                _sleep_cancellable(delay, wait=wait, should_cancel=should_cancel)
                continue
            raise
