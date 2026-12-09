"""Process-level thread-safe registry of live in-flight `pf-trace` commands.

In `PFRuntime`, each worker owns two distinct `ValidationRunner` instances
(`rpc_runner` for container `pf` UDS RPC and `tool_runner` for host-loop
`ActivityRecorder`), and container `bash` runs through
`pf_runner.host_loop._run_traced_shell()` rather than `ValidationRunner.run()`.
Because both stores open the same SQLite file (`store.path`), indexing live
traces by `(Path(store_path).resolve(), session_id, act_id)` allows any
in-process query runner to locate the live `.jsonl` and `.stdio` files of an
enclosing command without cross-runner coupling.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

TraceRegistryKey = tuple[Path, str, str]


def _normalize_store_path(store_path: str | Path | None) -> Path | None:
    """Resolve a concrete store file path, returning `None` for missing or `:memory:` stores."""
    if store_path is None:
        return None
    raw = os.fspath(store_path)
    if not isinstance(raw, str):
        return None
    stripped = raw.strip()
    if not stripped or stripped == ":memory:":
        return None
    if stripped.startswith("file::memory:") or (stripped.startswith("file:") and "mode=memory" in stripped):
        return None
    return Path(stripped).resolve()


def is_concrete_store_path(store_path: str | Path | None) -> bool:
    """Return `True` iff `store_path` refers to a concrete filesystem path (not `None` or `:memory:`)."""
    return _normalize_store_path(store_path) is not None


def _make_key(
    store_path: str | Path | None,
    session_id: str | None,
    act_id: str | None,
) -> TraceRegistryKey | None:
    norm_store = _normalize_store_path(store_path)
    if norm_store is None:
        return None
    if not isinstance(session_id, str) or not session_id.strip():
        return None
    if not isinstance(act_id, str) or not act_id.strip():
        return None
    return (norm_store, session_id, act_id)


@dataclass(frozen=True, slots=True)
class ActiveTraceEntry:
    """Immutable metadata for a currently executing `pf-trace` observed command."""

    store_path: Path
    session_id: str
    act_id: str
    cmd: str
    cwd: str
    host_trace_path: Path
    host_stdio_path: Path | None
    workspace_root: str | None
    pre_snapshot: Mapping[str, Mapping[str, Any]]
    started_ns: int
    explicit_check: bool = False

    def __post_init__(self) -> None:
        norm_store = _normalize_store_path(self.store_path)
        if norm_store is None:
            raise ValueError(f"store_path must be a concrete filesystem path, got {self.store_path!r}")
        if not isinstance(self.session_id, str) or not self.session_id.strip():
            raise ValueError(f"session_id must be a non-empty string, got {self.session_id!r}")
        if not isinstance(self.act_id, str) or not self.act_id.strip():
            raise ValueError(f"act_id must be a non-empty string, got {self.act_id!r}")
        object.__setattr__(self, "store_path", norm_store)
        object.__setattr__(self, "host_trace_path", Path(self.host_trace_path).resolve())
        if self.host_stdio_path is not None:
            object.__setattr__(self, "host_stdio_path", Path(self.host_stdio_path).resolve())
        object.__setattr__(self, "pre_snapshot", MappingProxyType(dict(self.pre_snapshot)))
        object.__setattr__(self, "started_ns", int(self.started_ns))
        object.__setattr__(self, "explicit_check", bool(self.explicit_check))

    @property
    def key(self) -> TraceRegistryKey:
        return (self.store_path, self.session_id, self.act_id)


class ActiveTraceRegistry:
    """Thread-safe in-process registry mapping `(store_path, session_id, act_id)` -> `ActiveTraceEntry`."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._entries: dict[TraceRegistryKey, ActiveTraceEntry] = {}

    def register(self, entry: ActiveTraceEntry) -> None:
        """Register (or replace) an active trace entry."""
        with self._lock:
            self._entries[entry.key] = entry

    def unregister(
        self,
        store_path: str | Path | None,
        session_id: str | None,
        act_id: str | None,
    ) -> ActiveTraceEntry | None:
        """Remove and return the active trace entry for `(store_path, session_id, act_id)`, if present."""
        key = _make_key(store_path, session_id, act_id)
        if key is None:
            return None
        with self._lock:
            return self._entries.pop(key, None)

    def get(
        self,
        store_path: str | Path | None,
        session_id: str | None,
        act_id: str | None,
    ) -> ActiveTraceEntry | None:
        """Look up the active trace entry for `(store_path, session_id, act_id)`."""
        key = _make_key(store_path, session_id, act_id)
        if key is None:
            return None
        with self._lock:
            return self._entries.get(key)

    def list_for_session(
        self,
        store_path: str | Path | None,
        session_id: str | None,
    ) -> tuple[ActiveTraceEntry, ...]:
        """Return all active trace entries for `(store_path, session_id)` ordered by `(started_ns, act_id)`."""
        norm_store = _normalize_store_path(store_path)
        if norm_store is None or not isinstance(session_id, str) or not session_id.strip():
            return ()
        with self._lock:
            matches = [
                entry
                for (sp, sid, _), entry in self._entries.items()
                if sp == norm_store and sid == session_id
            ]
        matches.sort(key=lambda e: (e.started_ns, e.act_id))
        return tuple(matches)

    @contextmanager
    def active_trace_scope(self, entry: ActiveTraceEntry) -> Iterator[ActiveTraceEntry]:
        """Register `entry` for the duration of the `with` block, guaranteeing cleanup in `finally`."""
        self.register(entry)
        try:
            yield entry
        finally:
            with self._lock:
                if self._entries.get(entry.key) is entry:
                    self._entries.pop(entry.key, None)

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


ACTIVE_TRACE_REGISTRY = ActiveTraceRegistry()


def register_active_trace(entry: ActiveTraceEntry) -> None:
    """Register an active trace entry in the process-level `ACTIVE_TRACE_REGISTRY`."""
    ACTIVE_TRACE_REGISTRY.register(entry)


def unregister_active_trace(
    store_path: str | Path | None,
    session_id: str | None,
    act_id: str | None,
) -> ActiveTraceEntry | None:
    """Unregister an active trace entry from the process-level `ACTIVE_TRACE_REGISTRY`."""
    return ACTIVE_TRACE_REGISTRY.unregister(store_path, session_id, act_id)


def get_active_trace(
    store_path: str | Path | None,
    session_id: str | None,
    act_id: str | None,
) -> ActiveTraceEntry | None:
    """Look up an active trace entry in the process-level `ACTIVE_TRACE_REGISTRY`."""
    return ACTIVE_TRACE_REGISTRY.get(store_path, session_id, act_id)


def list_active_traces_for_session(
    store_path: str | Path | None,
    session_id: str | None,
) -> tuple[ActiveTraceEntry, ...]:
    """List active trace entries for `(store_path, session_id)` in `ACTIVE_TRACE_REGISTRY`."""
    return ACTIVE_TRACE_REGISTRY.list_for_session(store_path, session_id)


@contextmanager
def active_trace_scope(entry: ActiveTraceEntry) -> Iterator[ActiveTraceEntry]:
    """Context manager registering `entry` in `ACTIVE_TRACE_REGISTRY` with guaranteed `finally` cleanup."""
    with ACTIVE_TRACE_REGISTRY.active_trace_scope(entry) as active:
        yield active


__all__ = [
    "ACTIVE_TRACE_REGISTRY",
    "ActiveTraceEntry",
    "ActiveTraceRegistry",
    "TraceRegistryKey",
    "active_trace_scope",
    "get_active_trace",
    "is_concrete_store_path",
    "list_active_traces_for_session",
    "register_active_trace",
    "unregister_active_trace",
]
