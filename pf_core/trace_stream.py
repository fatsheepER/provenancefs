"""One-way, command-scoped transport from pf-trace to host-only archives."""

from __future__ import annotations

import contextlib
import os
import select
import tempfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path


def new_trace_channel(archive: Path) -> Path:
    """A fresh mount source prevents a restarted container from seeing old endpoints."""
    archive.mkdir(parents=True, exist_ok=True)
    archive.chmod(0o700)
    channel = Path(tempfile.mkdtemp(prefix=".stream-", dir=archive))
    channel.chmod(0o711)
    return channel


@contextlib.contextmanager
def receive_stream(channel: Path, archive: Path) -> Iterator[None]:
    """Drain through EOF, including output buffered when the traced process exits."""
    path = channel / archive.name
    done = threading.Event()
    errors: list[OSError] = []
    with contextlib.ExitStack() as stack:
        os.mkfifo(path, mode=0o600)
        stack.callback(path.unlink, missing_ok=True)
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        # Avoid an early EOF before docker exec starts. The agent only needs write access.
        guard = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
        path.chmod(0o222)

        def drain() -> None:
            poller = select.poll()
            poller.register(fd, select.POLLIN)
            deadline = None
            try:
                with archive.open("xb", buffering=0) as output:
                    while True:
                        if done.is_set():
                            deadline = deadline or time.monotonic() + 1
                            if time.monotonic() > deadline:
                                raise OSError("Late trace writes after process exit")
                        if not poller.poll(100):
                            # The guard may have closed between a poll timeout and
                            # this thread resuming. Only a poll started after
                            # close can establish that a writer survived it.
                            if deadline is not None:
                                raise OSError("Trace writer still open after process exit")
                            continue
                        block = os.read(fd, 65536)
                        if not block:
                            return
                        # After the writer has opened the endpoint, remove its name.
                        if output.tell() == 0:
                            path.unlink(missing_ok=True)
                        view = memoryview(block)
                        while view:
                            written = output.write(view)
                            if not written:
                                raise OSError("Short trace archive write")
                            view = view[written:]
            except OSError as exc:
                errors.append(exc)
            finally:
                # Close our only reader on disk errors so the producer gets EPIPE.
                os.close(fd)

        reader = threading.Thread(target=drain, name="pf-trace-stream", daemon=True)
        reader.start()
        try:
            yield
        finally:
            os.close(guard)
            done.set()
            reader.join()
            if errors or not archive.exists() or archive.stat().st_size == 0:
                reason = str(errors[0]) if errors else "No trace data"
                archive.with_suffix(archive.suffix + ".incomplete").write_text(reason + "\n")
                if errors:
                    raise errors[0]
