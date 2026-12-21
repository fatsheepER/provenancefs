"""Non-overlapping monotonic stages, scoped to the current thread/task."""

import time
from contextvars import ContextVar
from functools import wraps

_active = ContextVar("tool_timing", default=None)


class Timeline:
    def __init__(self):
        self.start = time.monotonic_ns()
        self.last = self.start
        self.stage = "prepare"
        self.spans = []
        self.context = {}

    def advance(self, name):
        now = time.monotonic_ns()
        self.spans.append((self.stage, self.last - self.start, now - self.start))
        self.last = now
        self.stage = name

    def finish(self):
        self.advance("done")
        return dict(version=1, elapsed_ns=self.last - self.start, spans=self.spans, **self.context)


def link_call(logical_id, call_id):
    if timeline := _active.get():
        timeline.context.update(logical_id=logical_id, call_id=call_id)


def mark(name):
    if timeline := _active.get():
        timeline.advance(name)


def timed(callback):
    def decorate(function):
        @wraps(function)
        def measure(*args, **kwargs):
            timeline = Timeline()
            token = _active.set(timeline)
            try:
                return function(*args, **kwargs)
            finally:
                _active.reset(token)
                callback(timeline.finish(), *args, **kwargs)

        return measure

    return decorate
