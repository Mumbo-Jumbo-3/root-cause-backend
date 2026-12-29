"""Node-local usage and timing buffers, merged by LangGraph after each parallel step.

`metered()` gives each node run its own scope: providers record usage into it, and sub-stages
record timings and metadata (`timed`, `record_timing`, `record_node_meta`). The node's update
then carries its `usage_records` and one `node_telemetry` entry. Both are internal: neither
reaches the public research trace.

`capture_run_telemetry()` also collects every node's records for the whole run, so a caller
still sees what a node spent and how long it ran when the node raises and LangGraph discards
its update.
"""

import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps

from langgraph.types import Overwrite


@dataclass
class _NodeScope:
    usage: list[dict] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    meta: dict[str, object] = field(default_factory=dict)


@dataclass
class RunTelemetry:
    usage_records: list[dict] = field(default_factory=list)
    node_telemetry: list[dict] = field(default_factory=list)


_scope: ContextVar[_NodeScope | None] = ContextVar("node_scope", default=None)
_run: ContextVar[RunTelemetry | None] = ContextVar("run_telemetry", default=None)


@contextmanager
def capture_run_telemetry():
    """Collect usage and node telemetry for every node run in this context, raised or not.

    Context variables are copied into the threads and tasks LangGraph runs nodes in, so
    concurrent runs each see only their own nodes.
    """
    telemetry = RunTelemetry()
    token = _run.set(telemetry)
    try:
        yield telemetry
    finally:
        _run.reset(token)


def metered(node, *, reset=False):
    """Run `node` in its own scope; `reset` starts a new turn's usage and telemetry."""

    @wraps(node)
    def run(state):
        scope = _NodeScope()
        token = _scope.set(scope)
        started = time.perf_counter()
        failed = True
        try:
            result = node(state)
            failed = False
        finally:
            _scope.reset(token)
            duration_ms = int(round((time.perf_counter() - started) * 1000))
            entry = _telemetry_entry(node.__name__, scope, duration_ms, failed)
            for record in scope.usage:
                record["node"] = node.__name__
            if (telemetry := _run.get()) is not None:
                telemetry.usage_records.extend(scope.usage)
                telemetry.node_telemetry.append(entry)
        return {
            **result,
            "usage_records": Overwrite(scope.usage) if reset else scope.usage,
            "node_telemetry": Overwrite([entry]) if reset else [entry],
        }

    return run


def _telemetry_entry(name: str, scope: _NodeScope, duration_ms: int, failed: bool) -> dict:
    meta = dict(scope.meta)
    status = meta.pop("status", "ok")
    entry: dict = {"node": name, "duration_ms": duration_ms, "status": "error" if failed else status}
    if scope.timings:
        entry["timings"] = {name: int(round(ms)) for name, ms in scope.timings.items()}
    if meta:
        entry["meta"] = meta
    return entry


@contextmanager
def timed(name: str):
    """Add the block's wall time to the current node's `timings[name]`, even if it raises."""
    started = time.perf_counter()
    try:
        yield
    finally:
        record_timing(name, (time.perf_counter() - started) * 1000)


def record_timing(name: str, duration_ms: float | int) -> None:
    """Accumulate a sub-stage duration (ms) on the current node. No-op outside a metered node."""
    if (scope := _scope.get()) is not None:
        scope.timings[name] = scope.timings.get(name, 0.0) + float(duration_ms)


def record_node_meta(key: str, value: object) -> None:
    """Attach metadata to the current node's telemetry; "status" overrides the default "ok"."""
    if (scope := _scope.get()) is not None:
        scope.meta[key] = value


def record_usage(provider: str, model: str, usage: dict | None):
    scope = _scope.get()
    if scope is not None and usage is not None:
        scope.usage.append({"provider": provider, "model": model, "usage": usage})


def ensure_search_usage(model: str, response):
    """Fallback for successful responses lacking the raw usage extension."""
    scope = _scope.get()
    if scope is None or any(row["provider"] == "xai" for row in scope.usage):
        return
    usage = response.usage_metadata or {}
    inputs = usage.get("input_token_details") or {}
    outputs = usage.get("output_token_details") or {}
    record_usage("xai", model, {
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "input_tokens_details": {"cached_tokens": inputs.get("cache_read", 0)},
        "output_tokens_details": {"reasoning_tokens": outputs.get("reasoning", 0)},
        "estimated": True,
    })
