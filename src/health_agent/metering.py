"""One node-local usage buffer, merged by LangGraph after each parallel step."""

from contextvars import ContextVar
from functools import wraps

from langgraph.types import Overwrite


_records: ContextVar[list[dict] | None] = ContextVar("usage_records", default=None)


def metered(node, *, reset=False):
    @wraps(node)
    def run(state):
        records = []
        token = _records.set(records)
        try:
            result = node(state)
        finally:
            _records.reset(token)
        for record in records:
            record["node"] = node.__name__
        return {**result, "usage_records": Overwrite(records) if reset else records}

    return run


def record_usage(provider: str, model: str, usage: dict | None):
    records = _records.get()
    if records is not None and usage is not None:
        records.append({"provider": provider, "model": model, "usage": usage})


def ensure_search_usage(model: str, response):
    """Fallback for successful responses lacking the raw usage extension."""
    records = _records.get()
    if records is None or any(row["provider"] == "xai" for row in records):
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
