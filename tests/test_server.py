import asyncio
import json
from types import SimpleNamespace

import pytest

from health_agent import runs, server
from health_agent.config import Settings


@pytest.mark.asyncio
async def test_lifespan_checks_connections_and_drains_detached_runs(monkeypatch):
    pool_options = {}
    order = []

    class FakePool:
        max_size = 20

        def __init__(self, **kwargs):
            pool_options.update(kwargs)

        @staticmethod
        async def check_connection(_connection):
            pass

        async def open(self):
            pass

        async def close(self):
            order.append("pool closed")

    class FakeCheckpointer:
        def __init__(self, _pool):
            pass

        async def setup(self):
            pass

    monkeypatch.setattr(
        server,
        "get_settings",
        lambda: Settings(database_url="postgresql://localhost/test"),
    )
    monkeypatch.setattr(server, "AsyncConnectionPool", FakePool)
    monkeypatch.setattr(server, "AsyncPostgresSaver", FakeCheckpointer)
    monkeypatch.setattr(server, "build_graph", lambda *_args, **_kwargs: object())

    async def settling_run():
        await asyncio.sleep(0.01)
        order.append("run settled")

    app = SimpleNamespace(state=SimpleNamespace())
    async with server.lifespan(app):
        # A stream whose client left keeps running after its request is gone.
        task = asyncio.create_task(settling_run())
        runs._streams.add(task)
        task.add_done_callback(runs._streams.discard)

    assert pool_options["check"] is FakePool.check_connection
    assert order == ["run settled", "pool closed"]

    # A run still going at the drain deadline is cancelled, and its cleanup runs first.
    order.clear()
    monkeypatch.setattr(server, "STREAM_DRAIN_SECONDS", 0.01)

    async def stuck_run():
        try:
            await asyncio.sleep(60)
        finally:
            order.append("lock released")

    async with server.lifespan(app):
        task = asyncio.create_task(stuck_run())
        runs._streams.add(task)
        task.add_done_callback(runs._streams.discard)

    assert task.cancelled()
    assert order == ["lock released", "pool closed"]


@pytest.mark.asyncio
async def test_lifespan_refuses_to_serve_an_unpriced_model(monkeypatch):
    monkeypatch.setattr(server, "get_settings", lambda: Settings(
        database_url="postgresql://localhost/test", anthropic_judge_model="claude-opus-9"))
    monkeypatch.setattr(server, "AsyncConnectionPool", None)  # never reached

    with pytest.raises(RuntimeError, match="claude-opus-9"):
        async with server.lifespan(SimpleNamespace(state=SimpleNamespace())):
            pass


def test_token_payloads_carry_block_index_and_citations():
    from health_agent.runs import _token_payloads

    assert _token_payloads("plain") == [{"content": "plain"}]
    assert _token_payloads(
        [
            {"type": "text", "text": "Zinc", "index": 2},
            {
                "type": "text",
                "text": "",
                "index": 2,
                "citations": [{"document_index": 0, "cited_text": "Zinc helps."}],
            },
            {"type": "text", "text": "", "index": 3},
            {"type": "thinking", "thinking": "hmm", "index": 0},
        ]
    ) == [
        {"content": "Zinc", "block": 2},
        {"content": "", "block": 2, "citations": [{"document_index": 0, "cited_text": "Zinc helps."}]},
    ]


def test_only_the_answer_streams_as_tokens():
    from langchain_core.messages import AIMessageChunk

    from health_agent.runs import stream_events

    def tokens(node, tags=None):
        chunk = AIMessageChunk(content='{"sufficient": true}')
        return list(stream_events("messages", (chunk, {"langgraph_node": node, "tags": tags or []})))

    # Classifier and judge JSON, and anything else outside synthesis, never reach the wire.
    assert tokens("classify_womens_health") == []
    assert tokens("sufficiency_gate") == []
    assert tokens("claude_synthesize", ["nostream"]) == []
    assert tokens("claude_synthesize") == [
        ("token", {"content": '{"sufficient": true}', "node": "claude_synthesize"}),
    ]


class _TelemetryGraph:
    """Runs two metered nodes and streams one answer chunk, optionally failing after."""

    def __init__(self, fail=False):
        self.fail = fail

    async def astream(self, payload, config, stream_mode):
        from langchain_core.messages import AIMessage, AIMessageChunk

        from health_agent.metering import metered, record_node_meta, record_usage

        def sufficiency_gate(_state):
            record_usage("anthropic", "claude-haiku-5-5", {"input_tokens": 1000, "output_tokens": 0})
            record_node_meta("gate_path", "fast_pass")
            return {}

        metered(sufficiency_gate)({})
        meta = {"langgraph_node": "claude_synthesize"}
        yield "messages", (AIMessage(content="whole fallback message"), meta)
        yield "messages", (AIMessageChunk(content=[{"type": "text", "text": "", "index": 0}]), meta)
        yield "messages", (AIMessageChunk(content=[{"type": "text", "text": "Zinc", "index": 0}]), meta)
        if self.fail:
            raise RuntimeError("synthesis outage")

    async def aget_state(self, config):
        return SimpleNamespace(values={"route": "research", "synthesis_ok": False})


def _run_summary(caplog) -> dict:
    import json

    (line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("run_summary ")]
    return json.loads(line.removeprefix("run_summary "))


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True])
async def test_each_run_logs_one_structured_summary(monkeypatch, caplog, fail):
    from uuid import uuid4

    monkeypatch.setattr(runs, "unbilled", lambda user_id: {"cost_usd": "0"})
    monkeypatch.setattr(runs, "release_run", lambda user_id, run_id: None)
    caplog.set_level("INFO", logger="health_agent.runs")
    run = runs.Run(uuid4(), uuid4(), "thread", "Is zinc safe in pregnancy?")

    if fail:
        with pytest.raises(RuntimeError, match="synthesis outage"):
            await run.execute(_TelemetryGraph(fail=True))
    else:
        await run.execute(_TelemetryGraph())

    summary = _run_summary(caplog)
    assert summary["run_id"] == str(run.id)
    assert isinstance(summary["total_ms"], int)
    # TTFT is the first non-empty answer chunk, never a whole message.
    assert isinstance(summary["ttft_ms"], int)
    assert summary["gate_path"] == "fast_pass"
    assert summary["upstream_cost_usd"] == 0.0001  # 1,000 Haiku 5.5 input tokens
    assert [s["node"] for s in summary["stages"]] == ["sufficiency_gate"]
    assert "zinc" not in json.dumps(summary).lower()  # Never the user's question.
    if fail:
        assert summary["error"] == "RuntimeError"
        assert summary["route"] is None and summary["synthesis_ok"] is False
    else:
        assert "error" not in summary
        assert summary["route"] == "research"
