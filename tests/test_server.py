import asyncio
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
