"""Exercise the compiled research graph with offline provider responses."""

import json
from types import SimpleNamespace

import httpx
import pytest
import voyageai
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from health_agent.config import Settings
from health_agent.graph import build_graph
from health_agent.rag.retriever import clear_embedding_cache

XAI_USAGE = {
    "input_tokens": 24, "input_tokens_details": {"cached_tokens": 5},
    "output_tokens": 8, "output_tokens_details": {"reasoning_tokens": 4},
    "total_tokens": 32, "cost_in_usd_ticks": 100_447_500,
    "server_side_tool_usage_details": {
        "x_search_calls": 1, "x_posts_fetched": 2, "x_users_fetched": 0,
    },
}


@pytest.fixture
def run_turn(monkeypatch):
    clear_embedding_cache()

    def response(self, request):
        if request.url.host == "data-hub.test":
            assert request.url.path == "/v1/search"
            return httpx.Response(200, json={
                "results": [{
                    "id": "111:0",
                    "content": "Magnesium supports sleep.",
                    "canonical_url": "https://x.com/author/status/111",
                    "author_x_user_id": "10",
                    "author_handle": "author",
                    "unit_type": "post",
                    "published_at": "2026-01-01T00:00:00Z",
                    "head_tweet_id": "111",
                    "tweet_ids": ["111"],
                    "rrf_score": 0.03,
                }],
                "modes": ["vector", "keyword"],
                "took_ms": 15,
            })
        assert request.url.path == "/v1/responses"
        return httpx.Response(200, json={
            "object": "response", "id": "resp_1", "created_at": 100,
            "model": "grok-4.7", "status": "completed", "usage": XAI_USAGE,
            "output": [{
                "id": "msg_1", "type": "message", "role": "assistant", "status": "completed",
                "content": [{
                    "type": "output_text", "annotations": [{
                        "type": "url_citation", "url": "https://x.com/i/status/111",
                        "title": "Post", "start_index": 0, "end_index": 1,
                    }], "text": json.dumps({
                        "findings": [{"claim": "source", "relevance": "why"}],
                    }),
                }],
            }],
        })

    def claude(self, messages, config=None, **kwargs):
        system = messages[0].content
        if "prepare the user" in system:
            assert kwargs["output_config"]["format"]["type"] == "json_schema"
            text = json.dumps({
                "standalone_question": "test",
                "is_womens_health": True,
                "route": "research",
                "search_queries": ["another query"],
                "target_handles": [],
            })
        elif "evaluating" in system:
            assert kwargs["output_config"]["format"]["type"] == "json_schema"
            text = json.dumps({"sufficient": False, "reason": "needs more"})
        else:
            text = "answer"
        return AIMessage(content=text, usage_metadata={
            "input_tokens": 20, "output_tokens": 15, "total_tokens": 35,
            "input_token_details": {"cache_read": 10},
        })

    def rerank(self, query, **kwargs):
        return SimpleNamespace(
            total_tokens=20,
            results=[SimpleNamespace(index=0, relevance_score=0.9)],
        )

    def embed(self, texts, **kwargs):
        return SimpleNamespace(total_tokens=7, embeddings=[[1.0] * 1024 for _ in texts])

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", response)
    monkeypatch.setattr(ChatAnthropic, "invoke", claude)
    monkeypatch.setattr(voyageai.Client, "embed", embed)
    monkeypatch.setattr(voyageai.Client, "rerank", rerank)
    graph = build_graph(
        Settings(
            xai_api_key="test",
            anthropic_api_key="test",
            voyage_api_key="test",
            data_hub_url="https://data-hub.test",
            data_hub_api_key="dh-test",
            database_url="",
        ),
        checkpointer=InMemorySaver(),
    )

    def run(settings=None):
        clear_embedding_cache()
        current = build_graph(settings) if settings else graph
        return current.invoke(
            {"messages": [HumanMessage(content="test")]},
            {"configurable": {"thread_id": "test"}},
        )
    return run


def test_claude_records_in_a_checkpoint_are_limited_to_the_latest_turn(run_turn):
    for _ in range(2):
        state = run_turn()
        rows = [row for row in state["usage_records"] if row["provider"] == "anthropic"]
        assert [(r["node"], r["model"]) for r in rows] == [
            ("classify_womens_health", "claude-haiku-5-5"),
            ("claude_synthesize", "claude-sonnet-5-5"),
        ]
        assert all(row["usage"]["input_token_details"]["cache_read"] == 10 for row in rows)


def test_unrestricted_xai_search_preserves_raw_usage_missing_from_langchain(run_turn):
    state = run_turn()
    rows = [row for row in state["usage_records"] if row["provider"] == "xai"]
    assert [row["node"] for row in rows] == ["unrestricted_grok_search"]
    assert rows[0]["model"] == "grok-4.7"
    assert rows[0]["usage"] == XAI_USAGE


def test_xai_missing_usage_still_counts_executed_search(run_turn, monkeypatch):
    from health_agent.pricing import price_usage

    monkeypatch.setattr("tests.test_metering.XAI_USAGE", None)
    rows = [r for r in run_turn()["usage_records"] if r["provider"] == "xai"]
    assert price_usage(rows)["upstream_cost_micro_usd"] == 5_000


def test_voyage_embeddings_and_reranks_are_metered_across_branches(run_turn):
    state = run_turn()
    assert state["trusted_search_findings"][0]["posts"][0]["x_user_id"] == "10"
    # Broader X search posts are never fetched, so they can't earn a creator share.
    assert "posts" not in state["unrestricted_search_findings"][0]
    assert sorted(
        (r["node"], r["model"], r["usage"]["total_tokens"])
        for r in state["usage_records"] if r["provider"] == "voyage"
    ) == [
        ("classify_womens_health", "voyage-4-large", 7),
        ("trusted_search", "rerank-2.5", 20),
        ("womens_health_search", "rerank-2.5", 20),
    ]


def test_full_run_meters_each_query_reranking_and_judgment(
    db_session_factory, tmp_resources, run_turn,
):
    from health_agent.rag.ingest import ingest_resources

    settings = Settings(
        voyage_api_key="test",
        xai_api_key="test",
        anthropic_api_key="test",
        data_hub_url="https://data-hub.test",
        data_hub_api_key="dh-test",
        resources_dir=tmp_resources,
    )
    ingest_resources(settings)
    state = run_turn(settings)
    rows = state["usage_records"]
    assert any(r["node"] == "sufficiency_gate" and r["model"] == "claude-sonnet-5" for r in rows)
    assert any(r["node"] == "rag_merge" and r["model"] == "rerank-2.5" for r in rows)
    assert any(r["node"] == "trusted_search" and r["model"] == "rerank-2.5" for r in rows)
    assert any(r["node"] == "classify_womens_health" and r["model"] == "voyage-4-large" for r in rows)


# ---- node and run telemetry -------------------------------------------------------------


def test_metered_times_each_node_with_sub_stage_timings_and_meta(monkeypatch):
    from health_agent import metering
    from health_agent.metering import metered, record_node_meta, record_timing, timed

    clock = iter([10.0, 10.25, 10.5, 10.75, 11.0, 12.0])
    monkeypatch.setattr(metering.time, "perf_counter", lambda: next(clock))

    def gate(_state):
        with timed("judge_ms"):  # 10.25 -> 10.5
            pass
        with timed("judge_ms"):  # 10.75 -> 11.0: accumulates
            pass
        record_timing("server_ms", 12.6)
        record_node_meta("gate_path", "judge")
        return {"sufficient": True}

    result = metered(gate)({})  # 10.0 -> 12.0

    assert result["sufficient"] is True
    assert result["usage_records"] == []
    assert result["node_telemetry"] == [{
        "node": "gate", "duration_ms": 2000, "status": "ok",
        "timings": {"judge_ms": 500, "server_ms": 13}, "meta": {"gate_path": "judge"},
    }]


def test_status_override_reset_and_no_ops_outside_a_node():
    from langgraph.types import Overwrite

    from health_agent.metering import metered, record_node_meta, record_timing, timed

    def skipped(_state):
        record_node_meta("status", "skipped")
        return {}

    result = metered(skipped, reset=True)({})
    assert isinstance(result["node_telemetry"], Overwrite)
    (entry,) = result["node_telemetry"].value
    # Empty timings and meta are left out; status is not repeated in meta.
    assert entry == {"node": "skipped", "duration_ms": entry["duration_ms"], "status": "skipped"}

    with timed("outside_ms"):
        record_timing("outside_ms", 5)
        record_node_meta("k", "v")  # Nothing to attach to: never raises.


def test_capture_keeps_a_raising_nodes_usage_and_telemetry():
    from health_agent.metering import (
        capture_run_telemetry, metered, record_node_meta, record_usage, timed,
    )

    def classify(_state):
        record_usage("voyage", "voyage-4-large", {"total_tokens": 7})
        return {}

    def trusted_search(_state):
        record_usage("voyage", "rerank-2.5", {"total_tokens": 20})
        record_node_meta("status", "skipped")  # A raise still reads as an error.
        with timed("data_hub_rtt_ms"):
            raise TimeoutError("Data Hub timed out")

    with capture_run_telemetry() as telemetry:
        metered(classify)({})
        with pytest.raises(TimeoutError):
            metered(trusted_search)({})

    assert [(r["node"], r["model"]) for r in telemetry.usage_records] == [
        ("classify", "voyage-4-large"), ("trusted_search", "rerank-2.5"),
    ]
    failed = telemetry.node_telemetry[1]
    assert failed["node"] == "trusted_search" and failed["status"] == "error"
    assert "data_hub_rtt_ms" in failed["timings"]
    # Outside the capture, nothing is collected.
    metered(classify)({})
    assert len(telemetry.node_telemetry) == 2


def test_concurrent_runs_capture_only_their_own_nodes():
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from health_agent.metering import capture_run_telemetry, metered, record_usage

    barrier = threading.Barrier(4)

    def node(state):
        barrier.wait(timeout=5)  # Every run is inside its node at once.
        record_usage("voyage", "rerank-2.5", {"total_tokens": state["tokens"]})
        return {}

    def one_run(tokens):
        with capture_run_telemetry() as telemetry:
            metered(node)({"tokens": tokens})
        return [r["usage"]["total_tokens"] for r in telemetry.usage_records]

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(one_run, [1, 2, 3, 4])) == [[1], [2], [3], [4]]


def test_a_graph_run_captures_every_parallel_node(run_turn):
    from health_agent.metering import capture_run_telemetry

    with capture_run_telemetry() as telemetry:
        state = run_turn()

    assert sorted(r["node"] for r in telemetry.usage_records) == sorted(
        r["node"] for r in state["usage_records"]
    )
    # Parallel nodes finish in any order; each appears once, in the state and the capture.
    assert sorted(e["node"] for e in telemetry.node_telemetry) == sorted(
        e["node"] for e in state["node_telemetry"]
    )
    nodes = {e["node"]: e for e in telemetry.node_telemetry}
    assert {"trusted_search", "womens_health_search", "sufficiency_gate"} <= set(nodes)
    # This fixture has no archive database, so both RAG branches fail and the gate broadens.
    assert nodes["rag_retrieve_base"]["status"] == "error"
    assert nodes["sufficiency_gate"]["meta"] == {"gate_path": "error"}
    assert nodes["trusted_search"]["timings"]["data_hub_server_ms"] == 15
