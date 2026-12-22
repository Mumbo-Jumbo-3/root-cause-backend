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
        if request.url.host == "cdn.syndication.twimg.com":
            return httpx.Response(200, json={
                "text": "source", "user": {"screen_name": "author", "id_str": "10"},
            })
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
                    "list_slugs": ["root-cause:trusted"],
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
            "model": "grok-4.3", "status": "completed", "usage": XAI_USAGE,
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
            total_tokens=10 if query == "source" else 20,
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
    assert rows[0]["model"] == "grok-4.3"
    assert rows[0]["usage"] == XAI_USAGE


def test_xai_missing_usage_still_counts_executed_search(run_turn, monkeypatch):
    from health_agent.pricing import price_usage

    monkeypatch.setattr("tests.test_metering.XAI_USAGE", None)
    rows = [r for r in run_turn()["usage_records"] if r["provider"] == "xai"]
    assert price_usage(rows)["upstream_cost_micro_usd"] == 5_000


def test_voyage_embeddings_and_reranks_are_metered_across_branches(run_turn):
    state = run_turn()
    assert state["trusted_search_findings"][0]["posts"][0]["x_user_id"] == "10"
    assert sorted(
        (r["node"], r["model"], r["usage"]["total_tokens"])
        for r in state["usage_records"] if r["provider"] == "voyage"
    ) == [
        ("classify_womens_health", "voyage-4-large", 7),
        ("trusted_search", "rerank-2.5", 20),
        ("unrestricted_grok_search", "rerank-2.5", 10),
        ("womens_health_search", "rerank-2.5", 20),
    ]


def test_matching_calls_already_sent_are_counted_even_if_the_post_budget_expires(run_turn, monkeypatch):
    import time

    def slow_rerank(*args, **kwargs):
        time.sleep(0.3)
        return SimpleNamespace(total_tokens=17, results=[])

    monkeypatch.setattr(voyageai.Client, "rerank", slow_rerank)
    monkeypatch.setattr("health_agent.x_posts.POSTS_BUDGET_S", 0.2)
    rows = [
        r for r in run_turn()["usage_records"]
        if r["provider"] == "voyage" and r["model"] == "rerank-2.5"
    ]
    assert [row["usage"]["total_tokens"] for row in rows] == [17, 17, 17]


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
