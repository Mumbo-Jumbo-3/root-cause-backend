"""Unit tests for the Data Hub client, reranking, and diversity packing."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest

from health_agent.config import Settings
from health_agent.data_hub import (
    fetch_candidates,
    format_posts_for_judge,
    hit_to_finding,
    rerank_and_pack_hits,
    search_trusted_posts,
)
from health_agent.rag.retriever import clear_embedding_cache


def _hit(
    idx: int,
    *,
    handle: str = "grimhood",
    user_id: str = "100",
    head_id: str | None = None,
    content: str = "Magnesium supports deep sleep.",
) -> dict:
    hid = head_id or str(1000 + idx)
    return {
        "id": f"{hid}:{idx}",
        "content": content,
        "canonical_url": f"https://x.com/{handle}/status/{hid}",
        "author_x_user_id": user_id,
        "author_handle": handle,
        "unit_type": "post",
        "list_slugs": ["root-cause:trusted"],
        "published_at": "2026-03-15T12:00:00+00:00",
        "head_tweet_id": hid,
        "tweet_ids": [hid],
        "rrf_score": 0.03,
    }


def _settings(**overrides) -> Settings:
    base = {
        "voyage_api_key": "test-voyage",
        "data_hub_url": "https://data-hub.test",
        "data_hub_api_key": "secret-key",
    }
    base.update(overrides)
    return Settings(**base)


def test_fetch_candidates_requires_config():
    with pytest.raises(RuntimeError, match="DATA_HUB_URL"):
        fetch_candidates(
            "magnesium",
            list_slug="root-cause:trusted",
            query_embeddings=[],
            keyword_queries=["magnesium"],
            author_handles=None,
            settings=_settings(data_hub_url="", data_hub_api_key=""),
        )


def test_fetch_candidates_sends_bearer_and_filters():
    captured = {}

    def fake_post(url, *, headers, json):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        return httpx.Response(
            200,
            json={"results": [_hit(1)], "modes": ["vector", "keyword"], "took_ms": 20},
            request=httpx.Request("POST", url),
        )

    client = MagicMock()
    client.post.side_effect = fake_post
    with patch("health_agent.data_hub._http_client", return_value=client):
        hits = fetch_candidates(
            "What does Grimhood recommend for glyphosate?",
            list_slug="root-cause:trusted",
            query_embeddings=[[0.1] * 4],
            keyword_queries=["glyphosate detox"],
            author_handles=["grimhood"],
            settings=_settings(data_hub_fetch_limit=40),
        )

    assert len(hits) == 1
    assert captured["url"] == "https://data-hub.test/v1/search"
    assert captured["headers"] == {"Authorization": "Bearer secret-key"}
    assert captured["json"]["list_slugs"] == ["root-cause:trusted"]
    assert captured["json"]["author_handles"] == ["grimhood"]
    assert captured["json"]["keyword_queries"] == ["glyphosate detox"]
    assert captured["json"]["limit"] == 40


def test_rerank_and_pack_enforces_threshold_thread_and_author_caps():
    hits = [
        _hit(0, handle="alice", user_id="1", head_id="threadA"),
        _hit(1, handle="alice", user_id="1", head_id="threadA"),
        _hit(2, handle="alice", user_id="1", head_id="threadA"),  # 3rd chunk of threadA -> dropped
        _hit(3, handle="alice", user_id="1", head_id="threadB"),  # 3rd post by alice -> overflow
        _hit(4, handle="bob", user_id="2", head_id="threadC"),
        _hit(5, handle="carol", user_id="3", head_id="threadD"),  # below threshold -> dropped
    ]
    fake_client = MagicMock()
    fake_client.rerank.return_value = SimpleNamespace(
        total_tokens=42,
        results=[
            SimpleNamespace(index=0, relevance_score=0.95),
            SimpleNamespace(index=1, relevance_score=0.90),
            SimpleNamespace(index=2, relevance_score=0.88),
            SimpleNamespace(index=3, relevance_score=0.85),
            SimpleNamespace(index=4, relevance_score=0.80),
            SimpleNamespace(index=5, relevance_score=0.20),
        ],
    )
    settings = _settings(
        data_hub_rerank_threshold=0.35,
        data_hub_max_per_author=2,
        data_hub_max_per_thread=2,
    )
    with patch("health_agent.data_hub.voyage_client", return_value=fake_client):
        ranked = rerank_and_pack_hits("magnesium", hits, settings, top_k=3)

    # alice gets 2 (cap), bob gets 1 -> fills top_k=3 without overflowing alice's 3rd post.
    assert [h["id"] for h in ranked] == ["threadA:0", "threadA:1", "threadC:4"]

    # When top_k=4, overflow backfills alice's threadB (but never threadA's 3rd chunk).
    with patch("health_agent.data_hub.voyage_client", return_value=fake_client):
        ranked4 = rerank_and_pack_hits("magnesium", hits, settings, top_k=4)
    assert [h["id"] for h in ranked4] == ["threadA:0", "threadA:1", "threadC:4", "threadB:3"]


def test_hit_to_finding_and_judge_formatting():
    hit = {**_hit(1, handle="Grimhood", user_id="1706137237"), "relevance_score": 0.87654}
    finding = hit_to_finding(hit)
    assert finding["source_urls"] == ["https://x.com/Grimhood/status/1001"]
    assert finding["posts"] == [{
        "url": "https://x.com/Grimhood/status/1001",
        "handle": "Grimhood",
        "text": "Magnesium supports deep sleep.",
        "x_user_id": "1706137237",
    }]
    assert finding["score"] == 0.8765
    assert finding["published_at"] == "2026-03-15"
    assert finding["relevance"] == ""

    formatted = format_posts_for_judge([finding])
    assert "@Grimhood (2026-03-15): Magnesium supports deep sleep." == formatted


def test_search_trusted_posts_scopes_target_handles_to_list():
    clear_embedding_cache()
    captured = {}

    def fake_fetch(question, **kwargs):
        captured.update(kwargs)
        return [_hit(1, handle="LilyNicholsRDN", user_id="999")]

    fake_client = MagicMock()
    fake_client.embed.return_value = SimpleNamespace(total_tokens=5, embeddings=[[0.1] * 4, [0.2] * 4])
    fake_client.rerank.return_value = SimpleNamespace(
        total_tokens=10,
        results=[SimpleNamespace(index=0, relevance_score=0.91)],
    )
    with (
        patch("health_agent.data_hub.fetch_candidates", side_effect=fake_fetch),
        patch("health_agent.data_hub.voyage_client", return_value=fake_client),
        patch("health_agent.rag.retriever.voyage_client", return_value=fake_client),
    ):
        findings = search_trusted_posts(
            "What does Grimhood say about pregnancy?",
            list_slug="root-cause:womens-health",
            allowed_handles=["LilyNicholsRDN", "iam_preethi"],
            search_queries=["pregnancy iron"],
            target_handles=["grimhood"],  # Not in women's-health list -> ignored for this list.
            settings=_settings(),
            top_k=8,
        )

    assert captured["author_handles"] is None
    assert len(findings) == 1
    assert findings[0]["posts"][0]["x_user_id"] == "999"
