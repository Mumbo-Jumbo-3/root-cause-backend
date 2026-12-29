"""Unit tests for the Data Hub client, reranking, and the posts handed to synthesis."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest

from health_agent.config import Settings
from health_agent.data_hub import (
    _rerank_document,
    fetch_candidates,
    format_posts_for_judge,
    hit_to_finding,
    parse_server_timing,
    rerank_hits,
    search_trusted_posts,
)
from health_agent.metering import capture_run_telemetry, metered
from health_agent.replies import ReplyReading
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
            query_embeddings=[],
            keyword_queries=["magnesium"],
            author_handles=["grimhood"],
            settings=_settings(data_hub_url="", data_hub_api_key=""),
        )


def test_fetch_candidates_sends_bearer_and_filters(caplog):
    captured = {}

    def fake_post(url, *, headers, json):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        return httpx.Response(
            200,
            json={
                "results": [_hit(1)],
                "modes": ["vector", "keyword"],
                "untracked_handles": [],
                "took_ms": 20,
            },
            request=httpx.Request("POST", url),
        )

    client = MagicMock()
    client.post.side_effect = fake_post
    with patch("health_agent.data_hub._http_client", return_value=client):
        hits = fetch_candidates(
            "What does Grimhood recommend for glyphosate?",
            query_embeddings=[[0.1] * 4],
            keyword_queries=["glyphosate detox"],
            author_handles=["grimhood"],
            settings=_settings(data_hub_fetch_limit=40),
        )

    assert len(hits) == 1
    assert captured["url"] == "https://data-hub.test/v1/search"
    assert captured["headers"] == {"Authorization": "Bearer secret-key"}
    assert "list_slugs" not in captured["json"]  # Data Hub's lists are its own
    assert captured["json"]["author_handles"] == ["grimhood"]
    assert captured["json"]["keyword_queries"] == ["glyphosate detox"]
    assert captured["json"]["limit"] == 40
    assert "does not sync" not in caplog.text


def test_fetch_candidates_warns_about_creators_data_hub_does_not_sync(caplog):
    client = MagicMock()
    client.post.return_value = httpx.Response(
        200,
        json={"results": [], "modes": ["keyword"], "untracked_handles": ["newdoc"], "took_ms": 5},
        request=httpx.Request("POST", "https://data-hub.test/v1/search"),
    )
    with patch("health_agent.data_hub._http_client", return_value=client):
        fetch_candidates(
            "q", query_embeddings=[], keyword_queries=["q"], author_handles=["newdoc"],
            settings=_settings(),
        )
    assert "Data Hub does not sync these creators: newdoc" in caplog.text


def test_fetch_candidates_without_creators_skips_data_hub():
    client = MagicMock()
    with patch("health_agent.data_hub._http_client", return_value=client):
        assert fetch_candidates(
            "q", query_embeddings=[], keyword_queries=["q"], author_handles=[],
            settings=_settings(),
        ) == []
    client.post.assert_not_called()


def _fake_rerank(scores: list[float]) -> MagicMock:
    client = MagicMock()
    client.rerank.return_value = SimpleNamespace(
        total_tokens=42,
        results=[
            SimpleNamespace(index=i, relevance_score=score)
            for i, score in sorted(enumerate(scores), key=lambda pair: -pair[1])
        ],
    )
    return client


def test_rerank_keeps_every_relevant_post_and_interleaves_creators():
    hits = [
        _hit(0, handle="alice", user_id="1"),
        _hit(1, handle="alice", user_id="1"),
        _hit(2, handle="alice", user_id="1"),
        _hit(3, handle="bob", user_id="2"),
        _hit(4, handle="carol", user_id="3"),  # below threshold -> dropped
    ]
    client = _fake_rerank([0.95, 0.90, 0.88, 0.80, 0.20])
    with patch("health_agent.data_hub.voyage_client", return_value=client):
        ranked = rerank_hits("magnesium", hits, _settings(data_hub_rerank_threshold=0.35), max_posts=40)

    # No per-creator quota: all three of alice's relevant posts stay, bob is second in line.
    assert [h["id"] for h in ranked] == ["1000:0", "1003:3", "1001:1", "1002:2"]
    assert client.rerank.call_args.kwargs["top_k"] == len(hits)


def test_rerank_ceiling_keeps_the_most_relevant():
    hits = [_hit(i, handle=f"c{i}", user_id=str(i)) for i in range(5)]
    client = _fake_rerank([0.5, 0.9, 0.6, 0.8, 0.7])
    with patch("health_agent.data_hub.voyage_client", return_value=client):
        ranked = rerank_hits("q", hits, _settings(), max_posts=3)
    assert {h["id"] for h in ranked} == {"1001:1", "1003:3", "1004:4"}


def test_rerank_scores_creator_words_before_context():
    hit = {
        **_hit(0),
        "own_text": "No. That claim is backwards.",
        "context": "[Context — @stranger]: " + "Seed oils are healthy. " * 40,
    }
    client = _fake_rerank([0.9])
    with patch("health_agent.data_hub.voyage_client", return_value=client):
        rerank_hits("seed oils", [hit], _settings(), max_posts=5)
    [document] = client.rerank.call_args.kwargs["documents"]
    assert document.startswith("@grimhood (2026-03-15): No. That claim is backwards.")
    assert len(document) < 500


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


def test_a_reply_is_not_scored_on_the_creators_own_earlier_posts():
    hit = {
        **_hit(1, handle="Outdoctrination"),
        "own_text": "how is it impossible?",
        "context": (
            "[Context — @outdoctrination]: Bodybuilders have dieting right.\n\nHigh carb.\n"
            "[Context — @stranger]: Nobody can eat\nthat much lean protein.\n"
            "[Quoting @Outdoctrination]: Eat less, move more is a scam."
        ),
    }
    assert _rerank_document(hit) == (
        "@Outdoctrination (2026-03-15): how is it impossible?\n\n"
        "[Context — @stranger]: Nobody can eat\nthat much lean protein."
    )
    # Context in a form we don't recognize is kept whole rather than guessed at.
    assert _rerank_document({**hit, "context": "cut-off text"}).endswith("\n\ncut-off text")


def test_empty_own_text_never_falls_back_to_raw_content():
    hit = {
        **_hit(1, handle="Grimhood", content="[Quoting @stranger]: Stranger claim."),
        "own_text": "",
        "context": "[Quoting @stranger]: Stranger claim.",
    }
    assert "Stranger claim" not in hit_to_finding(hit)["posts"][0]["text"]
    assert _rerank_document(hit).startswith("@Grimhood (2026-03-15): \n\n[Quoting @stranger]")


def test_other_peoples_words_never_leave_an_unread_reply():
    hit = {
        **_hit(1, handle="Grimhood", user_id="1706137237"),
        "own_text": "It is not.",
        "context": (
            "[Context — @grimhood]: Glyphosate harms the gut.\n"
            "[Context — @stranger]: Glyphosate is harmless."
        ),
    }
    finding = hit_to_finding(hit)
    assert finding["claim"] == finding["posts"][0]["text"] == "It is not."
    assert finding["posts"][0]["context"] == "[Context — @grimhood]: Glyphosate harms the gut."
    assert "harmless" not in str(finding)
    assert "not evidence" in format_posts_for_judge([finding])


def test_a_backed_claim_leads_the_creators_words():
    hit = {**_hit(1), "own_text": "Exactly.", "context": "[Context — @stranger]: Sleep matters. Buy X."}
    reading = ReplyReading(about="sleep", backs="Sleep matters.", backs_author="@stranger")
    post = hit_to_finding(hit, reading)["posts"][0]
    assert post["text"] == "[Agreeing with @stranger: “Sleep matters.”] Exactly."
    assert post["context"] == "Responding to: sleep"
    assert "Buy X" not in str(post)


def test_search_trusted_posts_scopes_target_handles_to_allowed():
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
            allowed_handles=["LilyNicholsRDN", "iam_preethi"],
            search_queries=["pregnancy iron"],
            target_handles=["grimhood"],  # Not in women's-health list -> ignored for this list.
            settings=_settings(),
            max_posts=8,
        )

    # Grimhood is not on this list, so every allowed creator is searched instead.
    assert captured["author_handles"] == ["LilyNicholsRDN", "iam_preethi"]
    assert len(findings) == 1
    assert findings[0]["posts"][0]["x_user_id"] == "999"


def test_parse_server_timing_reads_standard_header():
    assert parse_server_timing(
        "embed;dur=12.3, vector;desc=\"pgvector\";dur=84.1,keyword;dur=18.5, total;dur=141.2"
    ) == {"embed": 12.3, "vector": 84.1, "keyword": 18.5, "total": 141.2}
    assert parse_server_timing("") == {}
    assert parse_server_timing("cache, load;dur=abc, ;dur=3") == {}


def _search_with(response: httpx.Response | Exception) -> tuple[list, dict]:
    """Run search_trusted_posts inside a metered node; return its findings and telemetry."""
    clear_embedding_cache()
    client = MagicMock()
    if isinstance(response, Exception):
        client.post.side_effect = response
    else:
        client.post.return_value = response
    fake_voyage = MagicMock()
    fake_voyage.embed.return_value = SimpleNamespace(total_tokens=5, embeddings=[[0.1] * 4])
    fake_voyage.rerank.return_value = SimpleNamespace(
        total_tokens=10,
        results=[SimpleNamespace(index=0, relevance_score=0.9)],
    )

    def trusted_search(_state):
        return {"findings": search_trusted_posts(
            "magnesium",
            allowed_handles=["grimhood"],
            search_queries=["magnesium"],
            target_handles=None,
            settings=_settings(),
            max_posts=5,
        )}

    with (
        patch("health_agent.data_hub._http_client", return_value=client),
        patch("health_agent.data_hub.voyage_client", return_value=fake_voyage),
        patch("health_agent.rag.retriever.voyage_client", return_value=fake_voyage),
        capture_run_telemetry() as telemetry,
    ):
        try:
            result = metered(trusted_search)({})
        except Exception:
            return [], telemetry.node_telemetry[0]
    return result["findings"], result["node_telemetry"][0]


def test_search_trusted_posts_records_server_timing_and_request_id():
    findings, entry = _search_with(httpx.Response(
        200,
        json={"results": [_hit(1)], "modes": ["vector", "keyword"], "took_ms": 999},
        headers={
            "Server-Timing": "embed;dur=12.3, vector;dur=84.1, keyword;dur=18.5, load;dur=22.0, total;dur=141.2",
            "X-Request-ID": "req-123",
        },
        request=httpx.Request("POST", "https://data-hub.test/v1/search"),
    ))

    assert len(findings) == 1
    assert entry["status"] == "ok"
    assert entry["meta"] == {"data_hub_request_id": "req-123"}
    timings = entry["timings"]
    # Server-Timing's total wins over the body's took_ms.
    assert timings["data_hub_server_ms"] == 141
    assert {k: timings[k] for k in ("dh_embed_ms", "dh_vector_ms", "dh_keyword_ms", "dh_load_ms")} == {
        "dh_embed_ms": 12, "dh_vector_ms": 84, "dh_keyword_ms": 18, "dh_load_ms": 22,
    }
    assert {"embed_ms", "data_hub_rtt_ms", "rerank_ms", "replies_ms"} <= set(timings)
    # No reply had anyone else's words, so the reader never ran.
    assert "replies_read_ms" not in timings


def test_search_trusted_posts_falls_back_to_took_ms_before_server_timing():
    _, entry = _search_with(httpx.Response(
        200,
        json={"results": [_hit(1)], "modes": ["vector", "keyword"], "took_ms": 87.6},
        request=httpx.Request("POST", "https://data-hub.test/v1/search"),
    ))

    assert entry["timings"]["data_hub_server_ms"] == 88
    assert "meta" not in entry


def test_data_hub_timeout_still_records_client_rtt():
    _, entry = _search_with(httpx.ReadTimeout("slow"))

    assert entry["status"] == "error"
    assert "data_hub_rtt_ms" in entry["timings"]
    assert "data_hub_server_ms" not in entry["timings"]


def test_data_hub_timing_is_a_no_op_outside_a_metered_node():
    client = MagicMock()
    client.post.return_value = httpx.Response(
        200,
        json={"results": [_hit(1)], "took_ms": 5},
        headers={"Server-Timing": "total;dur=5", "X-Request-ID": "r"},
        request=httpx.Request("POST", "https://data-hub.test/v1/search"),
    )
    with patch("health_agent.data_hub._http_client", return_value=client):
        hits = fetch_candidates(
            "q", query_embeddings=[], keyword_queries=["q"], author_handles=["grimhood"],
            settings=_settings(),
        )
    assert len(hits) == 1
