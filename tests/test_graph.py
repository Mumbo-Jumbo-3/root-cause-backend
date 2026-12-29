import json
import time
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from health_agent.config import Settings
from health_agent.graph import (
    HISTORY_MESSAGE_CHARS,
    HISTORY_MESSAGES,
    STATUS_EMPTY,
    STATUS_ERROR,
    STATUS_SKIPPED,
    STATUS_SUCCESS,
    SYNTHESIS_FALLBACK_TEXT,
    QuestionAnalysis,
    SearchFinding,
    SufficiencyVerdict,
    _coerce_findings_payload,
    _conversation_transcript,
    _normalize_findings,
    _normalize_queries,
    build_graph,
)


def _make_search_model(
    content=None, *, error: Exception | None = None, capture_bind=None, captured_calls=None
):
    model = MagicMock()
    configured = MagicMock()
    bound = MagicMock()

    def fake_with_config(cfg):
        return configured

    def fake_bind(**kwargs):
        if capture_bind is not None:
            capture_bind["kwargs"] = kwargs
        return bound

    def fake_invoke(messages, **kwargs):
        if captured_calls is not None:
            captured_calls.append(messages)
        if error is not None:
            raise error
        return AIMessage(content=content)

    model.with_config = fake_with_config
    configured.bind = fake_bind
    bound.invoke = fake_invoke
    return model


def _make_claude_model(captured=None):
    model = MagicMock()

    def fake_invoke(messages, **kwargs):
        if captured is not None:
            captured["messages"] = messages
        return AIMessage(content="final answer")

    model.invoke = fake_invoke
    return model


_STRUCTURED_DEFAULTS = {
    QuestionAnalysis: {
        "standalone_question": "",
        "is_womens_health": False,
        "route": "research",
        "search_queries": [],
        "target_handles": [],
    },
    SufficiencyVerdict: {
        "sufficient": False,
        "reason": "",
    },
}


def _make_json_model(
    *payloads,
    error: Exception | None = None,
    parsing_error: Exception | None = None,
    usage_metadata: dict | None = None,
):
    model = MagicMock()
    model.invoke = MagicMock()

    def fake_with_structured_output(schema, *, method=None, include_raw=False, **kwargs):
        assert method == "json_schema"
        assert include_raw is True
        if error is not None:
            model.invoke.side_effect = error
        elif parsing_error is not None:
            model.invoke.return_value = {
                "raw": AIMessage(content="", usage_metadata=usage_metadata),
                "parsed": None,
                "parsing_error": parsing_error,
            }
        else:
            responses = [
                {
                    "raw": AIMessage(content="", usage_metadata=usage_metadata),
                    "parsed": schema(**{**_STRUCTURED_DEFAULTS.get(schema, {}), **payload}),
                    "parsing_error": None,
                }
                for payload in payloads
            ]
            if len(responses) == 1:
                model.invoke.return_value = responses[0]
            else:
                model.invoke.side_effect = responses
        return model

    model.with_structured_output = MagicMock(side_effect=fake_with_structured_output)
    # Structured models are tagged nostream; the tagged runnable invokes the same model.
    model.with_config = MagicMock(return_value=model)
    return model


def _make_tracked_json_model(payload):
    """Alias kept for clarity when tests assert on `.invoke.call_count`."""
    return _make_json_model(payload)


@pytest.fixture(autouse=True)
def _no_voyage_prewarm():
    """Keep graph unit tests off the network (Voyage pre-warm)."""
    with patch("health_agent.graph.embed_queries_cached", return_value=[]):
        yield


def _finding(
    claim="Magnesium can support sleep quality.",
    source_urls=None,
    relevance="This directly addresses the user's question.",
):
    return {
        "claim": claim,
        "source_urls": (
            ["https://x.com/example/status/123"]
            if source_urls is None
            else source_urls
        ),
        "relevance": relevance,
    }


def _dh_finding(
    text="Magnesium supports deep sleep.",
    handle="grimhood",
    url="https://x.com/grimhood/status/123",
    x_user_id="451",
    score=0.85,
    published_at="2026-03-15",
):
    return {
        "claim": text,
        "source_urls": [url],
        "relevance": "",
        "posts": [{"url": url, "handle": handle, "text": text, "x_user_id": x_user_id}],
        "unit_type": "post",
        "published_at": published_at,
        "score": score,
    }


def _build_graph(
    *,
    unrestricted=None,
    claude=None,
    conversational_claude=None,
    judge=None,
    classifier=None,
    checkpointer=None,
):
    settings = Settings(
        voyage_api_key="test-voyage-key",
        anthropic_api_key="test-anthropic-key",
        xai_api_key="test-xai-key",
        data_hub_url="https://data-hub.test",
        data_hub_api_key="test-dh-key",
    )
    synth_default = claude or MagicMock()
    with (
        patch(
            "health_agent.graph.get_unrestricted_grok_model",
            return_value=unrestricted or MagicMock(),
        ),
        patch("health_agent.graph.get_claude_synthesis_model", return_value=synth_default),
        patch(
            "health_agent.graph.get_claude_conversational_model",
            return_value=conversational_claude or synth_default,
        ),
        patch(
            "health_agent.graph.get_claude_judge_model",
            return_value=judge or _make_json_model({"sufficient": False, "reason": "test"}),
        ),
        patch(
            "health_agent.graph.get_claude_classifier_model",
            return_value=classifier or _make_json_model({"is_womens_health": False}),
        ),
    ):
        graph = build_graph(settings, checkpointer=checkpointer)
    return graph


def _get_node_func(
    node_name,
    *,
    unrestricted=None,
    claude=None,
    conversational_claude=None,
    judge=None,
    classifier=None,
):
    graph = _build_graph(
        unrestricted=unrestricted,
        claude=claude,
        conversational_claude=conversational_claude,
        judge=judge,
        classifier=classifier,
    )
    func = graph.get_graph().nodes[node_name].data.func

    def call(state):
        # Downstream nodes research `question`, which the classifier derives from the
        # latest message; a single-turn question stands alone, so it is that message.
        state.setdefault("question", state["messages"][-1].content)
        return func(state)

    return call


def _telemetry(result: dict) -> dict:
    """The one node_telemetry entry a metered node returns."""
    (entry,) = result["node_telemetry"]
    return entry


def test_graph_compiles():
    graph = _build_graph()
    assert graph is not None


def test_graph_has_expected_nodes():
    graph = _build_graph()
    node_names = set(graph.get_graph().nodes.keys())
    assert "classify_womens_health" in node_names
    assert "trusted_search" in node_names
    assert "womens_health_search" in node_names
    assert "unrestricted_grok_search" in node_names
    assert "rag_retrieve_base" in node_names
    assert "rag_retrieve_enrich" in node_names
    assert "rag_merge" in node_names
    assert "sufficiency_gate" in node_names
    assert "claude_synthesize" in node_names


def test_graph_has_expected_topology():
    graph = _build_graph()
    graph_data = graph.get_graph()

    start_targets = {e.target for e in graph_data.edges if e.source == "__start__"}
    assert start_targets == {"classify_womens_health"}

    classify_targets = {
        e.target for e in graph_data.edges if e.source == "classify_womens_health"
    }
    assert "trusted_search" in classify_targets
    assert "womens_health_search" in classify_targets
    assert "rag_retrieve_base" in classify_targets
    assert "rag_retrieve_enrich" in classify_targets

    assert ("rag_merge", "rag_retrieve_base") in {
        (e.target, e.source) for e in graph_data.edges
    }
    assert ("rag_merge", "rag_retrieve_enrich") in {
        (e.target, e.source) for e in graph_data.edges
    }

    gate_sources = {e.source for e in graph_data.edges if e.target == "sufficiency_gate"}
    assert "trusted_search" in gate_sources
    assert "womens_health_search" in gate_sources
    assert "rag_merge" in gate_sources

    synthesize_sources = {
        e.source for e in graph_data.edges if e.target == "claude_synthesize"
    }
    assert "unrestricted_grok_search" in synthesize_sources

    end_sources = {e.source for e in graph_data.edges if e.target == "__end__"}
    assert "claude_synthesize" in end_sources


def test_trusted_search_calls_data_hub_and_sets_status():
    fn = _get_node_func("trusted_search")
    sample = [_dh_finding()]

    with patch("health_agent.graph.search_trusted_posts", return_value=sample) as mock_dh:
        result = fn(
            {
                "messages": [HumanMessage(content="test")],
                "trusted_refined_queries": ["magnesium sleep", "magnesium recovery"],
                "target_handles": ["grimhood"],
            }
        )

    mock_dh.assert_called_once()
    assert mock_dh.call_args.kwargs["allowed_handles"] == Settings().trusted_x_accounts
    assert mock_dh.call_args.kwargs["search_queries"] == ["magnesium sleep", "magnesium recovery"]
    assert mock_dh.call_args.kwargs["target_handles"] == ["grimhood"]
    assert result["trusted_search_findings"] == sample
    assert "@grimhood (2026-03-15): Magnesium supports deep sleep." in result["trusted_search_response"]
    assert result["trusted_search_status"] == STATUS_SUCCESS
    detail = result["trace"][0]["detail"]
    assert result["trace"][0]["meta"]["posts"] == 1
    assert detail["queries"] == ["magnesium sleep", "magnesium recovery"]
    assert detail["findings"][0]["id"] == "x-trusted-1"
    assert detail["findings"][0]["score"] == 0.85


def test_trusted_search_error_sets_error_status():
    fn = _get_node_func("trusted_search")
    with patch("health_agent.graph.search_trusted_posts", side_effect=RuntimeError("data hub down")):
        result = fn({"messages": [HumanMessage(content="benefits of magnesium")]})

    assert result["trusted_search_findings"] == []
    assert result["trusted_search_response"] == "[]"
    assert result["trusted_search_status"] == STATUS_ERROR


def test_unrestricted_grok_search_parses_json_and_sets_status():
    content = json.dumps(
        {
            "findings": [
                _finding(
                    claim="Broader X discussion mentions magnesium.",
                    source_urls=[],
                )
            ]
        }
    )
    unrestricted_model = _make_search_model(content)
    fn = _get_node_func("unrestricted_grok_search", unrestricted=unrestricted_model)

    result = fn({"messages": [HumanMessage(content="test")]})

    assert result["unrestricted_search_findings"] == [
        _finding(claim="Broader X discussion mentions magnesium.", source_urls=[])
    ]
    assert result["unrestricted_search_status"] == STATUS_SUCCESS


def test_womens_health_search_calls_data_hub_and_sets_status():
    sample = [
        _dh_finding(
            text="Thyroid medication often needs closer monitoring in pregnancy.",
            handle="iam_preethi",
            url="https://x.com/iam_preethi/status/123",
            x_user_id="999",
        )
    ]
    fn = _get_node_func("womens_health_search")

    with patch("health_agent.graph.search_trusted_posts", return_value=sample) as mock_dh:
        result = fn(
            {
                "messages": [HumanMessage(content="Hashimoto's and pregnancy")],
                "is_womens_health": True,
                "trusted_refined_queries": ["Hashimoto pregnancy thyroid"],
            }
        )

    assert mock_dh.call_args.kwargs["allowed_handles"] == Settings().womens_health_x_accounts
    assert result["womens_health_search_findings"] == sample
    assert result["womens_health_search_status"] == STATUS_SUCCESS


def test_unrestricted_grok_search_error_sets_error_status():
    unrestricted_model = _make_search_model(error=RuntimeError("boom"))
    fn = _get_node_func("unrestricted_grok_search", unrestricted=unrestricted_model)

    result = fn({"messages": [HumanMessage(content="test")]})

    assert result["unrestricted_search_findings"] == []
    assert result["unrestricted_search_response"] == "[]"
    assert result["unrestricted_search_status"] == STATUS_ERROR


def test_unrestricted_grok_search_has_no_account_filter():
    captured = {}
    unrestricted_model = _make_search_model(
        json.dumps({"findings": [_finding(claim="ok")]}),
        capture_bind=captured,
    )
    fn = _get_node_func("unrestricted_grok_search", unrestricted=unrestricted_model)

    fn({"messages": [HumanMessage(content="test")]})

    assert captured["kwargs"]["tools"][0]["type"] == "x_search"
    assert "allowed_x_handles" not in captured["kwargs"]["tools"][0]


def test_rag_retrieve_base_uses_original_query_only():
    fn = _get_node_func("rag_retrieve_base")

    with patch("health_agent.graph._run_search_retrieval", return_value=[]) as mock_retrieve:
        result = fn({"messages": [HumanMessage(content="benefits of magnesium")]})

    mock_retrieve.assert_called_once()
    assert mock_retrieve.call_args[0][0] == ["benefits of magnesium"]
    assert result["base_rag_status"] == STATUS_EMPTY


def test_rag_retrieve_enrich_uses_trusted_refined_queries_only():
    fn = _get_node_func("rag_retrieve_enrich")

    with patch("health_agent.graph._run_search_retrieval", return_value=[]) as mock_retrieve:
        result = fn(
            {
                "messages": [HumanMessage(content="benefits of magnesium")],
                "trusted_refined_queries": [
                    "benefits of magnesium",
                    "magnesium sleep",
                    "magnesium recovery",
                ],
            }
        )

    mock_retrieve.assert_called_once()
    assert mock_retrieve.call_args[0][0] == ["magnesium sleep", "magnesium recovery"]
    assert result["enrich_rag_status"] == STATUS_EMPTY


def test_rag_merge_dedupes_and_reranks():
    fn = _get_node_func("rag_merge")
    doc = Document(page_content="same doc", metadata={"source": "a"})

    with patch(
        "health_agent.graph.rerank_documents",
        side_effect=lambda query, docs, settings: docs,
    ) as mock_rerank:
        result = fn(
            {
                "messages": [HumanMessage(content="benefits of magnesium")],
                "base_rag_docs": [doc],
                "enrich_rag_docs": [doc],
                "base_rag_status": STATUS_SUCCESS,
                "enrich_rag_status": STATUS_SUCCESS,
            }
        )

    assert len(mock_rerank.call_args[0][1]) == 1
    assert result["rag_status"] == STATUS_SUCCESS
    assert result["rag_context"] == "same doc"


def test_rag_merge_event_references_docs_without_repeating_their_text():
    """Base and enrich events already carry each doc's text; merge sends hits only."""
    fn = _get_node_func("rag_merge")
    doc = Document(page_content="same doc", metadata={"source": "a"})

    with patch(
        "health_agent.graph.rerank_documents",
        side_effect=lambda query, docs, settings: docs,
    ):
        result = fn(
            {
                "messages": [HumanMessage(content="benefits of magnesium")],
                "base_rag_docs": [doc],
                "enrich_rag_docs": [],
                "base_rag_status": STATUS_SUCCESS,
                "enrich_rag_status": STATUS_EMPTY,
            }
        )

    detail = result["trace"][0]["detail"]
    assert [hit["origin"] for hit in detail["hits"]] == ["base"]
    assert detail["docs"] == {}


def test_claude_synthesize_includes_question_and_statuses():
    captured = {}
    claude_model = _make_claude_model(captured)
    fn = _get_node_func("claude_synthesize", claude=claude_model)

    fn(
        {
            "messages": [HumanMessage(content="What are the benefits of magnesium?")],
            "trusted_search_response": "Trusted analysis",
            "trusted_refined_queries": ["magnesium sleep"],
            "trusted_search_status": STATUS_SUCCESS,
            "unrestricted_search_response": "Broader X analysis",
            "unrestricted_search_status": STATUS_EMPTY,
            "base_rag_docs": [],
            "base_rag_status": STATUS_SUCCESS,
            "enrich_rag_docs": [],
            "enrich_rag_status": STATUS_EMPTY,
            "merged_rag_docs": [],
            "rag_status": STATUS_SUCCESS,
            "rag_context": "Resource context",
        }
    )

    human_messages = [m for m in captured["messages"] if isinstance(m, HumanMessage)]
    content = human_messages[-1].content

    assert "What are the benefits of magnesium?" in content
    assert "Curated research archive" in content
    assert "Trusted X Search: success" in content
    assert "Unrestricted X Search: empty" in content
    assert "No evidence documents were retrieved." in content


def _synth_state(**overrides):
    state = {
        "messages": [HumanMessage(content="Does zinc help fertility?")],
        "trusted_search_findings": [
            _finding(
                claim="Zinc supports sperm motility.",
                source_urls=["https://x.com/hubermanlab/status/111"],
                relevance="Directly about male fertility.",
            )
        ],
        "trusted_search_response": "[]",
        "trusted_refined_queries": ["zinc sperm"],
        "trusted_search_status": STATUS_SUCCESS,
        "unrestricted_search_response": "",
        "unrestricted_search_status": STATUS_SKIPPED,
        "base_rag_docs": [],
        "base_rag_status": STATUS_SUCCESS,
        "enrich_rag_docs": [],
        "enrich_rag_status": STATUS_EMPTY,
        "merged_rag_docs": [
            Document(
                page_content="Zinc > Fertility\n\nZinc deficiency lowers testosterone.",
                metadata={
                    "title": "Thyroid and Fertility",
                    "author": "Ray Peat",
                    "header_path": "Zinc > Fertility",
                    "source_path": "peat/thyroid.md",
                    "chunk_index": 3,
                    "relevance_score": 0.91,
                },
            )
        ],
        "rag_status": STATUS_SUCCESS,
        "rag_context": "ctx",
        "trace": [{"phase": "gate", "status": "completed", "meta": {"sufficient": True}}],
    }
    state.update(overrides)
    return state


def test_claude_synthesize_attaches_evidence_as_citable_documents():
    captured = {}
    fn = _get_node_func("claude_synthesize", claude=_make_claude_model(captured))

    fn(_synth_state())

    content = captured["messages"][-1].content
    documents = [block for block in content if block.get("type") == "document"]
    assert [d["title"] for d in documents] == [
        "Thyroid and Fertility — Ray Peat",
        "Trusted X accounts — @hubermanlab",
    ]
    assert all(d["citations"] == {"enabled": True} for d in documents)
    # The header prefix is stripped so quotes match the excerpt shown in the trace.
    assert documents[0]["source"]["data"] == "Zinc deficiency lowers testosterone."
    assert documents[0]["context"] == "Section: Zinc > Fertility"
    assert documents[1]["context"] == "Why it matters: Directly about male fertility."
    assert content[-1]["type"] == "text"
    assert "1 curated research archive excerpts and 1 X findings" in content[-1]["text"]


def test_claude_synthesize_cites_the_posts_behind_a_finding():
    captured = {}
    fn = _get_node_func("claude_synthesize", claude=_make_claude_model(captured))
    finding = {
        **_finding(
            claim="Zinc supports sperm motility.",
            source_urls=["https://x.com/hubermanlab/status/111"],
            relevance="Directly about male fertility.",
        ),
        "posts": [{"handle": "hubermanlab", "text": "Zinc is key for sperm motility."}],
    }

    fn(_synth_state(trusted_search_findings=[finding]))

    content = captured["messages"][-1].content
    document = [block for block in content if block.get("type") == "document"][-1]
    assert document["source"]["data"] == "@hubermanlab: Zinc is key for sperm motility."
    assert document["context"] == (
        "Summary: Zinc supports sperm motility.\nWhy it matters: Directly about male fertility."
    )


def test_claude_synthesize_flattens_citations_and_persists_trace():
    claude_model = MagicMock()
    claude_model.invoke = lambda messages, **kwargs: AIMessage(
        id="run-1",
        content=[
            {"type": "text", "text": "Zinc matters. "},
            {
                "type": "text",
                "text": "Low zinc lowers testosterone",
                "citations": [
                    {"type": "char_location", "document_index": 0, "cited_text": "Zinc deficiency lowers testosterone."},
                    {"type": "char_location", "document_index": 9, "cited_text": "out of range"},
                ],
            },
            {"type": "text", "text": ".", "citations": None},
            {
                "type": "text",
                "text": " Motility improves.",
                "citations": [
                    {"type": "char_location", "document_index": 1, "cited_text": "Zinc supports sperm motility."}
                ],
            },
        ],
    )
    fn = _get_node_func("claude_synthesize", claude=claude_model)

    result = fn(_synth_state(run_started_at=0.0))
    answer = result["messages"][-1]

    assert answer.id == "run-1"
    assert answer.content == "Zinc matters. Low zinc lowers testosterone. Motility improves."
    citations = answer.additional_kwargs["citations"]
    assert [(c["offset"], c["quote"]) for c in citations] == [
        (len("Zinc matters. Low zinc lowers testosterone"), "Zinc deficiency lowers testosterone."),
        (len(answer.content), "Zinc supports sperm motility."),
    ]
    assert citations[0]["evidence_id"].startswith("doc-")
    assert citations[1]["evidence_id"] == "x-trusted-1"

    trace = answer.additional_kwargs["research_trace"]
    assert trace["version"] == 1
    assert trace["elapsed_ms"] > 0
    assert [e["phase"] for e in trace["events"]] == ["gate", "synthesize"]
    assert trace["events"][-1]["detail"]["evidence"] == [
        citations[0]["evidence_id"],
        "x-trusted-1",
    ]
    assert result["trace"] == [trace["events"][-1]]


def test_unrestricted_grok_search_drops_urls_grok_never_cited():
    payload = json.dumps(
        {
            "findings": [
                _finding(
                    source_urls=[
                        "https://x.com/hubermanlab/status/111",
                        "https://x.com/hubermanlab/status/999",
                    ]
                )
            ]
        }
    )
    model = _make_search_model(payload)
    bound = model.with_config({}).bind()
    bound.invoke = lambda messages, **kwargs: AIMessage(
        content=payload,
        additional_kwargs={"citations": ["https://x.com/i/status/111"]},
    )
    fn = _get_node_func("unrestricted_grok_search", unrestricted=model)

    result = fn({"messages": [HumanMessage(content="magnesium sleep")]})

    assert result["unrestricted_search_findings"][0]["source_urls"] == [
        "https://x.com/hubermanlab/status/111"
    ]
    detail = result["trace"][0]["detail"]
    assert detail["posts"] == ["https://x.com/i/status/111"]
    assert result["trace"][0]["meta"]["posts"] == 1
    assert detail["findings"][0]["id"] == "x-broad-1"
    assert detail["findings"][0]["handles"] == ["hubermanlab"]


def test_claude_synthesize_falls_back_on_empty_string(caplog):
    claude_model = MagicMock()
    claude_model.invoke = lambda messages, **kwargs: AIMessage(content="")
    fn = _get_node_func("claude_synthesize", claude=claude_model)

    with caplog.at_level("WARNING", logger="health_agent.graph"):
        result = fn(
            {
                "messages": [HumanMessage(content="How do I sleep better?")],
                "trusted_search_response": "trusted",
                "trusted_refined_queries": [],
                "trusted_search_status": STATUS_SUCCESS,
                "unrestricted_search_response": "",
                "unrestricted_search_status": "skipped",
                "base_rag_docs": [],
                "base_rag_status": STATUS_SUCCESS,
                "enrich_rag_docs": [],
                "enrich_rag_status": STATUS_EMPTY,
                "merged_rag_docs": [],
                "rag_status": STATUS_SUCCESS,
                "rag_context": "rag",
            }
        )

    assert result["messages"][-1].content == SYNTHESIS_FALLBACK_TEXT
    assert any("empty content" in rec.message for rec in caplog.records)


def test_claude_synthesize_falls_back_on_tool_only_blocks(caplog):
    claude_model = MagicMock()
    claude_model.invoke = lambda messages, **kwargs: AIMessage(
        content=[{"type": "tool_use", "id": "t1", "name": "x", "input": {}}]
    )
    fn = _get_node_func("claude_synthesize", claude=claude_model)

    with caplog.at_level("WARNING", logger="health_agent.graph"):
        result = fn(
            {
                "messages": [HumanMessage(content="Why do I feel tired?")],
                "trusted_search_response": "trusted",
                "trusted_refined_queries": [],
                "trusted_search_status": STATUS_SUCCESS,
                "unrestricted_search_response": "",
                "unrestricted_search_status": "skipped",
                "base_rag_docs": [],
                "base_rag_status": STATUS_SUCCESS,
                "enrich_rag_docs": [],
                "enrich_rag_status": STATUS_EMPTY,
                "merged_rag_docs": [],
                "rag_status": STATUS_SUCCESS,
                "rag_context": "rag",
            }
        )

    assert result["messages"][-1].content == SYNTHESIS_FALLBACK_TEXT


def test_graph_invokes_claude_even_if_trusted_search_fails():
    unrestricted_model = _make_search_model(json.dumps({"initial_response": "Broader X analysis"}))
    claude_model = _make_claude_model()
    graph = _build_graph(
        unrestricted=unrestricted_model,
        claude=claude_model,
    )

    with (
        patch("health_agent.graph.search_trusted_posts", side_effect=RuntimeError("trusted boom")),
        patch("health_agent.graph._run_search_retrieval", return_value=[]),
        patch("health_agent.graph.rerank_documents", side_effect=lambda query, docs, settings: docs),
    ):
        result = graph.invoke({"messages": [HumanMessage(content="benefits of magnesium")]})

    assert result["trusted_search_status"] == STATUS_ERROR
    assert result["unrestricted_search_status"] == STATUS_SUCCESS
    assert result["messages"][-1].content == "final answer"


# ---------------------------------------------------------------------------
# Group B: pure helper unit tests (no graph build, no LLM)
# ---------------------------------------------------------------------------


def test_normalize_findings_drops_non_http_urls():
    findings = [
        SearchFinding(
            claim="ok",
            source_urls=[
                "https://x.com/a/status/1",
                "notaurl",
                "ftp://x.com/a/status/2",
                "example.com/no-scheme",
            ],
            relevance="why",
        )
    ]
    normalized = _normalize_findings(findings)
    assert normalized[0]["source_urls"] == ["https://x.com/a/status/1"]


def test_normalize_findings_caps_urls_at_three_per_finding_and_dedupes():
    findings = [
        SearchFinding(
            claim="ok",
            source_urls=[
                "https://x.com/a/1",
                "https://x.com/a/1",  # duplicate
                "https://x.com/b/2",
                "https://x.com/c/3",
                "https://x.com/d/4",  # over cap
            ],
            relevance="why",
        )
    ]
    normalized = _normalize_findings(findings)
    assert normalized[0]["source_urls"] == [
        "https://x.com/a/1",
        "https://x.com/b/2",
        "https://x.com/c/3",
    ]


def test_normalize_findings_caps_total_findings_at_ten():
    findings = [
        SearchFinding(claim=f"claim {i}", source_urls=[], relevance="why")
        for i in range(15)
    ]
    normalized = _normalize_findings(findings)
    assert len(normalized) == 10
    assert normalized[0]["claim"] == "claim 0"
    assert normalized[-1]["claim"] == "claim 9"


def test_normalize_findings_drops_empty_claim_or_relevance():
    findings = [
        SearchFinding(claim="", source_urls=[], relevance="why"),
        SearchFinding(claim="ok", source_urls=[], relevance=""),
        SearchFinding(claim="kept", source_urls=[], relevance="why"),
    ]
    normalized = _normalize_findings(findings)
    assert [f["claim"] for f in normalized] == ["kept"]


def test_normalize_findings_strips_grok_render_tags_from_text_fields():
    findings = [
        SearchFinding(
            claim='Magnesium helps <grok:render type="cite">@hubermanlab</grok:render> sleep.',
            source_urls=[],
            relevance='See <grok:render type="cite">@foundmyfitness</grok:render> on minerals.',
        )
    ]
    normalized = _normalize_findings(findings)
    assert "<grok:render" not in normalized[0]["claim"]
    assert "<grok:render" not in normalized[0]["relevance"]


def test_normalize_queries_dedupes_case_insensitively_and_drops_blanks():
    result = _normalize_queries(
        ["Magnesium sleep", "magnesium sleep", "  ", "magnesium recovery"],
        original_query="benefits of magnesium",
    )
    assert result == ["Magnesium sleep", "magnesium recovery"]


def test_normalize_queries_falls_back_to_original_when_all_empty():
    result = _normalize_queries(["", "   ", ""], original_query="benefits of magnesium")
    assert result == ["benefits of magnesium"]


def test_coerce_findings_payload_lifts_legacy_initial_response():
    parsed = {"initial_response": "Magnesium supports sleep."}
    coerced = _coerce_findings_payload(parsed, fallback_relevance="legacy")
    assert coerced["findings"][0]["claim"] == "Magnesium supports sleep."
    assert coerced["findings"][0]["source_urls"] == []
    assert coerced["findings"][0]["relevance"] == "legacy"


def test_coerce_findings_payload_passes_through_when_findings_present():
    parsed = {"findings": [{"claim": "kept", "source_urls": [], "relevance": "why"}]}
    coerced = _coerce_findings_payload(parsed, fallback_relevance="unused")
    assert coerced == parsed


# ---------------------------------------------------------------------------
# Group A: control-flow / routing invariants (mocked LLMs, no network)
# ---------------------------------------------------------------------------


def test_womens_health_search_skips_when_flag_false():
    fn = _get_node_func("womens_health_search")

    with patch(
        "health_agent.graph.search_trusted_posts",
        side_effect=AssertionError("WH search must not be invoked"),
    ):
        result = fn(
            {
                "messages": [HumanMessage(content="general magnesium question")],
                "is_womens_health": False,
            }
        )

    assert result["womens_health_search_status"] == STATUS_SKIPPED
    assert result["womens_health_search_findings"] == []
    assert result["womens_health_search_response"] == ""


def _base_gate_state(*, trusted_status, base_status, enrich_status):
    return {
        "messages": [HumanMessage(content="benefits of magnesium")],
        "trusted_search_response": "trusted findings",
        "trusted_search_status": trusted_status,
        "base_rag_status": base_status,
        "enrich_rag_status": enrich_status,
        "rag_context": "some retrieved context",
    }


def test_sufficiency_gate_short_circuits_when_trusted_search_errored():
    tracked_judge = _make_tracked_json_model({"sufficient": True, "reason": "should be ignored"})
    fn = _get_node_func("sufficiency_gate", judge=tracked_judge)

    result = fn(
        _base_gate_state(
            trusted_status=STATUS_ERROR,
            base_status=STATUS_SUCCESS,
            enrich_status=STATUS_SUCCESS,
        )
    )

    assert result["sufficient"] is False
    assert result["gate_reason"]
    assert result["trace"][0]["meta"] == {"sufficient": False}
    assert result["trace"][0]["detail"] == {"sufficient": False, "reason": result["gate_reason"]}
    assert _telemetry(result)["meta"] == {"gate_path": "error"}
    assert tracked_judge.invoke.call_count == 0


def test_sufficiency_gate_short_circuits_when_both_rag_branches_errored():
    tracked_judge = _make_tracked_json_model({"sufficient": True, "reason": "should be ignored"})
    fn = _get_node_func("sufficiency_gate", judge=tracked_judge)

    result = fn(
        _base_gate_state(
            trusted_status=STATUS_SUCCESS,
            base_status=STATUS_ERROR,
            enrich_status=STATUS_ERROR,
        )
    )

    assert result["sufficient"] is False
    assert result["gate_reason"]
    assert result["trace"][0]["meta"] == {"sufficient": False}
    assert result["trace"][0]["detail"] == {"sufficient": False, "reason": result["gate_reason"]}
    assert _telemetry(result)["meta"] == {"gate_path": "error"}
    assert tracked_judge.invoke.call_count == 0


def test_sufficiency_gate_does_not_short_circuit_when_only_one_rag_branch_errored():
    # Single RAG branch erroring is not enough; the judge should still be consulted.
    tracked_judge = _make_tracked_json_model({"sufficient": True, "reason": "ok"})
    fn = _get_node_func("sufficiency_gate", judge=tracked_judge)

    result = fn(
        _base_gate_state(
            trusted_status=STATUS_SUCCESS,
            base_status=STATUS_ERROR,
            enrich_status=STATUS_SUCCESS,
        )
    )

    assert tracked_judge.invoke.call_count == 1
    assert result["sufficient"] is True


def test_sufficiency_gate_sufficient_pre_sets_unrestricted_skip_fields():
    judge = _make_json_model({"sufficient": True, "reason": "evidence covers it"})
    fn = _get_node_func("sufficiency_gate", judge=judge)

    result = fn(
        _base_gate_state(
            trusted_status=STATUS_SUCCESS,
            base_status=STATUS_SUCCESS,
            enrich_status=STATUS_SUCCESS,
        )
    )

    assert result["sufficient"] is True
    assert result["unrestricted_search_findings"] == []
    assert result["unrestricted_search_response"] == ""
    assert result["unrestricted_search_status"] == STATUS_SKIPPED


def test_sufficiency_gate_insufficient_does_not_pre_set_skip_fields():
    judge = _make_json_model({"sufficient": False, "reason": "thin evidence"})
    fn = _get_node_func("sufficiency_gate", judge=judge)

    result = fn(
        _base_gate_state(
            trusted_status=STATUS_SUCCESS,
            base_status=STATUS_SUCCESS,
            enrich_status=STATUS_SUCCESS,
        )
    )

    assert result["sufficient"] is False
    assert "unrestricted_search_status" not in result
    assert result["gate_reason"] == "thin evidence"
    assert len(result["trace"]) == 1
    event = result["trace"][0]
    assert event["phase"] == "gate"
    assert event["status"] == "completed"
    # The public trace carries no internal timings or gate paths.
    assert event["meta"] == {"sufficient": False}
    assert event["detail"] == {"sufficient": False, "reason": "thin evidence"}
    assert _telemetry(result)["meta"] == {"gate_path": "judge"}


def test_rag_retrieve_enrich_skips_when_only_original_query():
    fn = _get_node_func("rag_retrieve_enrich")

    with patch("health_agent.graph._run_search_retrieval", return_value=[]) as mock_retrieve:
        result = fn(
            {
                "messages": [HumanMessage(content="benefits of magnesium")],
                "trusted_refined_queries": ["benefits of magnesium"],
            }
        )

    mock_retrieve.assert_not_called()
    assert result["enrich_rag_docs"] == []
    assert result["enrich_rag_status"] == STATUS_EMPTY


def test_rag_merge_status_is_error_when_empty_and_both_branches_errored():
    fn = _get_node_func("rag_merge")

    with patch(
        "health_agent.graph.rerank_documents",
        side_effect=lambda query, docs, settings: [],
    ):
        result = fn(
            {
                "messages": [HumanMessage(content="benefits of magnesium")],
                "base_rag_docs": [],
                "enrich_rag_docs": [],
                "base_rag_status": STATUS_ERROR,
                "enrich_rag_status": STATUS_ERROR,
            }
        )

    assert result["merged_rag_docs"] == []
    assert result["rag_status"] == STATUS_ERROR


# ---------------------------------------------------------------------------
# Group C: end-to-end trajectory (graph.invoke with mocked models + RAG)
# ---------------------------------------------------------------------------


def _patched_rag(trusted_findings=None):
    """Patch RAG + Data Hub boundaries so end-to-end graph invocations stay offline."""
    findings = [_dh_finding()] if trusted_findings is None else trusted_findings
    return (
        patch("health_agent.graph._run_search_retrieval", return_value=[]),
        patch(
            "health_agent.graph.rerank_documents",
            side_effect=lambda query, docs, settings: docs,
        ),
        patch("health_agent.graph.search_trusted_posts", return_value=findings),
    )


def test_graph_runs_womens_health_branch_when_classifier_says_true():
    classifier = _make_json_model({"is_womens_health": True, "search_queries": ["thyroid pregnancy"]})
    # Unrestricted should be skipped because the judge says sufficient — pass a
    # model that would raise if invoked as a strong negative assertion.
    unrestricted_model = _make_search_model(
        error=AssertionError("unrestricted must be skipped when judge=sufficient")
    )
    judge = _make_json_model({"sufficient": True, "reason": "evidence covers it"})
    claude_model = _make_claude_model()
    graph = _build_graph(
        unrestricted=unrestricted_model,
        claude=claude_model,
        judge=judge,
        classifier=classifier,
    )

    patches = _patched_rag()
    with patches[0], patches[1], patches[2]:
        result = graph.invoke(
            {"messages": [HumanMessage(content="Hashimoto's and pregnancy")]}
        )

    assert result["is_womens_health"] is True
    assert result["womens_health_search_status"] == STATUS_SUCCESS
    assert result["unrestricted_search_status"] == STATUS_SKIPPED
    assert result["messages"][-1].content == "final answer"


def test_graph_routes_to_unrestricted_when_judge_says_insufficient():
    classifier = _make_json_model({"is_womens_health": False})
    unrestricted_model = _make_search_model(
        json.dumps({"findings": [_finding(claim="broader X view", source_urls=[])]})
    )
    judge = _make_json_model({"sufficient": False, "reason": "thin"})
    claude_model = _make_claude_model()
    graph = _build_graph(
        unrestricted=unrestricted_model,
        claude=claude_model,
        judge=judge,
        classifier=classifier,
    )

    patches = _patched_rag()
    with patches[0], patches[1], patches[2]:
        result = graph.invoke(
            {"messages": [HumanMessage(content="benefits of magnesium")]}
        )

    assert result["is_womens_health"] is False
    assert result["womens_health_search_status"] == STATUS_SKIPPED
    assert result["unrestricted_search_status"] == STATUS_SUCCESS
    assert result["messages"][-1].content == "final answer"


def test_graph_skips_unrestricted_when_judge_says_sufficient():
    classifier = _make_json_model({"is_womens_health": False})
    # If sufficient, this must never be reached.
    unrestricted_model = _make_search_model(
        error=AssertionError("unrestricted must be skipped when judge=sufficient")
    )
    judge = _make_json_model({"sufficient": True, "reason": "evidence covers it"})
    claude_model = _make_claude_model()
    graph = _build_graph(
        unrestricted=unrestricted_model,
        claude=claude_model,
        judge=judge,
        classifier=classifier,
    )

    patches = _patched_rag()
    with patches[0], patches[1], patches[2]:
        result = graph.invoke(
            {"messages": [HumanMessage(content="benefits of magnesium")]}
        )

    assert result["unrestricted_search_status"] == STATUS_SKIPPED
    assert result["unrestricted_search_findings"] == []
    assert result["messages"][-1].content == "final answer"


def test_graph_trace_resets_each_turn():
    graph = _build_graph(
        judge=_make_json_model({"sufficient": True, "reason": "covered"}),
        claude=_make_claude_model(),
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "t1"}}

    patches = _patched_rag()
    with patches[0], patches[1], patches[2]:
        graph.invoke({"messages": [HumanMessage(content="benefits of magnesium")]}, config)
        second = graph.invoke({"messages": [HumanMessage(content="and zinc?")]}, config)

    phases = [e["phase"] for e in second["trace"]]
    assert phases.count("synthesize") == 1
    assert {"trusted_search", "rag_base", "rag_merge", "gate"} <= set(phases)
    trace = second["messages"][-1].additional_kwargs["research_trace"]
    assert trace["events"] == second["trace"]


def _two_turn_run(classifier, *, follow_up="what dose?"):
    """Ask about magnesium, then a follow-up; return what research saw on each turn."""
    trusted_questions: list[str] = []
    judge = _make_tracked_json_model({"sufficient": True, "reason": "covered"})
    synthesis: dict = {}
    graph = _build_graph(
        judge=judge,
        claude=_make_claude_model(synthesis),
        classifier=classifier,
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "follow-up"}}

    def fake_dh(question, **kwargs):
        trusted_questions.append(question)
        return [_dh_finding()]

    with (
        patch("health_agent.graph.search_trusted_posts", side_effect=fake_dh),
        patch("health_agent.graph._run_search_retrieval", return_value=[]) as retrieve,
        patch(
            "health_agent.graph.rerank_documents",
            side_effect=lambda query, docs, settings: docs,
        ) as rerank,
    ):
        first = graph.invoke({"messages": [HumanMessage(content="magnesium for sleep?")]}, config)
        second = graph.invoke({"messages": [HumanMessage(content=follow_up)]}, config)

    return {
        "first": first,
        "second": second,
        "retrieval_queries": [call.args[0] for call in retrieve.call_args_list],
        "rerank_queries": [call.args[0] for call in rerank.call_args_list],
        "trusted_questions": trusted_questions,
        "judge_input": judge.invoke.call_args.args[0][-1].content,
        "synthesis_input": synthesis["messages"][-1].content[-1]["text"],
    }


def test_follow_up_is_researched_as_a_standalone_question():
    standalone = "What is a safe daily dose of magnesium for sleep?"
    classifier = _make_tracked_json_model(
        {"is_womens_health": False, "standalone_question": standalone}
    )

    run = _two_turn_run(classifier)

    # The first message has no conversation to resolve, so it is researched verbatim.
    assert run["first"]["question"] == "magnesium for sleep?"
    assert run["retrieval_queries"][0] == ["magnesium for sleep?"]

    classifier_input = classifier.invoke.call_args.args[0][-1].content
    assert "User: magnesium for sleep?" in classifier_input
    assert "Assistant: final answer" in classifier_input
    assert classifier_input.endswith("## Latest question\nwhat dose?")

    assert run["second"]["question"] == standalone
    assert [standalone] in run["retrieval_queries"]
    assert run["rerank_queries"][-1] == standalone
    assert run["trusted_questions"][-1] == standalone
    assert f"## User Question\n{standalone}" in run["judge_input"]
    # The answer still responds to the user's own words, with the conversation as context.
    assert "## User Question\nwhat dose?" in run["synthesis_input"]


def test_follow_up_is_researched_as_written_when_the_classifier_fails():
    classifier = _make_json_model(error=RuntimeError("classifier down"))

    run = _two_turn_run(classifier)

    assert run["second"]["question"] == "what dose?"
    assert run["second"]["is_womens_health"] is False
    assert ["what dose?"] in run["retrieval_queries"]
    assert run["trusted_questions"][-1] == "what dose?"


def test_conversation_transcript_keeps_recent_turns_and_trims_long_answers():
    messages = [HumanMessage(content=f"question {i}") for i in range(10)]
    messages.append(AIMessage(content="x" * 5000))

    transcript = _conversation_transcript(messages)

    turns = transcript.split("\n\n")
    assert len(turns) == HISTORY_MESSAGES
    assert turns[0] == "User: question 5"
    assert turns[-1] == "Assistant: " + "x" * HISTORY_MESSAGE_CHARS + " …"


def test_graph_reports_only_this_answers_cited_sources_and_coverage():
    claude = MagicMock()
    claude.invoke.side_effect = [
        AIMessage(content=[{
            "type": "text", "text": "yes",
            "citations": [{"document_index": 0, "cited_text": "the post"}],
        }]),
        AIMessage(content="  "),
    ]
    graph = _build_graph(
        judge=_make_json_model({"sufficient": True, "reason": "covered"}),
        claude=claude,
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "t1"}}
    sample = [_dh_finding(text="post", handle="original", url="https://x.com/original/status/123", x_user_id="451")]
    patches = _patched_rag(trusted_findings=sample)
    with patches[0], patches[1], patches[2]:
        first = graph.invoke({"messages": [HumanMessage(content="question")]}, config)
        second = graph.invoke({"messages": [HumanMessage(content="another")]}, config)
    assert first["synthesis_ok"] is True
    assert first["answer_sources"] == [
        {"title": "Trusted X accounts — @original", "url": "https://x.com/original/status/123",
         "handle": "original", "quotes": ["the post"]}
    ]
    assert first["cited_answer"] == "yes ([@original](https://x.com/original/status/123))"
    assert first["creator_weights"] == [
        {"x_user_id": "451", "handle": "original", "weight_chars": 3}
    ]
    assert second["messages"][-1].content == SYNTHESIS_FALLBACK_TEXT
    assert second["synthesis_ok"] is False
    assert second["answer_sources"] == second["creator_weights"] == []
    assert second["cited_answer"] == ""


def test_sufficiency_gate_fast_passes_on_strong_reranked_evidence():
    tracked_judge = _make_tracked_json_model({"sufficient": False, "reason": "should not run"})
    fn = _get_node_func("sufficiency_gate", judge=tracked_judge)
    strong_docs = [
        Document(
            page_content=f"chunk {i}",
            metadata={"source_path": f"doc_{i}.md", "relevance_score": 0.8 if i < 4 else 0.5},
        )
        for i in range(6)
    ]

    result = fn(
        {
            **_base_gate_state(
                trusted_status=STATUS_SUCCESS,
                base_status=STATUS_SUCCESS,
                enrich_status=STATUS_SUCCESS,
            ),
            "is_womens_health": False,
            "merged_rag_docs": strong_docs,
            "trusted_search_findings": [_finding(claim="c1"), _finding(claim="c2")],
        }
    )

    assert tracked_judge.invoke.call_count == 0
    assert result["sufficient"] is True
    assert result["unrestricted_search_status"] == STATUS_SKIPPED
    assert result["trace"][0]["meta"] == {"sufficient": True}
    assert _telemetry(result)["meta"] == {"gate_path": "fast_pass"}


def _x_only_gate_state(post_scores):
    # A weak archive (as for most in-corpus questions), so only trusted X can carry the gate.
    weak_docs = [
        Document(page_content=f"chunk {i}", metadata={"source_path": f"doc_{i}.md", "relevance_score": 0.45})
        for i in range(2)
    ]
    return {
        **_base_gate_state(
            trusted_status=STATUS_SUCCESS,
            base_status=STATUS_SUCCESS,
            enrich_status=STATUS_SUCCESS,
        ),
        "is_womens_health": False,
        "merged_rag_docs": weak_docs,
        "trusted_search_findings": [
            _dh_finding(text=f"post {i}", url=f"https://x.com/a/status/{i}", score=score)
            for i, score in enumerate(post_scores)
        ],
    }


def test_sufficiency_gate_fast_passes_on_strong_trusted_posts_alone():
    tracked_judge = _make_tracked_json_model({"sufficient": False, "reason": "should not run"})
    fn = _get_node_func("sufficiency_gate", judge=tracked_judge)

    result = fn(_x_only_gate_state([0.9, 0.85, 0.8, 0.75, 0.70, 0.4]))

    assert tracked_judge.invoke.call_count == 0
    assert result["sufficient"] is True
    assert result["unrestricted_search_status"] == STATUS_SKIPPED
    assert _telemetry(result)["meta"] == {"gate_path": "fast_pass"}


def test_sufficiency_gate_judges_when_too_few_trusted_posts_are_strong():
    # The true fallbacks in the frozen baselines had at most one post at >=0.70.
    tracked_judge = _make_tracked_json_model({"sufficient": False, "reason": "off topic"})
    fn = _get_node_func("sufficiency_gate", judge=tracked_judge)

    result = fn(_x_only_gate_state([0.9, 0.85, 0.8, 0.75, 0.69] + [0.6] * 30))

    assert tracked_judge.invoke.call_count == 1
    assert result["sufficient"] is False
    assert _telemetry(result)["meta"] == {"gate_path": "judge"}


def test_sufficiency_gate_does_not_fast_pass_when_womens_health_or_rag_branch_missing():
    strong_docs = [
        Document(
            page_content=f"chunk {i}",
            metadata={"source_path": f"doc_{i}.md", "relevance_score": 0.85},
        )
        for i in range(6)
    ]
    base_strong = {
        **_base_gate_state(
            trusted_status=STATUS_SUCCESS,
            base_status=STATUS_SUCCESS,
            enrich_status=STATUS_SUCCESS,
        ),
        "merged_rag_docs": strong_docs,
        "trusted_search_findings": [_finding(claim="c1"), _finding(claim="c2")],
    }

    # Missing women's-health search findings when is_womens_health=True -> must run judge.
    judge_wh = _make_tracked_json_model({"sufficient": False, "reason": "needs wh"})
    fn_wh = _get_node_func("sufficiency_gate", judge=judge_wh)
    res_wh = fn_wh(
        {
            **base_strong,
            "is_womens_health": True,
            "womens_health_search_status": STATUS_ERROR,
            "womens_health_search_findings": [],
        }
    )
    assert judge_wh.invoke.call_count == 1
    assert res_wh["sufficient"] is False

    # Partial RAG error -> must run judge.
    judge_rag = _make_tracked_json_model({"sufficient": False, "reason": "partial rag error"})
    fn_rag = _get_node_func("sufficiency_gate", judge=judge_rag)
    res_rag = fn_rag(
        {
            **base_strong,
            "is_womens_health": False,
            "enrich_rag_status": STATUS_ERROR,
        }
    )
    assert judge_rag.invoke.call_count == 1
    assert res_rag["sufficient"] is False


def test_synthesis_bounds_history_and_drops_leading_ai_message():
    captured = {}
    fn = _get_node_func("claude_synthesize", claude=_make_claude_model(captured))
    # Odd number of prior messages (extra leading human) so [-8:] starts with an AIMessage.
    history = [HumanMessage(content="orphan")]
    for i in range(6):
        history.append(HumanMessage(content=f"q{i}"))
        history.append(AIMessage(content=f"a{i}"))
    history.append(HumanMessage(content="latest question"))

    fn(_synth_state(messages=history))

    prior = captured["messages"][1:-1]
    assert len(prior) <= 8
    assert prior[0].type == "human"
    assert prior[-1].content == "a5"


def test_conversational_route_skips_research_and_omits_research_trace():
    classifier = _make_json_model({"is_womens_health": False, "route": "conversational"})
    unrestricted_model = _make_search_model(error=AssertionError("unrestricted must not run"))
    judge = _make_tracked_json_model({"sufficient": False, "reason": "must not run"})
    conv_captured = {}
    conv_claude = _make_claude_model(conv_captured)
    synth_claude = MagicMock()
    synth_claude.invoke.side_effect = AssertionError("synthesis model must not run for conversational")

    graph = _build_graph(
        unrestricted=unrestricted_model,
        claude=synth_claude,
        conversational_claude=conv_claude,
        judge=judge,
        classifier=classifier,
    )

    with (
        patch(
            "health_agent.graph.search_trusted_posts",
            side_effect=AssertionError("Data Hub must not run"),
        ),
        patch(
            "health_agent.graph._run_search_retrieval",
            side_effect=AssertionError("RAG must not run"),
        ),
    ):
        result = graph.invoke({"messages": [HumanMessage(content="thanks!")]})

    assert result["route"] == "conversational"
    assert result["trusted_search_status"] == STATUS_SKIPPED
    assert result["rag_status"] == STATUS_SKIPPED
    assert judge.invoke.call_count == 0
    answer = result["messages"][-1]
    assert answer.content == "final answer"
    assert "research_trace" not in answer.additional_kwargs
    assert result["answer_sources"] == []
    assert result["creator_weights"] == []
    assert conv_captured["messages"][-1].content == "thanks!"


def test_research_only_runs_ignore_a_conversational_route():
    classifier = _make_json_model({"is_womens_health": False, "route": "conversational"})
    conv_claude = MagicMock()
    conv_claude.invoke.side_effect = AssertionError("agent runs must not get a conversational reply")
    synth_claude = MagicMock()
    synth_claude.invoke.return_value = AIMessage(
        content=[{"type": "text", "text": "researched", "citations": [{"document_index": 0}]}]
    )
    graph = _build_graph(
        judge=_make_json_model({"sufficient": True, "reason": "covered"}),
        claude=synth_claude,
        conversational_claude=conv_claude,
        classifier=classifier,
    )
    patches = _patched_rag()
    with patches[0], patches[1], patches[2]:
        result = graph.invoke(
            {"messages": [HumanMessage(content="thanks!")], "research_only": True}
        )

    assert result["route"] == "research"
    assert result["trusted_search_status"] != STATUS_SKIPPED
    assert "research_trace" in result["messages"][-1].additional_kwargs
    assert synth_claude.invoke.call_count == 1


def test_conversational_followup_after_research_clears_trace_and_sources():
    classifier = _make_json_model(
        {"is_womens_health": False, "route": "research"},
        {"is_womens_health": False, "route": "conversational"},
    )
    synth_claude = MagicMock()
    synth_claude.invoke.return_value = AIMessage(
        content=[{"type": "text", "text": "detailed answer", "citations": [{"document_index": 0}]}]
    )
    conv_captured = {}
    conv_claude = _make_claude_model(conv_captured)

    graph = _build_graph(
        judge=_make_json_model({"sufficient": True, "reason": "covered"}),
        claude=synth_claude,
        conversational_claude=conv_claude,
        classifier=classifier,
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "conv-followup"}}
    patches = _patched_rag()
    with patches[0], patches[1], patches[2]:
        first = graph.invoke({"messages": [HumanMessage(content="magnesium for sleep?")]}, config)
        second = graph.invoke(
            {"messages": [HumanMessage(content="turn that into a checklist")]}, config
        )

    assert "research_trace" in first["messages"][-1].additional_kwargs
    assert "research_trace" not in second["messages"][-1].additional_kwargs
    assert second["answer_sources"] == []
    assert second["creator_weights"] == []
    assert conv_captured["messages"][-2].content == "detailed answer"


def test_structured_output_schemas_require_all_fields_in_anthropic_json_schema():
    from anthropic import transform_schema

    classifier_schema = transform_schema(QuestionAnalysis)
    assert set(classifier_schema["required"]) == {
        "standalone_question",
        "is_womens_health",
        "route",
        "search_queries",
        "target_handles",
    }
    assert classifier_schema["additionalProperties"] is False

    judge_schema = transform_schema(SufficiencyVerdict)
    assert set(judge_schema["required"]) == {"sufficient", "reason"}
    assert judge_schema["additionalProperties"] is False


def test_judge_parsing_error_meters_usage_and_fails_safe():
    usage = {"input_tokens": 12, "output_tokens": 4, "total_tokens": 16}
    judge = _make_json_model(parsing_error=ValueError("truncated"), usage_metadata=usage)
    fn = _get_node_func("sufficiency_gate", judge=judge)

    result = fn(
        _base_gate_state(
            trusted_status=STATUS_SUCCESS,
            base_status=STATUS_SUCCESS,
            enrich_status=STATUS_SUCCESS,
        )
    )

    assert result["sufficient"] is False
    assert result["gate_reason"] == ""
    assert result["usage_records"] == [
        {
            "node": "sufficiency_gate",
            "provider": "anthropic",
            "model": "claude-sonnet-5",
            "usage": usage,
        }
    ]


def test_classifier_parsing_error_meters_usage_and_falls_back_to_research():
    usage = {"input_tokens": 15, "output_tokens": 5, "total_tokens": 20}
    classifier = _make_json_model(parsing_error=ValueError("truncated"), usage_metadata=usage)
    fn = _get_node_func("classify_womens_health", classifier=classifier)

    result = fn({"messages": [HumanMessage(content="magnesium for sleep?")]})

    assert result["route"] == "research"
    assert result["is_womens_health"] is False
    assert result["question"] == "magnesium for sleep?"
    assert result["usage_records"].value == [
        {
            "node": "classify_womens_health",
            "provider": "anthropic",
            "model": "claude-haiku-5-5",
            "usage": usage,
        }
    ]


def test_judge_outage_is_its_own_gate_path():
    judge = _make_json_model(error=RuntimeError("judge down"))
    fn = _get_node_func("sufficiency_gate", judge=judge)

    result = fn(
        _base_gate_state(
            trusted_status=STATUS_SUCCESS,
            base_status=STATUS_SUCCESS,
            enrich_status=STATUS_SUCCESS,
        )
    )

    # Fails safe to the broader search, but never reads as an insufficient verdict.
    assert result["sufficient"] is False
    assert _telemetry(result)["meta"] == {"gate_path": "judge_error"}
    assert _telemetry(result)["status"] == "ok"


def test_search_nodes_record_skipped_and_error_status_in_telemetry_only():
    trusted_fn = _get_node_func("trusted_search")
    wh_fn = _get_node_func("womens_health_search")
    enrich_fn = _get_node_func("rag_retrieve_enrich")
    with patch("health_agent.graph.search_trusted_posts", side_effect=TimeoutError("dh")):
        trusted = trusted_fn(
            {"messages": [HumanMessage(content="magnesium")], "trusted_refined_queries": ["m"]}
        )
    skipped = wh_fn({"messages": [HumanMessage(content="magnesium")], "is_womens_health": False})
    enrich = enrich_fn(
        {"messages": [HumanMessage(content="magnesium")], "trusted_refined_queries": ["magnesium"]}
    )

    assert _telemetry(trusted)["status"] == STATUS_ERROR
    assert trusted["trace"][0]["meta"] == {"status": STATUS_ERROR}
    assert _telemetry(skipped)["status"] == STATUS_SKIPPED
    assert _telemetry(enrich)["status"] == STATUS_SKIPPED
    for result in (trusted, skipped, enrich):
        entry = _telemetry(result)
        assert isinstance(entry["duration_ms"], int) and entry["duration_ms"] >= 0


def test_classifier_and_judge_are_tagged_nostream():
    classifier = _make_json_model({"is_womens_health": False})
    judge = _make_json_model({"sufficient": True, "reason": "ok"})
    _build_graph(classifier=classifier, judge=judge)

    for model in (classifier, judge):
        model.with_config.assert_called_once_with({"tags": ["nostream"]})


def test_full_graph_run_keeps_telemetry_out_of_the_public_trace():
    graph = _build_graph(
        judge=_make_json_model({"sufficient": True, "reason": "covered"}),
        claude=_make_claude_model(),
    )
    patches = _patched_rag()
    with (
        patches[0], patches[1], patches[2],
        patch("health_agent.graph.embed_queries_cached", side_effect=lambda *a: time.sleep(0.002)),
    ):
        result = graph.invoke(
            {"messages": [HumanMessage(content="magnesium for sleep?")], "research_only": True}
        )

    events = result["messages"][-1].additional_kwargs["research_trace"]["events"]
    assert {e["phase"] for e in events} == {
        "trusted_search", "womens_health_search", "rag_base", "rag_enrich", "rag_merge",
        "gate", "synthesize",
    }
    assert result["trace"] == events
    for event in events:
        assert "duration_ms" not in event["meta"] and "path" not in event["meta"]
        assert "path" not in (event.get("detail") or {})

    telemetry = {entry["node"]: entry for entry in result["node_telemetry"]}
    assert set(telemetry) == {
        "classify_womens_health", "trusted_search", "womens_health_search",
        "rag_retrieve_base", "rag_retrieve_enrich", "rag_merge", "sufficiency_gate",
        "claude_synthesize",
    }
    assert all(isinstance(e["duration_ms"], int) for e in telemetry.values())
    assert telemetry["classify_womens_health"]["timings"]["embed_prewarm_ms"] >= 2
    assert telemetry["womens_health_search"]["status"] == STATUS_SKIPPED
    assert telemetry["sufficiency_gate"]["meta"] == {"gate_path": "judge"}


def test_each_turn_resets_trace_and_node_telemetry():
    graph = _build_graph(
        judge=_make_json_model({"sufficient": True, "reason": "covered"}),
        claude=_make_claude_model(),
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "t1"}}
    patches = _patched_rag()
    with patches[0], patches[1], patches[2]:
        graph.invoke({"messages": [HumanMessage(content="magnesium?")]}, config)
        second = graph.invoke({"messages": [HumanMessage(content="and zinc?")]}, config)

    nodes = [entry["node"] for entry in second["node_telemetry"]]
    assert nodes.count("classify_womens_health") == 1
    assert nodes.count("claude_synthesize") == 1
    assert [e["phase"] for e in second["trace"]].count("synthesize") == 1


def test_rag_merge_timeout_sets_error_status_and_empty_docs():
    import voyageai.error

    fn = _get_node_func("rag_merge")
    doc = Document(page_content="magnesium sleep chunk", metadata={"source_path": "a.md"})

    with patch(
        "health_agent.graph.rerank_documents",
        side_effect=voyageai.error.Timeout("Request timed out"),
    ):
        result = fn(
            {
                "messages": [HumanMessage(content="benefits of magnesium")],
                "question": "benefits of magnesium",
                "base_rag_docs": [doc],
                "enrich_rag_docs": [],
                "base_rag_status": STATUS_SUCCESS,
                "enrich_rag_status": STATUS_EMPTY,
            }
        )

    assert result["merged_rag_docs"] == []
    assert result["rag_status"] == STATUS_ERROR
    assert result["rag_context"] == "No relevant documents found."
    assert _telemetry(result)["status"] == STATUS_ERROR


def test_sufficiency_gate_short_circuits_when_rag_merge_errored():
    # Even when base and enrich succeeded, a rag_merge failure (e.g. Voyage rerank timeout)
    # leaves merged_rag_docs empty with rag_status == STATUS_ERROR and must route to fallback.
    tracked_judge = _make_tracked_json_model({"sufficient": True, "reason": "should be ignored"})
    fn = _get_node_func("sufficiency_gate", judge=tracked_judge)

    result = fn(
        {
            **_base_gate_state(
                trusted_status=STATUS_SUCCESS,
                base_status=STATUS_SUCCESS,
                enrich_status=STATUS_SUCCESS,
            ),
            "rag_status": STATUS_ERROR,
            "merged_rag_docs": [],
        }
    )

    assert result["sufficient"] is False
    assert result["gate_reason"]
    assert _telemetry(result)["meta"] == {"gate_path": "error"}
    assert tracked_judge.invoke.call_count == 0


def test_graph_degrades_gracefully_on_rag_merge_and_grok_timeouts():
    import httpx
    import voyageai.error

    tracked_judge = _make_tracked_json_model({"sufficient": True, "reason": "should be skipped"})
    unrestricted = _make_search_model(error=httpx.ReadTimeout("grok timed out"))
    captured = {}
    graph = _build_graph(
        judge=tracked_judge,
        unrestricted=unrestricted,
        claude=_make_claude_model(captured),
    )
    doc = Document(page_content="archive chunk", metadata={"source_path": "a.md"})
    with (
        patch("health_agent.graph._run_search_retrieval", return_value=[doc]),
        patch("health_agent.graph.rerank_documents", side_effect=voyageai.error.Timeout("rerank timeout")),
        patch("health_agent.graph.search_trusted_posts", return_value=[_dh_finding()]),
    ):
        result = graph.invoke({"messages": [HumanMessage(content="magnesium for sleep?")]})

    assert result["base_rag_status"] == STATUS_SUCCESS
    assert result["rag_status"] == STATUS_ERROR
    assert result["merged_rag_docs"] == []
    assert result["sufficient"] is False
    assert tracked_judge.invoke.call_count == 0
    assert result["unrestricted_search_status"] == STATUS_ERROR
    assert result["synthesis_ok"] is True
    assert result["messages"][-1].content == "final answer"
    telemetry = {entry["node"]: entry for entry in result["node_telemetry"]}
    assert telemetry["rag_merge"]["status"] == STATUS_ERROR
    assert telemetry["sufficiency_gate"]["meta"] == {"gate_path": "error"}
    assert telemetry["unrestricted_grok_search"]["status"] == STATUS_ERROR


def test_classifier_and_judge_timeouts_degrade_gracefully():
    import httpx

    classifier = _make_json_model(error=httpx.ReadTimeout("classifier timeout"))
    judge = _make_json_model(error=httpx.ReadTimeout("judge timeout"))
    unrestricted = _make_search_model(
        content=json.dumps(
            {"findings": [{"claim": "broad finding", "source_urls": [], "relevance": "direct"}]}
        )
    )
    graph = _build_graph(
        classifier=classifier,
        judge=judge,
        unrestricted=unrestricted,
        claude=_make_claude_model(),
    )
    patches = _patched_rag()
    with patches[0], patches[1], patches[2]:
        result = graph.invoke({"messages": [HumanMessage(content="magnesium for sleep?")]})

    assert result["question"] == "magnesium for sleep?"
    assert result["sufficient"] is False
    assert result["unrestricted_search_status"] == STATUS_SUCCESS
    assert result["synthesis_ok"] is True
    telemetry = {entry["node"]: entry for entry in result["node_telemetry"]}
    assert telemetry["classify_womens_health"]["status"] == STATUS_ERROR
    assert telemetry["sufficiency_gate"]["meta"] == {"gate_path": "judge_error"}
