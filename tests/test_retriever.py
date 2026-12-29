from unittest.mock import patch

from langchain_core.documents import Document

from health_agent import models
from health_agent.config import Settings
from health_agent.rag import retriever
from health_agent.rag.retriever import reciprocal_rank_fusion, retrieve_documents


def _doc(content: str, source: str, retrieval: dict | None = None) -> Document:
    metadata = {"source": source, "source_path": source}
    if retrieval is not None:
        metadata["retrieval"] = retrieval
    return Document(page_content=content, metadata=metadata)


def test_reciprocal_rank_fusion_merges_duplicate_metadata():
    vector_doc = _doc(
        "same chunk",
        "a.md",
        {"queries": ["magnesium"], "vector_rank": 1, "vector_distance": 0.12},
    )
    keyword_doc = _doc(
        "same chunk",
        "a.md",
        {"queries": ["magnesium sleep"], "keyword_rank": 1, "keyword_score": 0.9},
    )

    fused = reciprocal_rank_fusion([[vector_doc], [keyword_doc]], [0.6, 0.4], k=60)

    assert len(fused) == 1
    retrieval = fused[0].metadata["retrieval"]
    assert retrieval["queries"] == ["magnesium", "magnesium sleep"]
    assert retrieval["vector_rank"] == 1
    assert retrieval["vector_distance"] == 0.12
    assert retrieval["keyword_rank"] == 1
    assert retrieval["keyword_score"] == 0.9
    assert retrieval["rrf_score"] == (0.6 / 61) + (0.4 / 61)


def test_hybrid_v2_retrieves_wide_candidates_before_fusion():
    settings = Settings(
        retrieval_strategy="hybrid_v2",
        retrieval_fetch_k=80,
        keyword_fetch_k=70,
    )
    vector_doc = _doc("vector", "vector.md")
    keyword_doc = _doc("keyword", "keyword.md")

    with (
        patch(
            "health_agent.rag.retriever._query_vector_candidate_chunks",
            return_value=[vector_doc],
        ) as vector_search,
        patch(
            "health_agent.rag.retriever.query_keyword_chunks",
            return_value=[keyword_doc],
        ) as keyword_search,
    ):
        docs = retrieve_documents(["magnesium"], settings)

    assert [doc.page_content for doc in docs] == ["vector", "keyword"]
    assert vector_search.call_args.kwargs["limit"] == 80
    assert keyword_search.call_args.kwargs["limit"] == 70


def test_legacy_strategy_uses_existing_vector_mmr_path():
    settings = Settings(retrieval_strategy="legacy")
    vector_doc = _doc("vector", "vector.md")
    keyword_doc = _doc("keyword", "keyword.md")

    with (
        patch(
            "health_agent.rag.retriever.query_vector_chunks",
            return_value=[vector_doc],
        ) as vector_search,
        patch(
            "health_agent.rag.retriever.query_keyword_chunks",
            return_value=[keyword_doc],
        ),
    ):
        retrieve_documents(["magnesium"], settings)

    vector_search.assert_called_once()


def test_retrieve_documents_normalizes_duplicate_queries():
    settings = Settings(retrieval_strategy="hybrid_v2")

    with (
        patch(
            "health_agent.rag.retriever._query_vector_candidate_chunks",
            return_value=[],
        ) as vector_search,
        patch(
            "health_agent.rag.retriever.query_keyword_chunks",
            return_value=[],
        ),
    ):
        retrieve_documents([" magnesium ", "Magnesium", ""], settings)

    vector_search.assert_called_once()


def test_queries_and_rerank_share_one_voyage_client_without_tokenizing():
    settings = Settings(voyage_api_key="test-key", embedding_model="voyage-4-large")
    models.voyage_client.cache_clear()
    try:
        with patch("health_agent.models.voyageai.Client") as client_cls:
            client = client_cls.return_value
            client.embed.return_value.embeddings = [[0.1, 0.2]]
            client.rerank.return_value.results = []

            assert retriever._embed_query("magnesium and sleep", settings) == [0.1, 0.2]
            retriever._embed_query("magnesium and stress", settings)
            retriever.rerank_documents("magnesium", [_doc("text", "a.md")], settings)

        client_cls.assert_called_once_with(
            api_key="test-key",
            timeout=models.VOYAGE_TIMEOUT_SECONDS,
            max_retries=models.VOYAGE_MAX_RETRIES,
        )
        client.embed.assert_called_with(
            ["magnesium and stress"],
            model="voyage-4-large",
            input_type="query",
            output_dimension=1024,
        )
        client.tokenize.assert_not_called()
    finally:
        models.voyage_client.cache_clear()


def test_hybrid_v2_batches_multi_query_embeddings_and_passes_vectors():
    settings = Settings(
        retrieval_strategy="hybrid_v2",
        database_url="postgresql://example/db",
        voyage_api_key="test-key",
    )
    with (
        patch(
            "health_agent.rag.retriever._embed_queries",
            return_value=[[0.1, 0.2], [0.3, 0.4]],
        ) as batch_embed,
        patch(
            "health_agent.rag.retriever._query_vector_candidate_chunks",
            return_value=[_doc("v", "v.md")],
        ) as vector_search,
        patch(
            "health_agent.rag.retriever.query_keyword_chunks",
            return_value=[_doc("k", "k.md")],
        ),
    ):
        retrieve_documents(["magnesium sleep", "magnesium gaba"], settings)

    batch_embed.assert_called_once_with(["magnesium sleep", "magnesium gaba"], settings)
    passed_embeddings = [call.kwargs["query_embedding"] for call in vector_search.call_args_list]
    assert sorted(passed_embeddings) == [[0.1, 0.2], [0.3, 0.4]]


def test_rerank_caps_candidates_and_packs_by_source_diversity():
    from types import SimpleNamespace

    settings = Settings(
        voyage_api_key="test-key",
        reranker_top_k=3,
        reranker_max_candidates=5,
        reranker_max_per_source=1,
        reranker_score_threshold=0.3,
    )
    docs = [
        _doc("a1", "a.md"),
        _doc("a2", "a.md"),
        _doc("b1", "b.md"),
        _doc("c1", "c.md"),
        _doc("d1", "d.md"),
        _doc("dropped_candidate", "e.md"),
    ]
    fake_client = SimpleNamespace(
        rerank=lambda query, documents, model, top_k: SimpleNamespace(
            total_tokens=42,
            results=[
                SimpleNamespace(index=0, relevance_score=0.95),
                SimpleNamespace(index=1, relevance_score=0.90),
                SimpleNamespace(index=2, relevance_score=0.85),
                SimpleNamespace(index=3, relevance_score=0.80),
            ],
        )
    )
    with patch("health_agent.rag.retriever.voyage_client", return_value=fake_client):
        reranked = retriever.rerank_documents("magnesium", docs, settings)

    assert [d.page_content for d in reranked] == ["a1", "b1", "c1"]


def test_rerank_scores_chunks_under_their_title_and_author():
    settings = Settings(reranker_max_per_source=0)
    labeled = Document(
        page_content="Magnesium calms the nerves.",
        metadata={"source": "grimhood_minerals.md", "title": "Minerals", "author": "Grimhood"},
    )
    unlabeled = _doc("Zinc supports immunity.", "zinc.md")
    with patch("health_agent.rag.retriever.voyage_client") as voyage_client:
        rerank = voyage_client.return_value.rerank
        rerank.return_value.results = []
        retriever.rerank_documents("What does Grimhood say?", [labeled, unlabeled], settings)

    assert rerank.call_args.kwargs["documents"] == [
        "Minerals — Grimhood\n\nMagnesium calms the nerves.",
        "Zinc supports immunity.",
    ]
    # The label is only for scoring: synthesis still quotes the bare chunk.
    assert labeled.page_content == "Magnesium calms the nerves."


def test_legacy_batches_multi_query_embeddings_and_passes_vectors():
    settings = Settings(
        retrieval_strategy="legacy",
        database_url="postgresql://example/db",
        voyage_api_key="test-key",
    )
    with (
        patch(
            "health_agent.rag.retriever._embed_queries",
            return_value=[[0.1, 0.2], [0.3, 0.4]],
        ) as batch_embed,
        patch(
            "health_agent.rag.retriever.query_vector_chunks",
            return_value=[_doc("v", "v.md")],
        ) as vector_search,
        patch(
            "health_agent.rag.retriever.query_keyword_chunks",
            return_value=[_doc("k", "k.md")],
        ),
    ):
        retrieve_documents(["magnesium sleep", "magnesium gaba"], settings)

    batch_embed.assert_called_once_with(["magnesium sleep", "magnesium gaba"], settings)
    passed_embeddings = [call.kwargs["query_embedding"] for call in vector_search.call_args_list]
    assert sorted(passed_embeddings) == [[0.1, 0.2], [0.3, 0.4]]


def test_query_vector_rows_uses_single_order_by_and_sets_hnsw_ef_search():
    from unittest.mock import MagicMock

    executed = []
    fake_session = MagicMock()

    def _execute(stmt):
        executed.append(stmt)
        res = MagicMock()
        res.all.return_value = []
        return res

    fake_session.execute.side_effect = _execute
    fake_session.__enter__.return_value = fake_session
    fake_session.__exit__.return_value = False

    settings = Settings(
        database_url="postgresql://example/db",
        voyage_api_key="test-key",
        hnsw_ef_search=100,
    )
    with patch(
        "health_agent.rag.retriever.get_session_factory",
        return_value=lambda: fake_session,
    ):
        retriever._query_vector_rows(
            "magnesium",
            settings,
            limit=80,
            include_embedding=False,
            query_embedding=[0.0] * 1024,
        )

    assert len(executed) == 3
    assert str(executed[0]) == "SET LOCAL hnsw.ef_search = 160"
    assert str(executed[1]) == "SET LOCAL random_page_cost = 1.1"
    compiled = str(executed[2])
    assert "ORDER BY distance ASC" in compiled
    assert "chunk_index ASC" not in compiled


def test_mmr_picks_most_relevant_then_diversifies():
    query = [1.0, 0.0]
    candidates = [
        [0.8, 0.6],       # best match (sim=0.8)
        [0.79, 0.61],     # near-duplicate of 0 (sim=0.79, sim_to_0≈1.0)
        [0.75, -0.66],    # slightly lower query sim (0.75) but diverse from 0 (sim_to_0≈0.2)
        [0.0, 0.0],       # zero vector
    ]
    selected = retriever._maximal_marginal_relevance(query, candidates, lambda_mult=0.7, k=3)
    assert selected[:2] == [0, 2]
    assert len(selected) == 3
