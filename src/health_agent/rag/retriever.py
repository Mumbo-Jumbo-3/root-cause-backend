import copy
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from threading import Lock

import numpy as np
from langchain_core.documents import Document
from sqlalchemy import func, select, text
from sqlalchemy.orm import defer

from health_agent.config import Settings
from health_agent.db import AgentResourceChunk, get_session_factory
from health_agent.db.models import EMBEDDING_DIMENSIONS
from health_agent.metering import record_usage
from health_agent.models import voyage_client


# Small bounded cache so query embeddings computed once in the classifier are reused across
# parallel archive RAG and Data Hub branches without storing 1024-dim vectors in checkpoints.
_EMBED_CACHE_MAX = 256
_embed_cache: OrderedDict[tuple[str, str, str], list[float]] = OrderedDict()
_embed_cache_lock = Lock()


def clear_embedding_cache() -> None:
    with _embed_cache_lock:
        _embed_cache.clear()


def _embed_queries(queries: list[str], settings: Settings) -> list[list[float]]:
    # Same request VoyageAIEmbeddings makes, batched into one call and without loading a tokenizer.
    result = voyage_client(settings.voyage_api_key).embed(
        queries,
        model=settings.embedding_model,
        input_type="query",
        output_dimension=EMBEDDING_DIMENSIONS,
    )
    record_usage("voyage", settings.embedding_model, {"total_tokens": result.total_tokens})
    return result.embeddings


def embed_queries_cached(queries: list[str], settings: Settings) -> list[list[float]]:
    """Return query embeddings, fetching only uncached queries in one batched Voyage call."""
    if not queries:
        return []
    results: list[list[float] | None] = [None] * len(queries)
    missing: list[tuple[int, str, tuple[str, str, str]]] = []
    with _embed_cache_lock:
        for idx, query in enumerate(queries):
            key = (settings.voyage_api_key, settings.embedding_model, query)
            cached = _embed_cache.get(key)
            if cached is not None:
                _embed_cache.move_to_end(key)
                results[idx] = cached
            else:
                missing.append((idx, query, key))

    if missing:
        fetched = _embed_queries([q for _, q, _ in missing], settings)
        with _embed_cache_lock:
            for (idx, _, key), vector in zip(missing, fetched):
                _embed_cache[key] = vector
                _embed_cache.move_to_end(key)
                while len(_embed_cache) > _EMBED_CACHE_MAX:
                    _embed_cache.popitem(last=False)
                results[idx] = vector

    return [vec for vec in results if vec is not None]


def _embed_query(query: str, settings: Settings) -> list[float]:
    return embed_queries_cached([query], settings)[0]


def _chunk_to_document(chunk: AgentResourceChunk) -> Document:
    metadata = {
        "source": chunk.source,
        "source_path": chunk.source_path,
        "chunk_index": chunk.chunk_index,
        "content_hash": chunk.content_hash,
        "title": chunk.title,
        "author": chunk.author,
        "header_path": chunk.header_path,
    }
    for key in ("h1", "h2", "h3"):
        value = getattr(chunk, key)
        if value:
            metadata[key] = value
    return Document(page_content=chunk.content, metadata=metadata)


def chunk_to_document(chunk: AgentResourceChunk) -> Document:
    return _chunk_to_document(chunk)


def labeled_text(doc: Document) -> str:
    """What embedding and reranking score: the chunk under its work and author.

    Most archive text never names its author, so without the label a question like
    "What does Grimhood say about magnesium?" can't favor Grimhood's work.
    """
    label = " — ".join(part for part in (doc.metadata.get("title"), doc.metadata.get("author")) if part)
    return f"{label}\n\n{doc.page_content}" if label else doc.page_content


def _content_id(doc: Document) -> str:
    source = doc.metadata.get("source_path") or doc.metadata.get("source") or ""
    return f"{source}:{doc.page_content}"


def _copy_document(doc: Document) -> Document:
    return Document(page_content=doc.page_content, metadata=copy.deepcopy(doc.metadata))


def _ensure_retrieval_metadata(doc: Document) -> dict:
    retrieval = doc.metadata.get("retrieval")
    if not isinstance(retrieval, dict):
        retrieval = {}
    queries = retrieval.get("queries")
    if not isinstance(queries, list):
        retrieval["queries"] = []
    doc.metadata["retrieval"] = retrieval
    return retrieval


def _add_retrieval_signal(
    doc: Document,
    *,
    query: str,
    channel: str,
    rank: int,
    score: float | None = None,
    distance: float | None = None,
) -> None:
    retrieval = _ensure_retrieval_metadata(doc)
    if query not in retrieval["queries"]:
        retrieval["queries"].append(query)

    if channel == "vector":
        existing_rank = retrieval.get("vector_rank")
        if existing_rank is None or rank < existing_rank:
            retrieval["vector_rank"] = rank
        if distance is not None:
            existing_distance = retrieval.get("vector_distance")
            if existing_distance is None or distance < existing_distance:
                retrieval["vector_distance"] = distance
        return

    if channel == "keyword":
        existing_rank = retrieval.get("keyword_rank")
        if existing_rank is None or rank < existing_rank:
            retrieval["keyword_rank"] = rank
        if score is not None:
            existing_score = retrieval.get("keyword_score")
            if existing_score is None or score > existing_score:
                retrieval["keyword_score"] = score


def _merge_retrieval_metadata(target: Document, incoming: Document) -> None:
    target_retrieval = _ensure_retrieval_metadata(target)
    incoming_retrieval = incoming.metadata.get("retrieval")
    if not isinstance(incoming_retrieval, dict):
        return

    for query in incoming_retrieval.get("queries", []):
        if query not in target_retrieval["queries"]:
            target_retrieval["queries"].append(query)

    for key in ("vector_rank", "keyword_rank"):
        incoming_value = incoming_retrieval.get(key)
        if incoming_value is None:
            continue
        existing_value = target_retrieval.get(key)
        if existing_value is None or incoming_value < existing_value:
            target_retrieval[key] = incoming_value

    incoming_distance = incoming_retrieval.get("vector_distance")
    if incoming_distance is not None:
        existing_distance = target_retrieval.get("vector_distance")
        if existing_distance is None or incoming_distance < existing_distance:
            target_retrieval["vector_distance"] = incoming_distance

    incoming_score = incoming_retrieval.get("keyword_score")
    if incoming_score is not None:
        existing_score = target_retrieval.get("keyword_score")
        if existing_score is None or incoming_score > existing_score:
            target_retrieval["keyword_score"] = incoming_score


def reciprocal_rank_fusion(
    result_lists: list[list[Document]],
    weights: list[float],
    k: int = 60,
) -> list[Document]:
    """Fuse ranked lists and carry retrieval provenance into metadata."""
    doc_scores: dict[str, tuple[float, Document]] = {}
    for results, weight in zip(result_lists, weights):
        for rank, doc in enumerate(results, start=1):
            doc_id = _content_id(doc)
            score = weight / (k + rank)
            if doc_id in doc_scores:
                existing_score, existing_doc = doc_scores[doc_id]
                _merge_retrieval_metadata(existing_doc, doc)
                doc_scores[doc_id] = (existing_score + score, existing_doc)
            else:
                doc_scores[doc_id] = (score, _copy_document(doc))

    sorted_docs = sorted(doc_scores.values(), key=lambda x: x[0], reverse=True)
    fused_docs = [doc for _, doc in sorted_docs]
    for score, doc in sorted_docs:
        _ensure_retrieval_metadata(doc)["rrf_score"] = score
    return fused_docs


def _maximal_marginal_relevance(
    query_embedding: list[float],
    candidate_embeddings: list[list[float]],
    lambda_mult: float,
    k: int,
) -> list[int]:
    if not candidate_embeddings or k <= 0:
        return []

    query_vec = np.asarray(query_embedding, dtype=np.float32)
    cand_mat = np.asarray(candidate_embeddings, dtype=np.float32)
    query_norm = float(np.linalg.norm(query_vec))
    cand_norms = np.linalg.norm(cand_mat, axis=1)

    if query_norm == 0.0:
        query_sims = np.zeros(len(candidate_embeddings), dtype=np.float32)
    else:
        safe_norms = np.where(cand_norms == 0.0, 1.0, cand_norms)
        query_sims = np.where(
            cand_norms == 0.0,
            0.0,
            (cand_mat @ query_vec) / (safe_norms * query_norm),
        )

    # Pre-normalize candidates once for O(1) dot-product similarity updates.
    normed = np.zeros_like(cand_mat)
    nonzero = cand_norms > 0.0
    normed[nonzero] = cand_mat[nonzero] / cand_norms[nonzero, None]

    target = min(k, len(candidate_embeddings))
    first = int(np.argmax(query_sims))
    selected = [first]
    selected_mask = np.zeros(len(candidate_embeddings), dtype=bool)
    selected_mask[first] = True
    max_sim_to_selected = normed @ normed[first]

    while len(selected) < target:
        scores = lambda_mult * query_sims - (1.0 - lambda_mult) * max_sim_to_selected
        scores = np.where(selected_mask, -np.inf, scores)
        best_index = int(np.argmax(scores))
        if not np.isfinite(scores[best_index]):
            break
        selected.append(best_index)
        selected_mask[best_index] = True
        if len(selected) < target:
            max_sim_to_selected = np.maximum(max_sim_to_selected, normed @ normed[best_index])

    return selected


def _query_vector_rows(
    query: str,
    settings: Settings,
    limit: int,
    *,
    include_embedding: bool = True,
    query_embedding: list[float] | None = None,
):
    if not settings.database_url.strip():
        raise RuntimeError("DATABASE_URL must be set for vector retrieval.")

    if query_embedding is None:
        query_embedding = _embed_query(query, settings)
    distance = AgentResourceChunk.embedding.cosine_distance(query_embedding).label("distance")
    # Single-column ORDER BY lets Postgres use the HNSW index scan; a secondary tiebreaker
    # forces a sort/seq-scan fallback.
    stmt = (
        select(AgentResourceChunk, distance)
        .order_by(distance.asc())
        .limit(limit)
    )
    if not include_embedding:
        stmt = stmt.options(defer(AgentResourceChunk.embedding))
    # Ensure HNSW explores enough candidates for `limit` (pgvector defaults ef_search to 40)
    # and tell Postgres's planner we're on SSD/RAM (Neon defaults random_page_cost to 4).
    ef_search = max(int(settings.hnsw_ef_search), int(limit) * 2)
    session_factory = get_session_factory(settings)
    with session_factory() as session:
        session.execute(text(f"SET LOCAL hnsw.ef_search = {ef_search}"))
        session.execute(text("SET LOCAL random_page_cost = 1.1"))
        rows = session.execute(stmt).all()

    return query_embedding, rows


def _query_vector_candidate_chunks(
    query: str,
    settings: Settings,
    *,
    limit: int,
    query_embedding: list[float] | None = None,
) -> list[Document]:
    _, rows = _query_vector_rows(
        query,
        settings,
        limit,
        include_embedding=False,
        query_embedding=query_embedding,
    )
    docs: list[Document] = []
    for rank, (chunk, distance) in enumerate(rows, start=1):
        doc = _chunk_to_document(chunk)
        _add_retrieval_signal(
            doc,
            query=query,
            channel="vector",
            rank=rank,
            distance=float(distance),
        )
        docs.append(doc)
    return docs


def query_vector_candidate_chunks(
    query: str,
    settings: Settings,
    *,
    limit: int,
) -> list[Document]:
    return _query_vector_candidate_chunks(query, settings, limit=limit)


def query_vector_chunks(
    query: str,
    settings: Settings,
    *,
    query_embedding: list[float] | None = None,
) -> list[Document]:
    query_embedding, rows = _query_vector_rows(
        query,
        settings,
        settings.retrieval_fetch_k,
        query_embedding=query_embedding,
    )
    if not rows:
        return []

    candidate_chunks = [row[0] for row in rows]
    candidate_embeddings = [chunk.embedding for chunk in candidate_chunks]
    selected_indices = _maximal_marginal_relevance(
        query_embedding=query_embedding,
        candidate_embeddings=candidate_embeddings,
        lambda_mult=0.7,
        k=settings.retrieval_k,
    )
    docs: list[Document] = []
    for index in selected_indices:
        chunk = candidate_chunks[index]
        doc = _chunk_to_document(chunk)
        _add_retrieval_signal(
            doc,
            query=query,
            channel="vector",
            rank=index + 1,
            distance=float(rows[index][1]),
        )
        docs.append(doc)
    return docs


def query_keyword_chunks(
    query: str,
    settings: Settings,
    *,
    limit: int | None = None,
) -> list[Document]:
    if not settings.database_url.strip():
        raise RuntimeError("DATABASE_URL must be set for keyword retrieval.")

    tsquery = func.websearch_to_tsquery("english", query)
    rank = func.ts_rank_cd(AgentResourceChunk.search_vector, tsquery).label("rank")

    session_factory = get_session_factory(settings)
    with session_factory() as session:
        rows = session.execute(
            select(AgentResourceChunk, rank)
            .options(defer(AgentResourceChunk.embedding))
            .where(AgentResourceChunk.search_vector.op("@@")(tsquery))
            .order_by(rank.desc(), AgentResourceChunk.chunk_index.asc())
            .limit(limit or settings.keyword_k)
        ).all()

    docs: list[Document] = []
    for rank_index, (chunk, keyword_score) in enumerate(rows, start=1):
        doc = _chunk_to_document(chunk)
        _add_retrieval_signal(
            doc,
            query=query,
            channel="keyword",
            rank=rank_index,
            score=float(keyword_score),
        )
        docs.append(doc)
    return docs


def _normalize_retrieval_queries(queries: list[str]) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for query in queries:
        cleaned = query.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        normalized.append(cleaned)
    return normalized


_MAX_DB_WORKERS = 4


def _retrieve_legacy(queries: list[str], settings: Settings) -> list[Document]:
    query_weight_divisor = max(len(queries), 1)
    precomputed_embeddings: list[list[float] | None] = [None] * len(queries)
    if len(queries) > 1 and settings.database_url.strip():
        precomputed_embeddings = embed_queries_cached(queries, settings)

    def _run_vector(query: str, embedding: list[float] | None) -> list[Document]:
        if embedding is not None:
            return query_vector_chunks(query, settings, query_embedding=embedding)
        return query_vector_chunks(query, settings)

    def _run_keyword(query: str) -> list[Document]:
        return query_keyword_chunks(query, settings)

    max_workers = min(len(queries) * 2, _MAX_DB_WORKERS)
    result_lists: list[list[Document]] = []
    weights: list[float] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = []
        for query, embedding in zip(queries, precomputed_embeddings):
            futures.append(pool.submit(copy_context().run, _run_vector, query, embedding))
            futures.append(pool.submit(copy_context().run, _run_keyword, query))
            weights.extend([
                settings.vector_weight / query_weight_divisor,
                settings.keyword_weight / query_weight_divisor,
            ])
        for future in futures:
            result_lists.append(future.result())

    fused = reciprocal_rank_fusion(result_lists, weights, k=settings.rrf_k)
    return fused[: settings.retrieval_fetch_k]


def _retrieve_hybrid_v2(queries: list[str], settings: Settings) -> list[Document]:
    query_weight_divisor = max(len(queries), 1)
    # Batch query embeddings into a single Voyage request when expanding across multiple queries.
    precomputed_embeddings: list[list[float] | None] = [None] * len(queries)
    if len(queries) > 1 and settings.database_url.strip():
        precomputed_embeddings = embed_queries_cached(queries, settings)

    def _run_vector(query: str, embedding: list[float] | None) -> list[Document]:
        if embedding is not None:
            return _query_vector_candidate_chunks(
                query,
                settings,
                limit=settings.retrieval_fetch_k,
                query_embedding=embedding,
            )
        return _query_vector_candidate_chunks(
            query,
            settings,
            limit=settings.retrieval_fetch_k,
        )

    def _run_keyword(query: str) -> list[Document]:
        return query_keyword_chunks(
            query,
            settings,
            limit=settings.keyword_fetch_k,
        )

    max_workers = min(len(queries) * 2, _MAX_DB_WORKERS)
    result_lists: list[list[Document]] = []
    weights: list[float] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = []
        for query, embedding in zip(queries, precomputed_embeddings):
            futures.append(pool.submit(copy_context().run, _run_vector, query, embedding))
            futures.append(pool.submit(copy_context().run, _run_keyword, query))
            weights.extend([
                settings.vector_weight / query_weight_divisor,
                settings.keyword_weight / query_weight_divisor,
            ])
        for future in futures:
            result_lists.append(future.result())

    fused = reciprocal_rank_fusion(result_lists, weights, k=settings.rrf_k)
    return fused[: settings.retrieval_fetch_k]


def retrieve_documents(queries: list[str], settings: Settings) -> list[Document]:
    normalized_queries = _normalize_retrieval_queries(queries)
    if not normalized_queries:
        return []

    if settings.retrieval_strategy == "legacy":
        return _retrieve_legacy(normalized_queries, settings)
    if settings.retrieval_strategy == "hybrid_v2":
        return _retrieve_hybrid_v2(normalized_queries, settings)
    raise RuntimeError(f"Unsupported retrieval strategy: {settings.retrieval_strategy}")


def pack_diverse_documents(
    docs: list[Document],
    *,
    target_k: int,
    max_per_source: int,
) -> list[Document]:
    """Keep top-ranked docs while capping chunks per source, then backfill overflow."""
    if max_per_source <= 0:
        return docs[:target_k]
    selected: list[Document] = []
    overflow: list[Document] = []
    per_source: dict[str, int] = {}

    for doc in docs:
        source_key = str(doc.metadata.get("source_path") or doc.metadata.get("source") or "")
        if not source_key or per_source.get(source_key, 0) < max_per_source:
            selected.append(doc)
            if source_key:
                per_source[source_key] = per_source.get(source_key, 0) + 1
            if len(selected) >= target_k:
                return selected
        else:
            overflow.append(doc)

    remaining = target_k - len(selected)
    if remaining > 0 and overflow:
        selected.extend(overflow[:remaining])
    return selected


def rerank_documents(
    query: str, docs: list[Document], settings: Settings
) -> list[Document]:
    if not docs:
        return docs

    candidates = docs[: max(settings.reranker_max_candidates, settings.reranker_top_k)]
    use_packing = settings.reranker_max_per_source > 0
    rerank_top_k = (
        min(len(candidates), settings.reranker_top_k * 2)
        if use_packing
        else settings.reranker_top_k
    )

    result = voyage_client(settings.voyage_api_key).rerank(
        query=query,
        documents=[labeled_text(doc) for doc in candidates],
        model=settings.reranker_model,
        top_k=rerank_top_k,
    )

    record_usage("voyage", settings.reranker_model, {"total_tokens": result.total_tokens})
    reranked: list[Document] = []
    for item in result.results:
        if item.relevance_score >= settings.reranker_score_threshold:
            doc = candidates[item.index]
            doc.metadata["relevance_score"] = item.relevance_score
            reranked.append(doc)
    if use_packing:
        return pack_diverse_documents(
            reranked,
            target_k=settings.reranker_top_k,
            max_per_source=settings.reranker_max_per_source,
        )
    return reranked

