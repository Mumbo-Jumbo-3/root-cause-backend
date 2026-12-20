"""Search Root Cause's tracked X accounts via Data Hub and rerank with Voyage."""

from __future__ import annotations

import logging
from functools import lru_cache

import httpx

from health_agent.config import Settings
from health_agent.metering import record_usage
from health_agent.models import voyage_client
from health_agent.rag.retriever import embed_queries_cached

logger = logging.getLogger(__name__)

# Cap post text sent to reranker and synthesis; long threads are already chunked by Data Hub.
MAX_POST_CHARS = 2000


@lru_cache(maxsize=4)
def _http_client(timeout_seconds: float) -> httpx.Client:
    return httpx.Client(timeout=timeout_seconds)


def _date_prefix(published_at: object) -> str:
    if not isinstance(published_at, str) or not published_at:
        return ""
    return published_at[:10]


def _normalize_handles(handles: list[str] | None, allowed: list[str]) -> list[str] | None:
    if not handles:
        return None
    allowed_map = {h.strip().lstrip("@").lower(): h.strip().lstrip("@") for h in allowed if h.strip()}
    scoped: list[str] = []
    for raw in handles:
        cleaned = raw.strip().lstrip("@").lower()
        if cleaned in allowed_map and allowed_map[cleaned] not in scoped:
            scoped.append(allowed_map[cleaned])
    return scoped or None


def fetch_candidates(
    question: str,
    *,
    list_slug: str,
    query_embeddings: list[list[float]],
    keyword_queries: list[str],
    author_handles: list[str] | None,
    settings: Settings,
) -> list[dict]:
    """Call Data Hub's hybrid `/v1/search` endpoint and return raw hit dicts."""
    base_url = settings.data_hub_url.strip().rstrip("/")
    api_key = settings.data_hub_api_key.strip()
    if not base_url or not api_key:
        raise RuntimeError("DATA_HUB_URL and DATA_HUB_API_KEY must be set for trusted X search.")

    payload: dict[str, object] = {
        "query": question,
        "list_slugs": [list_slug],
        "limit": settings.data_hub_fetch_limit,
    }
    if query_embeddings:
        payload["query_embeddings"] = query_embeddings[:8]
    if keyword_queries:
        payload["keyword_queries"] = keyword_queries[:8]
    if author_handles:
        payload["author_handles"] = author_handles

    response = _http_client(settings.data_hub_timeout_seconds).post(
        f"{base_url}/v1/search",
        headers={"Authorization": f"Bearer {api_key}"},
        json=payload,
    )
    response.raise_for_status()
    body = response.json()
    results = body.get("results")
    if not isinstance(results, list):
        return []
    return [hit for hit in results if isinstance(hit, dict)]


def rerank_and_pack_hits(
    question: str,
    hits: list[dict],
    settings: Settings,
    *,
    top_k: int,
    scoped_to_author: bool = False,
) -> list[dict]:
    """Cross-encoder rerank Data Hub hits with Voyage, enforcing thread & author diversity."""
    if not hits:
        return []

    documents = [
        f"@{hit.get('author_handle', '')} ({_date_prefix(hit.get('published_at'))}): "
        f"{str(hit.get('content') or '')[:MAX_POST_CHARS]}"
        for hit in hits
    ]
    result = voyage_client(settings.voyage_api_key).rerank(
        query=question,
        documents=documents,
        model=settings.reranker_model,
        top_k=min(len(hits), top_k * 2),
    )
    record_usage("voyage", settings.reranker_model, {"total_tokens": result.total_tokens})

    threshold = settings.data_hub_rerank_threshold
    max_per_thread = settings.data_hub_max_per_thread
    effective_author_cap = top_k if scoped_to_author else settings.data_hub_max_per_author

    selected: list[dict] = []
    overflow: list[dict] = []
    per_author: dict[str, int] = {}
    per_thread: dict[str, int] = {}

    for item in result.results:
        if item.relevance_score < threshold:
            continue
        hit = {**hits[item.index], "relevance_score": float(item.relevance_score)}
        thread_key = str(hit.get("head_tweet_id") or hit.get("id") or "")
        if thread_key and per_thread.get(thread_key, 0) >= max_per_thread:
            continue
        author_key = str(hit.get("author_x_user_id") or hit.get("author_handle") or "")
        if not author_key or per_author.get(author_key, 0) < effective_author_cap:
            selected.append(hit)
            if author_key:
                per_author[author_key] = per_author.get(author_key, 0) + 1
            if thread_key:
                per_thread[thread_key] = per_thread.get(thread_key, 0) + 1
            if len(selected) >= top_k:
                return selected
        else:
            overflow.append(hit)

    if len(selected) < top_k and overflow:
        for hit in overflow:
            thread_key = str(hit.get("head_tweet_id") or hit.get("id") or "")
            if thread_key and per_thread.get(thread_key, 0) >= max_per_thread:
                continue
            selected.append(hit)
            if thread_key:
                per_thread[thread_key] = per_thread.get(thread_key, 0) + 1
            if len(selected) >= top_k:
                break

    return selected


def hit_to_finding(hit: dict) -> dict[str, object]:
    """Adapt a reranked Data Hub hit into the trace & synthesis finding shape."""
    handle = str(hit.get("author_handle") or "").strip()
    url = str(hit.get("canonical_url") or "").strip()
    content = str(hit.get("content") or "").strip()[:MAX_POST_CHARS]
    x_user_id = str(hit.get("author_x_user_id") or "").strip() or None
    published = _date_prefix(hit.get("published_at"))
    unit_type = str(hit.get("unit_type") or "post")
    score = hit.get("relevance_score")

    post: dict[str, object] = {"url": url, "handle": handle, "text": content}
    if x_user_id:
        post["x_user_id"] = x_user_id

    finding: dict[str, object] = {
        "claim": content,
        "source_urls": [url] if url else [],
        "relevance": "",
        "posts": [post],
        "unit_type": unit_type,
    }
    if published:
        finding["published_at"] = published
    if isinstance(score, (int, float)):
        finding["score"] = round(float(score), 4)
    return finding


def format_posts_for_judge(findings: list[dict[str, object]]) -> str:
    """Compact text view of reranked posts for the sufficiency judge."""
    if not findings:
        return "No relevant posts found."
    blocks: list[str] = []
    for finding in findings:
        posts = finding.get("posts") or []
        post = posts[0] if isinstance(posts, list) and posts else None
        if isinstance(post, dict):
            handle = post.get("handle") or "unknown"
            date_str = finding.get("published_at") or ""
            header = f"@{handle} ({date_str})" if date_str else f"@{handle}"
            blocks.append(f"{header}: {str(post.get('text') or '')[:1200]}")
        else:
            blocks.append(str(finding.get("claim") or "")[:1200])
    return "\n\n---\n\n".join(blocks)


def search_trusted_posts(
    question: str,
    *,
    list_slug: str,
    allowed_handles: list[str],
    search_queries: list[str],
    target_handles: list[str] | None,
    settings: Settings,
    top_k: int,
) -> list[dict[str, object]]:
    """End-to-end Data Hub search + Voyage rerank returning trace/synthesis-ready findings."""
    scoped_handles = _normalize_handles(target_handles, allowed_handles)
    embed_texts: list[str] = []
    seen: set[str] = set()
    for text in (question, *search_queries):
        cleaned = text.strip()
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            embed_texts.append(cleaned)

    embeddings = embed_queries_cached(embed_texts[:8], settings) if embed_texts else []
    keyword_queries = [q.strip() for q in search_queries if q.strip()] or [question.strip()]

    hits = fetch_candidates(
        question,
        list_slug=list_slug,
        query_embeddings=embeddings,
        keyword_queries=keyword_queries,
        author_handles=scoped_handles,
        settings=settings,
    )
    ranked = rerank_and_pack_hits(
        question,
        hits,
        settings,
        top_k=top_k,
        scoped_to_author=bool(scoped_handles),
    )
    return [hit_to_finding(hit) for hit in ranked]
