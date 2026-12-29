"""Search Root Cause's tracked X accounts via Data Hub and rerank with Voyage."""

from __future__ import annotations

import logging
from functools import lru_cache

import httpx

from health_agent.config import Settings
from health_agent.metering import record_node_meta, record_timing, record_usage, timed
from health_agent.models import voyage_client
from health_agent.rag.retriever import embed_queries_cached
from health_agent.replies import ReplyReading, own_context, others_context, read_replies

logger = logging.getLogger(__name__)

# Cap post text sent to reranker and synthesis; long threads are already chunked by Data Hub.
MAX_POST_CHARS = 2000
# The creator's own earlier posts above a reply: enough to follow the point. Data Hub also
# returns them as separate hits, which is how they get cited.
MAX_CONTEXT_CHARS = 1200
RERANK_CONTEXT_CHARS = 400
JUDGE_CONTEXT_CHARS = 300


def parse_server_timing(header: str) -> dict[str, float]:
    """`embed;dur=12.3, total;dur=141.2` (a standard Server-Timing header) -> {name: ms}."""
    timings: dict[str, float] = {}
    for metric in header.split(","):
        name, *params = (part.strip() for part in metric.split(";"))
        for param in params:
            key, _, value = param.partition("=")
            if name and key.strip().lower() == "dur":
                try:
                    timings[name] = float(value.strip().strip('"'))
                except ValueError:
                    pass
    return timings


def _record_data_hub_timing(response: httpx.Response) -> float | None:
    """Record Data Hub's request id and stage timings; return its total server time, if sent."""
    if request_id := response.headers.get("X-Request-ID"):
        record_node_meta("data_hub_request_id", request_id)
    server = parse_server_timing(response.headers.get("Server-Timing", ""))
    for name, duration in server.items():
        if name != "total":
            record_timing(f"dh_{name}_ms", duration)
    return server.get("total")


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


def search_handles(target_handles: list[str] | None, allowed: list[str]) -> list[str]:
    """The creators to search: the targeted ones on `allowed`, else everyone on it.

    Root Cause chooses its creators; Data Hub only searches the handles it is sent.
    """
    return _normalize_handles(target_handles, allowed) or _normalize_handles(allowed, allowed) or []


def fetch_candidates(
    question: str,
    *,
    query_embeddings: list[list[float]],
    keyword_queries: list[str],
    author_handles: list[str],
    settings: Settings,
) -> list[dict]:
    """Call Data Hub's hybrid `/v1/search` endpoint for these creators' posts."""
    base_url = settings.data_hub_url.strip().rstrip("/")
    api_key = settings.data_hub_api_key.strip()
    if not base_url or not api_key:
        raise RuntimeError("DATA_HUB_URL and DATA_HUB_API_KEY must be set for trusted X search.")

    if not author_handles:
        return []

    payload: dict[str, object] = {
        "query": question,
        "author_handles": author_handles,
        "limit": settings.data_hub_fetch_limit,
    }
    if query_embeddings:
        payload["query_embeddings"] = query_embeddings[:8]
    if keyword_queries:
        payload["keyword_queries"] = keyword_queries[:8]

    # Timed around the call so a timeout still records how long the client waited.
    with timed("data_hub_rtt_ms"):
        response = _http_client(settings.data_hub_timeout_seconds).post(
            f"{base_url}/v1/search",
            headers={"Authorization": f"Bearer {api_key}"},
            json=payload,
        )
    server_ms = _record_data_hub_timing(response)
    response.raise_for_status()
    body = response.json()
    if server_ms is None:
        # Data Hub builds before Server-Timing report their total in the body.
        server_ms = body.get("took_ms")
    if isinstance(server_ms, (int, float)) and not isinstance(server_ms, bool):
        record_timing("data_hub_server_ms", server_ms)
    if untracked := body.get("untracked_handles"):
        # Configured here but on no Data Hub list, so never synced: add them there.
        logger.warning("Data Hub does not sync these creators: %s", ", ".join(map(str, untracked)))
    results = body.get("results")
    if not isinstance(results, list):
        return []
    return [hit for hit in results if isinstance(hit, dict)]


def _rerank_document(hit: dict) -> str:
    """What the reranker scores: the creator's words first, then a little of what they answer.

    A reply like "No, the opposite is true" only means something next to its parent, but
    the parent must not carry the score, so it is clipped and placed after the creator.
    The creator's own earlier posts are left out: they are hits themselves, and would lift
    a reply like "how is it impossible?" into a slot on words it can't be cited for.
    """
    own = str(hit["own_text"] if "own_text" in hit else (hit.get("content") or ""))[:MAX_POST_CHARS]
    text = f"@{hit.get('author_handle', '')} ({_date_prefix(hit.get('published_at'))}): {own}"
    context = others_context(hit)
    if context:
        text += f"\n\n{context[:RERANK_CONTEXT_CHARS]}"
    return text


def _interleave_by_creator(hits: list[dict]) -> list[dict]:
    """Round-robin across creators (each in score order) so no single voice leads."""
    queues: dict[str, list[dict]] = {}
    for hit in hits:
        key = str(hit.get("author_x_user_id") or hit.get("author_handle") or "")
        queues.setdefault(key, []).append(hit)
    ordered: list[dict] = []
    while queues:
        for key in list(queues):
            ordered.append(queues[key].pop(0))
            if not queues[key]:
                del queues[key]
    return ordered


def rerank_hits(question: str, hits: list[dict], settings: Settings, *, max_posts: int) -> list[dict]:
    """Every post the cross-encoder finds relevant, up to a loose context-budget ceiling.

    No per-creator quota: agreement across creators is the synthesis model's call, and it
    can only see agreement if every relevant post reaches it. Data Hub already collapsed
    reposts, so the ceiling is only a guard on prompt size.
    """
    if not hits:
        return []
    result = voyage_client(settings.voyage_api_key).rerank(
        query=question,
        documents=[_rerank_document(hit) for hit in hits],
        model=settings.reranker_model,
        top_k=len(hits),
    )
    record_usage("voyage", settings.reranker_model, {"total_tokens": result.total_tokens})
    relevant = [
        {**hits[item.index], "relevance_score": float(item.relevance_score)}
        for item in result.results
        if item.relevance_score >= settings.data_hub_rerank_threshold
    ]
    relevant.sort(key=lambda hit: -hit["relevance_score"])
    return _interleave_by_creator(relevant[:max_posts])


def hit_to_finding(hit: dict, reading: ReplyReading | None = None) -> dict[str, object]:
    """Adapt a reranked Data Hub hit into the trace & synthesis finding shape.

    The post's text is the creator's own words, led by the claim they backed if there is one,
    so the citation shows both. Nothing else other people wrote is passed on: `context` holds
    only the topic or question the post was about and the creator's own earlier posts.
    """
    handle = str(hit.get("author_handle") or "").strip()
    url = str(hit.get("canonical_url") or "").strip()
    raw_own = hit["own_text"] if "own_text" in hit else (hit.get("content") or "")
    content = str(raw_own or "").strip()[:MAX_POST_CHARS]
    if reading and reading.backs:
        content = f"[Agreeing with {reading.backs_author}: “{reading.backs}”] {content}"
    notes = [f"Responding to: {reading.about}"] if reading and reading.about else []
    if own := own_context(hit)[:MAX_CONTEXT_CHARS]:
        notes.append(own)
    context = "\n".join(notes)
    x_user_id = str(hit.get("author_x_user_id") or "").strip() or None
    published = _date_prefix(hit.get("published_at"))
    unit_type = str(hit.get("unit_type") or "post")
    score = hit.get("relevance_score")

    post: dict[str, object] = {"url": url, "handle": handle, "text": content}
    if x_user_id:
        post["x_user_id"] = x_user_id
    if context:
        post["context"] = context
    if reading and reading.backs:
        post["backs_claim"] = True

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
            block = f"{header}: {str(post.get('text') or '')[:1200]}"
            if post.get("context"):
                block += (
                    "\n  (Context, not evidence: "
                    f"{str(post['context'])[:JUDGE_CONTEXT_CHARS]})"
                )
            blocks.append(block)
        else:
            blocks.append(str(finding.get("claim") or "")[:1200])
    return "\n\n---\n\n".join(blocks)


def search_inputs(question: str, search_queries: list[str]) -> tuple[list[str], list[str]]:
    """The texts to embed (question first, deduplicated, at most 8) and the keyword queries."""
    embed_texts: list[str] = []
    seen: set[str] = set()
    for text in (question, *search_queries):
        cleaned = text.strip()
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            embed_texts.append(cleaned)
    keyword_queries = [q.strip() for q in search_queries if q.strip()] or [question.strip()]
    return embed_texts[:8], keyword_queries


def search_trusted_posts(
    question: str,
    *,
    allowed_handles: list[str],
    search_queries: list[str],
    target_handles: list[str] | None,
    settings: Settings,
    max_posts: int,
) -> list[dict[str, object]]:
    """End-to-end Data Hub search + Voyage rerank returning trace/synthesis-ready findings."""
    author_handles = search_handles(target_handles, allowed_handles)
    embed_texts, keyword_queries = search_inputs(question, search_queries)
    with timed("embed_ms"):
        embeddings = embed_queries_cached(embed_texts, settings) if embed_texts else []

    hits = fetch_candidates(
        question,
        query_embeddings=embeddings,
        keyword_queries=keyword_queries,
        author_handles=author_handles,
        settings=settings,
    )
    with timed("rerank_ms"):
        ranked = rerank_hits(question, hits, settings, max_posts=max_posts)
    with timed("replies_ms"):
        readings = read_replies(ranked, settings)
    return [hit_to_finding(hit, reading) for hit, reading in readings]
