"""Research-trace payloads shown in the frontend's stage timeline.

Each node attaches a `detail` payload to its completed phase event: the findings,
queries, and documents that step produced. The same events are collected in
`AgentState.trace` and saved on the answer's AIMessage, so a reloaded thread or
share link renders the identical trace and can resolve the answer's citations.
"""

import hashlib
import re
from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document

TRACE_VERSION = 1
TRACE_RESET = "__reset__"

_STATUS_ID_RE = re.compile(r"/status(?:es)?/(\d+)")
# X user ids are positive 64-bit integers with no leading zeros.
X_USER_ID_RE = re.compile(r"[1-9][0-9]{0,19}")
_HANDLE_RE = re.compile(
    r"^https?://(?:www\.|mobile\.)?(?:x|twitter)\.com/([A-Za-z0-9_]{1,15})/status",
    re.IGNORECASE,
)


def merge_trace(left: list[dict] | None, right: list[dict] | str | None) -> list[dict]:
    """State reducer: append phase events; TRACE_RESET starts a fresh turn."""
    if right == TRACE_RESET:
        return []
    return [*(left or []), *(right or [])]


def tweet_status_id(url: str) -> str | None:
    match = _STATUS_ID_RE.search(url)
    return match.group(1) if match else None


def tweet_handle(url: str) -> str | None:
    match = _HANDLE_RE.match(url)
    if not match or match.group(1).lower() == "i":
        return None
    return match.group(1)


def grok_cited_urls(raw: Any) -> list[str]:
    """URLs xAI reports the search actually visited (`citations` / url annotations)."""
    urls: list[str] = []
    additional = getattr(raw, "additional_kwargs", None) or {}
    for url in additional.get("citations") or []:
        if isinstance(url, str):
            urls.append(url)
    content = getattr(raw, "content", None)
    if isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                continue
            for annotation in block.get("annotations") or []:
                if isinstance(annotation, dict) and isinstance(annotation.get("url"), str):
                    urls.append(annotation["url"])
    return urls


def filter_uncited_urls(
    findings: list[dict[str, object]], cited_urls: list[str]
) -> list[dict[str, object]]:
    """Drop finding URLs the search never visited (likely fabricated).

    Matching is by post ID because xAI cites `x.com/i/status/<id>` while findings
    often use `x.com/<handle>/status/<id>`. With no citations reported there is
    nothing to check against, so findings pass through unchanged.
    """
    if not cited_urls:
        return findings
    cited_ids = {status_id for url in cited_urls if (status_id := tweet_status_id(url))}
    cited_set = set(cited_urls)
    filtered: list[dict[str, object]] = []
    for finding in findings:
        urls = [
            url
            for url in finding.get("source_urls", [])  # type: ignore[union-attr]
            if url in cited_set or tweet_status_id(url) in cited_ids
        ]
        filtered.append({**finding, "source_urls": urls})
    return filtered


def finding_items(findings: list[dict[str, object]], prefix: str) -> list[dict[str, object]]:
    items: list[dict[str, object]] = []
    for idx, finding in enumerate(findings, start=1):
        urls = [url for url in finding.get("source_urls", []) if isinstance(url, str)]  # type: ignore[union-attr]
        handles: list[str] = []
        for url in urls:
            handle = tweet_handle(url)
            if handle and handle not in handles:
                handles.append(handle)
        item: dict[str, object] = {
            "id": f"{prefix}-{idx}",
            "claim": finding.get("claim", ""),
            "relevance": finding.get("relevance", ""),
            "source_urls": urls,
            "handles": handles,
        }
        if isinstance(finding.get("score"), (int, float)):
            item["score"] = round(float(finding["score"]), 4)
        if isinstance(finding.get("published_at"), str) and finding["published_at"]:
            item["published_at"] = finding["published_at"]
        items.append(item)
    return items


MAX_POSTS = 20


def post_urls(cited_urls: list[str]) -> list[str]:
    """X posts the search visited, one URL per post, for embedding in the trace."""
    posts: list[str] = []
    seen: set[str] = set()
    for url in cited_urls:
        status_id = tweet_status_id(url)
        if status_id and status_id not in seen:
            seen.add(status_id)
            posts.append(url)
    return posts[:MAX_POSTS]


def findings_detail(
    findings: list[dict[str, object]],
    prefix: str,
    queries: list[str] | None = None,
    posts: list[str] | None = None,
) -> dict[str, object]:
    """Findings plus the posts the search read.

    Grok rarely attributes post URLs to individual findings, so `posts` (the
    search's own citations) is what lets the trace show the tweets it read.
    """
    detail: dict[str, object] = {"findings": finding_items(findings, prefix)}
    if queries is not None:
        detail["queries"] = queries
    if posts:
        detail["posts"] = posts
    return detail


def doc_id(doc: Document) -> str:
    source = doc.metadata.get("source_path") or doc.metadata.get("source") or ""
    chunk = doc.metadata.get("chunk_index", "")
    digest = hashlib.sha1(f"{source}:{chunk}:{doc.page_content}".encode()).hexdigest()
    return f"doc-{digest[:12]}"


def doc_text(doc: Document) -> str:
    """Chunk text without the header-path prefix ingest prepends to every chunk."""
    text = doc.page_content
    header_path = doc.metadata.get("header_path")
    if header_path and text.startswith(f"{header_path}\n\n"):
        return text[len(header_path) + 2 :]
    return text


def doc_info(doc: Document) -> dict[str, object]:
    title = doc.metadata.get("title") or "Untitled"
    header_path = doc.metadata.get("header_path") or ""
    section = [part.strip() for part in header_path.split(">") if part.strip()]
    # Most documents open with an H1 that repeats the title.
    if section and section[0].lower() == title.strip().lower():
        section = section[1:]
    return {
        "id": doc_id(doc),
        "title": title,
        "author": doc.metadata.get("author") or "",
        "section": section,
        "text": doc_text(doc),
    }


def _doc_score(doc: Document) -> float | None:
    score = doc.metadata.get("relevance_score")
    if isinstance(score, (int, float)):
        return round(float(score), 4)
    retrieval = doc.metadata.get("retrieval")
    if isinstance(retrieval, dict):
        distance = retrieval.get("vector_distance")
        if isinstance(distance, (int, float)):
            return round(max(0.0, min(1.0, 1.0 - float(distance))), 4)
    return None


def _doc_queries(doc: Document) -> list[str]:
    retrieval = doc.metadata.get("retrieval")
    if not isinstance(retrieval, dict):
        return []
    return [q for q in retrieval.get("queries", []) if isinstance(q, str)]


def docs_detail(
    docs: list[Document],
    *,
    queries: list[str] | None = None,
    base_ids: set[str] | None = None,
    enrich_ids: set[str] | None = None,
    sent_ids: set[str] | None = None,
) -> dict[str, object]:
    """Ranked hits plus the text of each doc they reference.

    `queries` groups hits by the refined queries that retrieved them; base/enrich
    ids mark where each merged doc came from. Docs in `sent_ids` were carried by
    an earlier step's event, so only their hits are repeated: the trace keeps each
    doc's text once, and the frontend resolves hits against every event's docs.
    """
    query_keys = {q.strip().lower(): q for q in queries or []}
    hits: list[dict[str, object]] = []
    infos: dict[str, dict[str, object]] = {}
    for doc in docs:
        info = doc_info(doc)
        hit: dict[str, object] = {"id": info["id"], "score": _doc_score(doc)}
        if queries is not None:
            hit["queries"] = [
                query_keys[key]
                for q in _doc_queries(doc)
                if (key := q.strip().lower()) in query_keys
            ]
        if base_ids is not None and enrich_ids is not None:
            in_base = info["id"] in base_ids
            in_enrich = info["id"] in enrich_ids
            hit["origin"] = "both" if in_base and in_enrich else "expanded" if in_enrich else "base"
        hits.append(hit)
        if info["id"] not in (sent_ids or set()):
            infos[str(info["id"])] = info
    detail: dict[str, object] = {"hits": hits, "docs": infos}
    if queries is not None:
        detail["queries"] = queries
    return detail


def phase_event(
    phase: str,
    status: str,
    meta: dict[str, object] | None = None,
    detail: dict[str, object] | None = None,
    *,
    duration_ms: int | None = None,
) -> dict[str, object]:
    event_meta = dict(meta or {})
    if duration_ms is not None:
        event_meta["duration_ms"] = duration_ms
    event: dict[str, object] = {"phase": phase, "status": status, "meta": event_meta}
    if detail is not None:
        event["detail"] = detail
    return event


# Who runs an account whose handle doesn't say, so the answer doesn't guess "he".
CREATOR_NAMES = {"foundmyfitness": "Dr. Rhonda Patrick (she/her)"}


def finding_document(
    item: dict[str, object], channel: str, post: dict | None
) -> dict[str, object]:
    """A citable Claude document for one X post or finding.

    Direct Data Hub posts carry the post's own text without a synthetic summary;
    unrestricted Grok findings include Grok's summary and relevance as context.
    """
    handles = item.get("handles") or []
    title = channel + (f" — {', '.join('@' + h for h in handles)}" if handles else "")  # type: ignore[union-attr]
    relevance = str(item.get("relevance") or "").strip()
    why = f"Why it matters: {relevance}" if relevance else ""
    context: str | None = None
    if post:
        title = f"{channel} — @{post['handle']}"
        data = f"@{post['handle']}: {post['text']}"
        if why:
            context = f"Summary: {item['claim']}\n{why}"
        else:
            lines = [f"Posted {item['published_at']}"] if item.get("published_at") else []
            if name := CREATOR_NAMES.get(str(post["handle"]).lower()):
                lines.append(f"Written by {name}")
            if post.get("context"):
                # Claude never cites a document's context. Other people's posts never get
                # this far (replies.py), and the creator's own earlier posts come from Data
                # Hub as documents of their own.
                lines.append(f"To help you understand the post, not a source:\n{post['context']}")
            context = "\n".join(lines) or None
    else:
        data = str(item["claim"])
        context = why or None
    source: dict[str, object] = {"type": "text", "media_type": "text/plain", "data": data}
    if post and post.get("backs_claim"):
        # Claude cites plain text by the sentence, which could show the claim without the
        # creator's agreement or the reverse. A content block is always cited whole.
        source = {"type": "content", "content": [{"type": "text", "text": data}]}
    document: dict[str, object] = {
        "type": "document",
        "source": source,
        "title": title,
        "citations": {"enabled": True},
    }
    if context:
        document["context"] = context
    return document


# Curated archive authors only. Never attribute by matching a handle in a URL.
# Grimhood: confirmed from X syndication for statuses 1405591477418225664 and 1557572977289469952.
# George Ferman: the docs credit "George @Helios_Movement"; the ID is the one X syndication
# returned for that account's posts when they earned in production. Handles keep X's casing,
# because every share rewrites the creator's stored handle.
ARCHIVE_CREATORS = {
    "Grimhood": {"x_user_id": "1706137237", "handle": "grimhood"},
    "George Ferman": {"x_user_id": "1479829901456908293", "handle": "Helios_Movement"},
}


def archive_document(info: dict[str, object]) -> dict[str, object]:
    title = str(info["title"])
    if author := info.get("author"):
        # With the handle, Claude can tell an archive author is the same person as their
        # X posts, instead of counting "George Ferman" and "@Helios_Movement" as two voices.
        handle = ARCHIVE_CREATORS.get(str(author), {}).get("handle")
        title += f" — {author}" + (f" (@{handle})" if handle else "")
    document: dict[str, object] = {
        "type": "document",
        "source": {"type": "text", "media_type": "text/plain", "data": info["text"]},
        "title": title,
        "citations": {"enabled": True},
    }
    if info.get("section"):
        document["context"] = "Section: " + " > ".join(info["section"])  # type: ignore[arg-type]
    return document


@dataclass(frozen=True)
class Evidence:
    # Keep attribution metadata out of the provider's document schema.
    document: dict
    evidence_id: str
    source: dict


UNLINKED_X_TITLE = "X search summary (no post link)"


def synthesis_documents(archive: list[Document], channels: list[tuple]) -> list[Evidence]:
    """One citable document per archive chunk or distinct fetched status ID."""
    evidence = []
    for doc in archive:
        info = doc_info(doc)
        document = archive_document(info)
        source = {"title": document["title"], **ARCHIVE_CREATORS.get(info["author"], {})}
        evidence.append(Evidence(document, str(info["id"]), source))

    seen = set()
    for channel, prefix, findings in channels:
        for finding, item in zip(findings, finding_items(findings, prefix)):
            for post in finding.get("posts") or [None]:
                source = {}
                if post:
                    status_id = tweet_status_id(post.get("url", ""))
                    if status_id and status_id in seen:
                        continue
                    if status_id:
                        seen.add(status_id)
                    source = {k: post[k] for k in ("handle", "url", "x_user_id") if post.get(k)}
                elif item["source_urls"]:
                    # Broader X search posts are never fetched, only linked as Grok cited
                    # them. No x_user_id, so they never earn a creator share.
                    url = str(item["source_urls"][0])  # type: ignore[index]
                    source = {"url": url}
                    if handle := tweet_handle(url):
                        source["handle"] = handle
                document = finding_document(item, channel, post)
                # Agents get a title that says what the source is, not the search channel.
                source["title"] = (
                    document["title"] if post
                    else "X post" if source.get("url")
                    else UNLINKED_X_TITLE
                )
                evidence.append(Evidence(document, str(item["id"]), source))
    return evidence


def cited_text_and_citations(
    content: Any, evidence_ids: list[str]
) -> tuple[str, list[dict[str, object]]]:
    """Flatten Claude's cited text blocks into one string plus citation anchors.

    Each citation anchors at the end of the text block it supports; the frontend
    renders a numbered marker there. `document_index` maps into `evidence_ids`.
    """
    if isinstance(content, str):
        return content, []
    text = ""
    citations: list[dict[str, object]] = []
    for block in content or []:
        if not isinstance(block, dict) or block.get("type") != "text":
            continue
        text += block.get("text") or ""
        for citation in block.get("citations") or []:
            if not isinstance(citation, dict):
                continue
            index = citation.get("document_index")
            if not isinstance(index, int) or not 0 <= index < len(evidence_ids):
                continue
            citations.append(
                {
                    "offset": len(text),
                    "evidence_id": evidence_ids[index],
                    "quote": citation.get("cited_text") or "",
                }
            )
    return text, citations
