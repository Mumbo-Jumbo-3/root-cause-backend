"""Score Root Cause's trusted-X retrieval: Data Hub search plus Voyage rerank.

The production path (`search_trusted_posts`) minus reading replies and synthesis, so a run
takes seconds and costs pennies. Each case fixes the classifier's search queries, so only
retrieval and reranking can move the numbers.

A post is relevant when its own text contains one of the case's `expected_terms`; `hit`,
`rank` and `mrr` follow from the first relevant post. `expected_handles` are creators
known to post on the topic, and coverage is the share of them that reach the context.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from health_agent.config import Settings
from health_agent.data_hub import (
    _normalize_handles,
    fetch_candidates,
    rerank_hits,
    search_inputs,
)
from health_agent.rag.retriever import embed_queries_cached

DEFAULT_CASES_PATH = Path("evals/data_hub_cases.json")

EmbedFunc = Callable[[list[str], Settings], list[list[float]]]
FetchFunc = Callable[..., list[dict]]
RerankFunc = Callable[..., list[dict]]


@dataclass(frozen=True)
class DataHubEvalCase:
    id: str
    question: str
    list_slug: str
    search_queries: tuple[str, ...]
    expected_terms: tuple[str, ...]
    expected_handles: tuple[str, ...] = ()
    target_handles: tuple[str, ...] = ()
    kind: str = ""


def load_cases(path: Path = DEFAULT_CASES_PATH) -> list[DataHubEvalCase]:
    return [
        DataHubEvalCase(
            id=raw["id"],
            question=raw["question"],
            list_slug=raw["list_slug"],
            search_queries=tuple(raw["search_queries"]),
            expected_terms=tuple(raw["expected_terms"]),
            expected_handles=tuple(raw.get("expected_handles", ())),
            target_handles=tuple(raw.get("target_handles", ())),
            kind=raw.get("kind", ""),
        )
        for raw in json.loads(path.read_text(encoding="utf-8"))
    ]


def _scope(list_slug: str, settings: Settings) -> tuple[list[str], int]:
    """The list's allowed handles and post ceiling, as the graph's search nodes pass them."""
    if list_slug == settings.data_hub_womens_health_list:
        return settings.womens_health_x_accounts, settings.data_hub_womens_health_max_posts
    if list_slug == settings.data_hub_trusted_list:
        return settings.trusted_x_accounts, settings.data_hub_trusted_max_posts
    raise ValueError(f"Unknown Data Hub list: {list_slug}")


def _text(hit: dict) -> str:
    return str(hit.get("own_text") or hit.get("content") or "")


def _handle(hit: dict) -> str:
    return str(hit.get("author_handle") or "").strip().lstrip("@").lower()


def _dedupe_key(hit: dict) -> str:
    return " ".join(re.sub(r"https?://\S+|@\w+", " ", _text(hit)).lower().split())[:240]


def score_case(case: DataHubEvalCase, hits: Sequence[dict], *, latency_ms: float) -> dict[str, object]:
    terms = [term.lower() for term in case.expected_terms]
    rank = next(
        (i for i, hit in enumerate(hits, 1) if any(t in _text(hit).lower() for t in terms)),
        None,
    )
    handles = [_handle(hit) for hit in hits]
    creators = list(dict.fromkeys(h for h in handles if h))
    expected = [h.lower() for h in case.expected_handles]
    found = [h for h in expected if h in creators]
    keys = [_dedupe_key(hit) for hit in hits]
    return {
        "id": case.id,
        "kind": case.kind,
        "list_slug": case.list_slug,
        "question": case.question,
        "hit": rank is not None,
        "rank": rank,
        "reciprocal_rank": 0.0 if rank is None else 1.0 / rank,
        "expected_handles_found": found,
        "expected_handle_coverage": len(found) / len(expected) if expected else 1.0,
        "posts": len(hits),
        "creators": len(creators),
        "top_creator_share": (
            max(handles.count(h) for h in creators) / len(handles) if creators else 0.0
        ),
        "duplicate_posts": len(keys) - len(set(keys)),
        "latency_ms": latency_ms,
        "top_handles": creators[:5],
    }


def _percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile: the smallest value with at least q of the values at or below it."""
    ordered = sorted(values)
    return ordered[max(math.ceil(q * len(ordered)) - 1, 0)] if ordered else 0.0


def summarize(case_results: Sequence[dict[str, object]]) -> dict[str, object]:
    ok = [r for r in case_results if "error" not in r]
    total = len(ok)

    def mean(key: str) -> float:
        return sum(float(r[key]) for r in ok) / total if total else 0.0

    return {
        "cases": len(case_results),
        "errors": len(case_results) - total,
        "hits": sum(1 for r in ok if r["hit"]),
        "hit_rate": mean("hit"),
        "mrr": mean("reciprocal_rank"),
        "expected_handle_coverage": mean("expected_handle_coverage"),
        "mean_posts": mean("posts"),
        "mean_creators": mean("creators"),
        "mean_top_creator_share": mean("top_creator_share"),
        "duplicate_posts": sum(int(r["duplicate_posts"]) for r in ok),
        "mean_latency_ms": mean("latency_ms"),
        "p90_latency_ms": _percentile([float(r["latency_ms"]) for r in ok], 0.9),
    }


def evaluate_data_hub(
    settings: Settings,
    cases: Sequence[DataHubEvalCase],
    *,
    embed: EmbedFunc = embed_queries_cached,
    fetch: FetchFunc = fetch_candidates,
    rerank: RerankFunc = rerank_hits,
) -> dict[str, object]:
    """Run each case through embed -> Data Hub search -> rerank, as `search_trusted_posts` does."""
    case_results: list[dict[str, object]] = []
    for case in cases:
        allowed_handles, max_posts = _scope(case.list_slug, settings)
        embed_texts, keyword_queries = search_inputs(case.question, list(case.search_queries))
        start = perf_counter()
        try:
            hits = fetch(
                case.question,
                list_slug=case.list_slug,
                query_embeddings=embed(embed_texts, settings) if embed_texts else [],
                keyword_queries=keyword_queries,
                author_handles=_normalize_handles(list(case.target_handles), allowed_handles),
                settings=settings,
            )
            ranked = rerank(case.question, hits, settings, max_posts=max_posts)
        except Exception as exc:  # One failed case is recorded, not fatal to the run.
            error = f"{type(exc).__name__}: {exc}"
            case_results.append({"id": case.id, "question": case.question, "error": error})
            continue
        latency_ms = (perf_counter() - start) * 1000
        case_results.append(score_case(case, ranked, latency_ms=latency_ms))
    return {"summary": summarize(case_results), "cases": case_results}
