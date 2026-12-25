"""Offline tests for the Data Hub + Voyage rerank retrieval eval."""

from pathlib import Path

import pytest

from health_agent.config import Settings
from health_agent.rag.data_hub_eval import (
    DataHubEvalCase,
    evaluate_data_hub,
    load_cases,
    score_case,
    summarize,
)

CASES_PATH = Path(__file__).resolve().parent.parent / "evals" / "data_hub_cases.json"


def _hit(handle: str, text: str) -> dict:
    return {"author_handle": handle, "content": text}


def _case(**overrides) -> DataHubEvalCase:
    base = {
        "id": "mag",
        "question": "Magnesium for sleep?",
        "list_slug": "root-cause:trusted",
        "search_queries": ("magnesium sleep", "magnesium glycinate"),
        "expected_terms": ("magnesium",),
        "expected_handles": ("Grimhood", "hubermanlab"),
    }
    return DataHubEvalCase(**{**base, **overrides})


def test_score_case_ranks_first_relevant_post_and_handle_coverage():
    hits = [
        _hit("grimhood", "Sleep in a dark room."),
        _hit("Grimhood", "Magnesium glycinate before bed."),
        _hit("foundmyfitness", "MAGNESIUM threonate crosses the BBB."),
        _hit("grimhood", "Magnesium glycinate before bed. https://t.co/x"),
    ]

    result = score_case(_case(), hits, latency_ms=12.0)

    assert result["hit"] is True
    assert result["rank"] == 2
    assert result["reciprocal_rank"] == 0.5
    # Handles compare case-insensitively; hubermanlab never appears.
    assert result["expected_handles_found"] == ["grimhood"]
    assert result["expected_handle_coverage"] == 0.5
    assert result["posts"] == 4
    assert result["creators"] == 2
    assert result["top_creator_share"] == 0.75
    # Same words once URLs are stripped.
    assert result["duplicate_posts"] == 1
    assert result["top_handles"] == ["grimhood", "foundmyfitness"]


def test_score_case_without_relevant_posts_is_a_miss():
    result = score_case(_case(expected_handles=()), [], latency_ms=5.0)

    assert result["hit"] is False
    assert result["rank"] is None
    assert result["reciprocal_rank"] == 0.0
    assert result["expected_handle_coverage"] == 1.0
    assert result["top_creator_share"] == 0.0


def test_summarize_means_and_p90_skip_errored_cases():
    rows = [
        {"hit": True, "reciprocal_rank": 1.0, "expected_handle_coverage": 1.0, "posts": 10,
         "creators": 4, "top_creator_share": 0.4, "duplicate_posts": 1, "latency_ms": 100.0},
        {"hit": False, "reciprocal_rank": 0.0, "expected_handle_coverage": 0.5, "posts": 2,
         "creators": 1, "top_creator_share": 1.0, "duplicate_posts": 0, "latency_ms": 300.0},
        {"id": "boom", "error": "TimeoutError"},
    ]

    summary = summarize(rows)

    assert summary["cases"] == 3
    assert summary["errors"] == 1
    assert summary["hits"] == 1
    assert summary["hit_rate"] == 0.5
    assert summary["mrr"] == 0.5
    assert summary["expected_handle_coverage"] == 0.75
    assert summary["mean_posts"] == 6.0
    assert summary["mean_creators"] == 2.5
    assert summary["mean_top_creator_share"] == 0.7
    assert summary["duplicate_posts"] == 1
    assert summary["mean_latency_ms"] == 200.0
    assert summary["p90_latency_ms"] == 300.0


def test_evaluate_data_hub_runs_the_production_path_per_list():
    settings = Settings()
    calls = []

    def fake_embed(texts, _settings):
        calls.append(("embed", texts))
        return [[0.1] for _ in texts]

    def fake_fetch(question, *, list_slug, query_embeddings, keyword_queries, author_handles, settings):
        calls.append(("fetch", list_slug, len(query_embeddings), keyword_queries, author_handles))
        return [_hit("LilyNicholsRDN", "Choline: eat eggs."), _hit("iam_preethi", "Liver.")]

    def fake_rerank(question, hits, settings, *, max_posts):
        calls.append(("rerank", max_posts))
        return hits

    cases = [
        _case(
            id="choline",
            question="Choline in pregnancy?",
            list_slug="root-cause:womens-health",
            search_queries=("choline pregnancy", "Choline in pregnancy?"),
            expected_terms=("choline",),
            expected_handles=("LilyNicholsRDN",),
            target_handles=("@lilynicholsrdn", "grimhood"),
        )
    ]

    result = evaluate_data_hub(settings, cases, embed=fake_embed, fetch=fake_fetch, rerank=fake_rerank)

    # The question leads, duplicate queries collapse, and target handles are scoped to the list.
    assert calls == [
        ("embed", ["Choline in pregnancy?", "choline pregnancy"]),
        ("fetch", "root-cause:womens-health", 2, ["choline pregnancy", "Choline in pregnancy?"],
         ["LilyNicholsRDN"]),
        ("rerank", settings.data_hub_womens_health_max_posts),
    ]
    case = result["cases"][0]
    assert case["rank"] == 1
    assert case["expected_handle_coverage"] == 1.0
    assert result["summary"]["hit_rate"] == 1.0


def test_evaluate_data_hub_records_a_failed_case_and_continues():
    def failing_fetch(*_args, **_kwargs):
        raise TimeoutError("Data Hub timed out")

    result = evaluate_data_hub(
        Settings(),
        [_case(), _case(id="other")],
        embed=lambda texts, _s: [[0.0] for _ in texts],
        fetch=failing_fetch,
        rerank=lambda *a, **k: [],
    )

    assert [c["error"] for c in result["cases"]] == ["TimeoutError: Data Hub timed out"] * 2
    assert result["summary"]["errors"] == 2
    assert result["summary"]["hit_rate"] == 0.0


def test_unknown_list_is_rejected():
    with pytest.raises(ValueError, match="Unknown Data Hub list"):
        evaluate_data_hub(Settings(), [_case(list_slug="nope")])


def test_committed_cases_load_and_cover_both_lists():
    settings = Settings()
    cases = load_cases(CASES_PATH)

    assert len({c.id for c in cases}) == len(cases) >= 15
    assert {c.list_slug for c in cases} == {
        settings.data_hub_trusted_list,
        settings.data_hub_womens_health_list,
    }
    assert {c.kind for c in cases} >= {"creator", "conflict", "general", "niche", "womens"}
    tracked = {h.lower() for h in [*settings.trusted_x_accounts, *settings.womens_health_x_accounts]}
    for case in cases:
        assert case.expected_terms and case.search_queries
        assert {h.lower() for h in (*case.expected_handles, *case.target_handles)} <= tracked
