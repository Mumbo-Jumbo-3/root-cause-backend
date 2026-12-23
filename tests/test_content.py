import pytest

from health_agent.content import get_featured, list_featured


@pytest.mark.parametrize("slug", [meta["slug"] for meta in list_featured()])
def test_featured_citations_resolve_to_the_saved_trace(slug):
    answer = get_featured(slug)["answer"]
    details = [event.get("detail") or {} for event in answer["research_trace"]["events"]]
    evidence = {doc_id for detail in details for doc_id in detail.get("docs") or {}}
    evidence |= {item["id"] for detail in details for item in detail.get("findings") or []}

    assert answer["citations"]
    for citation in answer["citations"]:
        assert citation["evidence_id"] in evidence
        assert 0 < citation["offset"] <= len(answer["content"])


def test_unknown_featured_slug_is_none():
    assert get_featured("nope") is None
