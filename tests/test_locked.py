import json

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from health_agent.attribution import cited_sources, inline_citations
from health_agent.content import get_featured, list_featured
from health_agent.locked import LOCKED_ARCHIVES, StreamRedactor, redact_answer
from health_agent.mcp_server import public_source
from health_agent.rag.ingest import _AUTHOR_PREFIXES
from health_agent.runs import serialize_messages
from health_agent.trace import docs_detail, synthesis_documents

PATREON = "https://www.patreon.com/cw/grimmsapothecary"
GUMROAD = "https://fitandball.gumroad.com/"


def archive_doc(author: str, text: str) -> Document:
    return Document(page_content=text, metadata={
        "author": author, "title": "Guide", "header_path": "Guide > Diet", "source": text,
    })


DOCS = [
    archive_doc("Grimhood", "grim secret"),
    archive_doc("George Ferman", "ferman secret"),
    archive_doc("Dr. Ray Peat", "peat text"),
]


def test_every_locked_author_is_one_ingest_assigns():
    # A name ingest never assigns would leave that archive unlocked.
    assert set(LOCKED_ARCHIVES) <= set(_AUTHOR_PREFIXES.values())


def trace_message() -> AIMessage:
    detail = docs_detail(DOCS)
    ids = list(detail["docs"])
    trace = {"version": 1, "events": [
        {"phase": "rag_base", "status": "completed", "meta": {}, "detail": detail},
        {"phase": "synthesize", "status": "completed", "meta": {}, "detail": {"evidence": ids}},
    ]}
    citations = [{"offset": 3, "evidence_id": i, "quote": f"quote {n}"} for n, i in enumerate(ids)]
    return AIMessage(content="Ans", id="m1",
                     additional_kwargs={"research_trace": trace, "citations": citations})


def test_saved_threads_never_carry_paid_text_or_quotes():
    (out,) = serialize_messages([trace_message()])
    body = json.dumps(out)
    assert "grim secret" not in body and "ferman secret" not in body
    assert "peat text" in body
    docs = list(out["research_trace"]["events"][0]["detail"]["docs"].values())
    assert [d.get("locked") for d in docs] == [
        {"url": PATREON, "label": "Patreon"}, {"url": GUMROAD, "label": "Gumroad"}, None,
    ]
    # Title, author and section stay so the lock card says what the work is.
    assert docs[0]["title"] == "Guide" and docs[0]["section"] == ["Diet"]
    assert [c["quote"] for c in out["citations"]] == ["", "", "quote 2"]


def test_live_stream_redacts_docs_and_streamed_quotes():
    redact = StreamRedactor()
    detail = docs_detail(DOCS)
    ids = list(detail["docs"])
    phase = redact("phase", {"phase": "rag_base", "status": "completed", "detail": detail})
    assert "secret" not in json.dumps(phase)
    redact("phase", {"phase": "synthesize", "status": "started", "detail": {"evidence": ids}})
    token = redact("token", {"content": "x", "citations": [
        {"document_index": i, "cited_text": f"quote {i}"} for i in (0, 1, 2, 7)
    ]})
    assert [c["cited_text"] for c in token["citations"]] == ["", "", "quote 2", ""]


@pytest.mark.parametrize("slug", [m["slug"] for m in list_featured()])
def test_featured_answers_never_carry_paid_text(slug):
    answer = get_featured(slug)["answer"]
    for event in answer["research_trace"]["events"]:
        for doc in ((event.get("detail") or {}).get("docs") or {}).values():
            if doc["author"] in LOCKED_ARCHIVES:
                assert doc["text"] == "" and doc["locked"]["url"]
    locked = {
        doc_id for event in answer["research_trace"]["events"]
        for doc_id, doc in ((event.get("detail") or {}).get("docs") or {}).items()
        if doc.get("locked")
    }
    assert all(c["quote"] == "" for c in answer["citations"] if c["evidence_id"] in locked)


def test_redact_answer_leaves_plain_messages_alone():
    message = {"type": "ai", "content": "hi"}
    assert redact_answer(message) is message


def test_agents_get_a_link_to_buy_paid_works_instead_of_quotes():
    sources = [e.source for e in synthesis_documents(DOCS, [])]
    blocks = [{"type": "text", "text": "Eat.", "citations": [
        {"document_index": i, "cited_text": f"quote {i}"} for i in range(3)
    ]}]
    assert cited_sources(blocks, sources) == [
        {"title": "Guide — Grimhood (@grimhood)", "handle": "grimhood",
         "url": PATREON, "locked": True, "quotes": []},
        {"title": "Guide — George Ferman (@Helios_Movement)", "handle": "Helios_Movement",
         "url": GUMROAD, "locked": True, "quotes": []},
        {"title": "Guide — Dr. Ray Peat", "quotes": ["quote 2"]},
    ]
    assert inline_citations(blocks, sources) == (
        f"Eat. ([Guide — Grimhood (@grimhood)]({PATREON}), "
        f"[Guide — George Ferman (@Helios_Movement)]({GUMROAD}), Guide — Dr. Ray Peat)"
    )
    grim = public_source(cited_sources(blocks, sources)[0])
    assert grim.title == "Guide — Grimhood (@grimhood)" and grim.url == PATREON
    assert not grim.quotes
