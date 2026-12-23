from health_agent.attribution import citation_weights


def cited(text, *indices):
    return {"type": "text", "text": text, "citations": [
        {"type": "char_location", "document_index": index} for index in indices
    ]}


def test_weight_is_split_between_distinct_eligible_documents_before_combining_by_id():
    sources = [
        {"title": "Unmapped archive"},
        {"x_user_id": "11", "handle": "one"},
        {"x_user_id": "22", "handle": "two"},
        {"x_user_id": "11", "handle": "one"},
    ]
    blocks = [
        cited("🍏 abc", 0, 1, 1, 2, 3), cited("Hi", 2, -1, 99), cited("ignore", 0),
        cited("", 1), cited("uncited"),
    ]
    assert citation_weights(blocks, sources) == [
        {"x_user_id": "11", "handle": "one", "weight_chars": "10/3"},
        {"x_user_id": "22", "handle": "two", "weight_chars": "11/3"},
    ]
    assert citation_weights([cited("archive", 0)], sources) == []
    assert citation_weights("no blocks", sources) == []


def test_shares_conserve_odd_pools_use_remainders_and_break_ties_by_id():
    from health_agent.attribution import allocate_shares

    weights = [
        {"x_user_id": "11", "handle": "one", "weight_chars": "10/3"},
        {"x_user_id": "22", "handle": "two", "weight_chars": "11/3"},
    ]
    assert allocate_shares(weights, 23) == [
        {**weights[0], "amount_micro_usd": 5, "share_bps": 4762},
        {**weights[1], "amount_micro_usd": 6, "share_bps": 5238},
    ]
    tied = [{**w, "weight_chars": 1} for w in weights]
    assert allocate_shares(tied[::-1], 2) == [
        {**tied[0], "amount_micro_usd": 1, "share_bps": 5000},
        {**tied[1], "amount_micro_usd": 0, "share_bps": 5000},
    ]
    assert all(row["amount_micro_usd"] == 0 for row in allocate_shares(weights, 0))
    assert allocate_shares([], 1_000_000) == []
    assert allocate_shares([{**weights[0], "weight_chars": 0}], 1_000_000) == []


def test_post_documents_are_unique_across_channels_and_only_verified_sources_earn():
    from langchain_core.documents import Document
    from health_agent.trace import synthesis_documents

    post = {"handle": "one", "text": "first", "url": "https://x.com/one/status/1", "x_user_id": "11"}
    other = {"handle": "two", "text": "second", "url": "https://x.com/two/status/2", "x_user_id": "22"}
    missing = {"source_urls": ["https://x.com/one/status/3"], "claim": "no post", "relevance": "why"}
    docs = synthesis_documents(
        [Document(page_content="archive", metadata={"author": "Grimhood", "title": "Guide"})],
        [
            ("Trusted", "x-trusted", [{"claim": "a", "posts": [post, other]}]),
            ("Broad", "x-broad", [
                {"claim": "b", "posts": [{**post, "url": "https://x.com/i/status/1"}]},
                missing,
            ]),
        ],
    )
    assert [doc.document["source"]["data"] for doc in docs] == [
        "archive", "@one: first", "@two: second", "no post",
    ]
    assert [doc.evidence_id for doc in docs][1:] == ["x-trusted-1", "x-trusted-1", "x-broad-2"]
    # A post that couldn't be fetched keeps Grok's link, but earns nothing.
    assert {k: docs[3].source[k] for k in ("url", "handle")} == {
        "url": "https://x.com/one/status/3", "handle": "one"}
    assert "x_user_id" not in docs[3].source
    unlinked = synthesis_documents([], [("Trusted", "x-trusted", [{"claim": "c"}])])
    assert unlinked[0].source == {"title": "X search summary (no post link)"}
    assert citation_weights([cited("123456", 0, 1, 2, 3)], [d.source for d in docs]) == [
        {"x_user_id": "11", "handle": "one", "weight_chars": 2},
        {"x_user_id": "1706137237", "handle": "grimhood", "weight_chars": 2},
        {"x_user_id": "22", "handle": "two", "weight_chars": 2},
    ]


def test_curated_archive_authors_earn_through_their_x_accounts():
    from langchain_core.documents import Document
    from health_agent.rag.ingest import _AUTHOR_PREFIXES
    from health_agent.trace import ARCHIVE_CREATORS, synthesis_documents

    # A mapped name that ingest never assigns would silently earn nothing.
    assert set(ARCHIVE_CREATORS) <= set(_AUTHOR_PREFIXES.values())
    docs = synthesis_documents(
        [Document(page_content=author, metadata={"author": author, "title": "Guide"})
         for author in ("George Ferman", "Grimhood", "Dr. Ray Peat", "")],
        [],
    )
    assert citation_weights([cited("1234", 0, 1, 2, 3)], [d.source for d in docs]) == [
        {"x_user_id": "1479829901456908293", "handle": "Helios_Movement", "weight_chars": 2},
        {"x_user_id": "1706137237", "handle": "grimhood", "weight_chars": 2},
    ]


def test_what_a_post_responds_to_is_uncitable_context():
    from health_agent.trace import synthesis_documents

    post = {
        "handle": "Grimhood", "text": "It is not.", "url": "https://x.com/Grimhood/status/9",
        "x_user_id": "1706137237", "context": "Responding to: whether glyphosate is harmless",
    }
    finding = {"claim": "It is not.", "relevance": "", "posts": [post], "published_at": "2026-03-15"}
    [doc] = synthesis_documents([], [("Trusted", "x-trusted", [finding])])
    # Claude cites only `source`; `context` is shown to the model but never cited or credited.
    assert doc.document["source"]["data"] == "@Grimhood: It is not."
    assert doc.document["context"].startswith("Posted 2026-03-15\n")
    assert doc.document["context"].endswith("Responding to: whether glyphosate is harmless")
    assert "context" not in doc.source


def test_a_backed_claim_is_cited_whole_and_credited_to_the_creator():
    from health_agent.trace import synthesis_documents

    text = "[Agreeing with @stranger: “Sleep matters. It heals.”] Exactly."
    post = {
        "handle": "Grimhood", "text": text, "url": "https://x.com/Grimhood/status/9",
        "x_user_id": "1706137237", "backs_claim": True,
    }
    finding = {"claim": text, "relevance": "", "posts": [post]}
    [doc] = synthesis_documents([], [("Trusted", "x-trusted", [finding])])
    # One content block, so a citation can't show the claim without the agreement.
    assert doc.document["source"] == {
        "type": "content", "content": [{"type": "text", "text": f"@Grimhood: {text}"}]
    }
    assert citation_weights([cited("claim", 0)], [doc.source])[0]["x_user_id"] == "1706137237"


def test_creators_own_earlier_post_is_cited_and_credited_from_its_own_document():
    from health_agent.data_hub import hit_to_finding
    from health_agent.trace import synthesis_documents

    creator = {"author_handle": "Outdoctrination", "author_x_user_id": "1108829119507238916"}
    claim = "Bodybuilders have gotten fat loss almost 100% right."
    # Data Hub returns the reply, then the creator's post above it as a hit of its own.
    reply = {
        **creator, "canonical_url": "https://x.com/Outdoctrination/status/12",
        "own_text": "how is it impossible?", "published_at": "2026-03-22T12:00:00Z",
        "context": f"[Context — @Outdoctrination]: {claim}\n[Context — @stranger]: Impossible.",
    }
    parent = {
        **creator, "canonical_url": "https://x.com/Outdoctrination/status/10",
        "own_text": claim, "context": "", "published_at": "2026-03-21T12:00:00Z",
    }
    findings = [hit_to_finding(reply), hit_to_finding(parent)]
    docs = synthesis_documents([], [("Trusted", "x-trusted", findings)])
    assert [d.document["source"]["data"] for d in docs] == [
        "@Outdoctrination: how is it impossible?", f"@Outdoctrination: {claim}",
    ]
    assert docs[1].source["url"] == "https://x.com/Outdoctrination/status/10"
    assert claim in docs[0].document["context"]
    assert "Impossible" not in str(docs[0].document)
    assert citation_weights([cited("claim", 1)], [d.source for d in docs]) == [
        {"x_user_id": "1108829119507238916", "handle": "Outdoctrination", "weight_chars": 5}
    ]


def test_an_account_named_for_a_brand_tells_claude_who_writes_it():
    from health_agent.trace import synthesis_documents

    def context(handle):
        post = {"handle": handle, "text": "t", "url": f"https://x.com/{handle}/status/1"}
        finding = {"claim": "t", "source_urls": [post["url"]], "posts": [post]}
        [doc] = synthesis_documents([], [("Trusted", "x-trusted", [finding])])
        return doc.document.get("context")

    assert context("foundmyfitness") == "Written by Dr. Rhonda Patrick (she/her)"
    assert context("Outdoctrination") is None
