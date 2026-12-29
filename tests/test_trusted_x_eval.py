"""Offline tests for evals/trusted_x_eval.py: invariants, presentation, audit and judge checks."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

EVALS = Path(__file__).resolve().parent.parent / "evals"
_spec = importlib.util.spec_from_file_location("trusted_x_eval", EVALS / "trusted_x_eval.py")
tx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tx)


def _row(answer: str, citations: list[dict], **extra) -> dict:
    return {
        "id": "q1",
        "kind": "general",
        "question": "Magnesium for sleep?",
        "answer": answer,
        "citations": citations,
        "seconds": 20.0,
        "upstream_cost_usd": 0.1,
        "creators_credited": 3,
        "x_citations": len(citations),
        "citations_off_creator_words": 0,
        "statuses": {"unrestricted_search": "skipped"},
        "trusted_posts": {"posts": 10, "creators": 3, "top_creator_share": 0.5, "duplicate_posts": 0},
        **extra,
    }


# ---- invariants ------------------------------------------------------------------------

ANSWER = (
    "Take magnesium glycinate about an hour before bed. It is gentle on the stomach for most people.\n"
    "\n"
    "**What to do**\n"
    "- Start with 200 mg of elemental magnesium nightly. Skip it.\n"
    "- Dr. Smith says threonate may help sleep onset too.\n"
)


def _offset_after(needle: str) -> int:
    return ANSWER.index(needle) + len(needle)


def test_uncited_sentence_rate_counts_substantive_prose_by_offset():
    cites = [
        # Lands in the whitespace after the first sentence: it belongs to that sentence.
        {"evidence_id": "doc-1", "quote": "glycinate", "offset": _offset_after("before bed.") + 1},
        {"evidence_id": "x-trusted-1", "quote": "200 mg", "offset": _offset_after("nightly.")},
    ]

    spans = tx._sentence_spans(ANSWER)
    texts = [ANSWER[s:e] for s, e, _ in spans]
    # The heading is kept as a boundary but never scored; "Dr." doesn't end a sentence.
    assert "**What to do**" in texts
    assert "Dr. Smith says threonate may help sleep onset too." in texts
    substantive = [ANSWER[s:e] for s, e, sub in spans if sub]
    assert substantive == [
        "Take magnesium glycinate about an hour before bed.",
        "It is gentle on the stomach for most people.",
        "Start with 200 mg of elemental magnesium nightly.",
        "Dr. Smith says threonate may help sleep onset too.",
    ]
    # Two of four substantive sentences carry no citation; "Skip it." is too short to count.
    assert tx.uncited_sentence_rate(_row(ANSWER, cites)) == 0.5


def test_uncited_sentence_rate_edge_cases():
    assert tx.uncited_sentence_rate(_row(ANSWER, [])) == 1.0
    # Older runs saved no offsets, so the rate is unknown, not zero.
    assert tx.uncited_sentence_rate(_row(ANSWER, [{"evidence_id": "d", "quote": "q"}])) is None
    assert tx.uncited_sentence_rate(_row("**Heading**\nShort one.", [])) == 0.0


def test_invariants_vague_attribution_words_and_fallback():
    answer = "One creator says yes. Several creators disagree, and some experts hedge. A creatine dose."
    row = _row(answer, [], statuses={"unrestricted_search": "success"})

    inv = tx.invariants(row)

    assert inv["vague_attribution_count"] == 3  # "creatine" is not "creator"
    assert inv["word_count"] == len(answer.split())
    assert inv["grok_fallback"] is True
    assert tx.invariants(_row(answer, []))["grok_fallback"] is False


def test_invariant_summary_skips_errors_and_aggregates():
    rows = [
        _row("A creator says take it nightly for better sleep.", [], seconds=10.0,
             statuses={"unrestricted_search": "success"}),
        _row("Take it nightly with food for better sleep.", [{"evidence_id": "d", "quote": "q", "offset": 44}],
             seconds=30.0, citations_off_creator_words=1),
        {"id": "boom", "error": "Timeout"},
    ]

    summary = tx.invariant_summary(rows)

    assert summary["answered"] == 2 and summary["questions"] == 3
    assert summary["citations_off_creator_words"] == 1
    assert summary["uncited_sentence_rate"] == 0.5
    assert summary["vague_attribution_count"] == 1
    assert summary["answers_with_vague_attribution"] == 1
    assert summary["mean_seconds"] == 20.0
    assert summary["p90_seconds"] == 10.0
    assert summary["grok_fallbacks"] == 1
    assert summary["grok_fallback_rate"] == 0.5


def test_invariants_run_on_the_committed_titled_baseline():
    rows = [json.loads(line) for line in (EVALS / "results" / "titles-v1.jsonl").open()]

    summary = tx.invariant_summary(rows)

    assert summary["answered"] == 30
    assert summary["citations_off_creator_words"] == 0
    assert 0.0 < summary["uncited_sentence_rate"] < 1.0
    assert summary["grok_fallback_rate"] == 0.0


# ---- presentation ----------------------------------------------------------------------


def test_present_uses_saved_titles_or_answer_sources():
    answer = "Take glycinate. Avoid oxide."
    titled = _row(answer, [
        {"evidence_id": "x-trusted-1", "source": "Trusted X accounts — @Grimhood",
         "quote": "glycinate works", "offset": 15},
    ])
    raw = _row(answer, [
        {"evidence_id": "x-trusted-1", "quote": " glycinate works ", "offset": 15},
        {"evidence_id": "doc-1", "quote": "oxide is poorly absorbed", "offset": 28},
    ], answer_sources=[
        {"title": "Trusted X accounts — @Grimhood", "quotes": ["glycinate works"]},
        {"title": "Untitled", "quotes": []},
    ])

    assert tx._present(titled) == (
        "Take glycinate.[1] Avoid oxide.\n\nCited excerpts:\n"
        '[1] Trusted X accounts — @Grimhood: "glycinate works"'
    )
    presented = tx._present(raw)
    assert presented.startswith("Take glycinate.[1] Avoid oxide.[2]")
    assert '[1] Trusted X accounts — @Grimhood: " glycinate works "' in presented
    assert presented.endswith("[2] oxide is poorly absorbed")
    assert tx._present(_row(answer, [])).endswith("Cited excerpts:\n(none)")


def test_judge_refuses_to_pair_titled_with_untitled_runs():
    titled = [_row("x", [{"evidence_id": "d", "quote": "q", "source": "T"}])]
    via_sources = [_row("x", [{"evidence_id": "d", "quote": "q"}],
                        answer_sources=[{"title": "T", "quotes": ["q"]}])]
    untitled = [_row("x", [{"evidence_id": "d", "quote": "q"}])]

    tx.check_title_parity({"a": titled, "b": via_sources})
    with pytest.raises(SystemExit, match="Only one run saved source titles"):
        tx.check_title_parity({"a": titled, "b": untitled})


# ---- audit -----------------------------------------------------------------------------


def test_audit_one_presents_one_answer_and_parses_the_verdict():
    audit_model = tx._audit_model()
    calls = []

    class FakeMessages:
        def parse(self, **kwargs):
            calls.append(kwargs)
            verdict = audit_model(ungrounded_claims=["200 mg is safe"], answered_question=True,
                                  conflicts_handled=True, notes="One dose is unsupported.")
            return SimpleNamespace(stop_reason="end_turn", parsed_output=verdict)

    row = _row("Take 200 mg.", [{"evidence_id": "d", "quote": "q", "offset": 12}])
    result = tx.audit_one(SimpleNamespace(messages=FakeMessages()), audit_model, "claude-sonnet-5-5", row)

    assert result == {
        "id": "q1", "kind": "general", "question": "Magnesium for sleep?",
        "ungrounded_claims": ["200 mg is safe"], "answered_question": True,
        "conflicts_handled": True, "notes": "One dose is unsupported.",
    }
    (call,) = calls
    assert call["model"] == "claude-sonnet-5-5"
    assert call["output_format"] is audit_model
    assert call["system"] == tx.AUDIT_SYSTEM
    assert "Take 200 mg.[1]" in call["messages"][0]["content"]


def test_audit_one_records_a_refusal():
    class Refusing:
        def parse(self, **_kwargs):
            return SimpleNamespace(stop_reason="refusal", parsed_output=None)

    result = tx.audit_one(SimpleNamespace(messages=Refusing()), tx._audit_model(), "m", _row("x", []))

    assert "refusal" in result["error"]


def test_audit_summary_rates_and_worst_questions():
    audits = [
        {"id": "a", "ungrounded_claims": [], "answered_question": True, "conflicts_handled": True, "notes": ""},
        {"id": "b", "ungrounded_claims": ["x", "y", "z"], "answered_question": True,
         "conflicts_handled": False, "notes": "Hides a disagreement."},
        {"id": "c", "ungrounded_claims": ["w"], "answered_question": False, "conflicts_handled": True,
         "notes": "Off topic."},
        {"id": "d", "error": "auditor returned nothing"},
    ]

    summary = tx.audit_summary(audits, worst=5)

    assert summary["audited"] == 3 and summary["errors"] == 1
    assert summary["answered_question_rate"] == 0.667
    assert summary["conflicts_handled_rate"] == 0.667
    assert summary["zero_ungrounded_rate"] == 0.333
    assert summary["ungrounded_claims_total"] == 4
    assert summary["ungrounded_claims_mean"] == 1.33
    # Worst first, and answers with nothing ungrounded are never listed.
    assert [w["id"] for w in summary["worst"]] == ["b", "c"]
    assert summary["worst"][0]["ungrounded_claims"] == ["x", "y", "z"]
    assert tx.audit_summary([{"id": "e", "error": "x"}]) == {"audited": 0, "errors": 1}


# ---- question sets ---------------------------------------------------------------------


def test_question_splits_are_well_formed_and_disjoint():
    dev = json.loads(tx.SPLITS["dev"].read_text())
    heldout = json.loads(tx.SPLITS["heldout"].read_text())

    # The first 30 stay as titles-v1 ran them, so that baseline stays comparable.
    baseline = [json.loads(line) for line in (EVALS / "results" / "titles-v1.jsonl").open()]
    assert [(q["id"], q["question"]) for q in dev[:30]] == [(r["id"], r["question"]) for r in baseline]
    assert [q["kind"] for q in dev[30:]] == ["fallback"] * 5

    kinds = {"general", "conflict", "niche", "creator", "womens", "protocol", "fallback"}
    assert len(heldout) == 15 and {q["kind"] for q in heldout} == kinds
    for questions in (dev, heldout):
        assert len({q["id"] for q in questions}) == len(questions)
        assert all(set(q) == {"id", "kind", "question"} for q in questions)
    assert not {q["id"] for q in dev} & {q["id"] for q in heldout}
    assert not {q["question"] for q in dev} & {q["question"] for q in heldout}


# ---- phase 1 instrumentation, accounting, TTFT and replay snapshot --------------------


def test_node_usage_breakdown_matches_price_usage_across_providers():
    from health_agent.pricing import price_usage

    records = [
        {
            "node": "classify_womens_health",
            "provider": "anthropic",
            "model": "claude-haiku-5-5",
            "usage": {
                "input_tokens": 500,
                "output_tokens": 80,
                "input_token_details": {"cache_read": 200, "ephemeral_5m_input_tokens": 100},
            },
        },
        {
            "node": "classify_womens_health",
            "provider": "voyage",
            "model": "voyage-4-large",
            "usage": {"total_tokens": 42},
        },
        {
            "node": "trusted_search",
            "provider": "voyage",
            "model": "rerank-2.5",
            "usage": {"total_tokens": 3500},
        },
        {
            "node": "unrestricted_grok_search",
            "provider": "xai",
            "model": "grok-4.7",
            "usage": {
                "input_tokens": 1200,
                "output_tokens": 400,
                "input_tokens_details": {"cached_tokens": 300},
                "cost_in_usd_ticks": 125_400_000,
            },
        },
        {
            "node": "claude_synthesize",
            "provider": "anthropic",
            "model": "claude-sonnet-5-5",
            "usage": {
                "input_tokens": 20_000,
                "output_tokens": 1_200,
                "input_token_details": {"cache_read": 1_500, "cache_creation": 500},
            },
        },
    ]

    breakdown = tx._node_usage_breakdown(records)
    expected_usd = price_usage(records)["upstream_cost_micro_usd"] / 1e6

    assert set(breakdown) == {
        "classify_womens_health",
        "trusted_search",
        "unrestricted_grok_search",
        "claude_synthesize",
    }
    assert sum(v["cost_usd"] for v in breakdown.values()) == pytest.approx(expected_usd, abs=5e-7)
    assert breakdown["classify_womens_health"]["calls"] == 2
    assert breakdown["classify_womens_health"]["models"] == ["claude-haiku-5-5", "voyage-4-large"]
    assert breakdown["classify_womens_health"]["cache_read_tokens"] == 200
    assert breakdown["classify_womens_health"]["cache_write_tokens"] == 100
    assert breakdown["classify_womens_health"]["voyage_tokens"] == 42
    assert "voyage_tokens" not in breakdown["claude_synthesize"]
    assert breakdown["claude_synthesize"]["cache_read_tokens"] == 1_500
    assert breakdown["claude_synthesize"]["cache_write_tokens"] == 500
    assert breakdown["unrestricted_grok_search"]["cache_read_tokens"] == 300


def test_synthesis_fallback_excluded_from_answered_and_surfaced_in_summary(capsys):
    rows = [
        _row(
            "Magnesium glycinate helps sleep quality and recovery.",
            [{"evidence_id": "d", "quote": "q", "offset": 53}],
            synthesis_ok=True,
            ttft_seconds=4.2,
            gate_path="fast_pass",
            phase_durations_ms={"trusted_search": 1200, "gate": 1, "synthesize": 6000},
            data_hub_took_ms={"trusted_search": 310},
            node_usage={
                "trusted_search": {"cost_usd": 0.01, "calls": 1, "models": ["rerank-2.5"]},
                "claude_synthesize": {"cost_usd": 0.09, "calls": 1, "models": ["claude-sonnet-5-5"]},
            },
        ),
        _row(
            "I wasn't able to assemble a complete answer from the evidence I gathered.",
            [],
            id="q-fallback",
            synthesis_ok=False,
            seconds=12.5,
            upstream_cost_usd=0.05,
        ),
        {"id": "q-err", "error": "TimeoutError: dh", "synthesis_ok": False, "seconds": 15.2, "upstream_cost_usd": 0.002},
    ]

    summary = tx.invariant_summary(rows)
    assert summary["answered"] == 1
    assert summary["questions"] == 3
    assert summary["errors"] == 1
    assert summary["synthesis_fallbacks"] == 1
    assert summary["mean_ttft_seconds"] == 4.2
    assert summary["gate_paths"] == {"fast_pass": 1}
    assert summary["phase_durations_ms"]["trusted_search"]["mean_ms"] == 1200.0
    assert summary["data_hub_took_ms"]["trusted_search"]["mean_ms"] == 310.0
    assert summary["node_cost_usd"] == {"trusted_search": 0.01, "claude_synthesize": 0.09}

    tx.summarize(rows, "demo", "abc123")
    out = capsys.readouterr().out
    assert "1/3 answered (errors: 1, synthesis fallbacks: 1)" in out
    assert "ERROR q-err (15.2s) ($0.0020)" in out
    assert "FALLBACK q-fallback (12.5s) ($0.0500): synthesis_ok=False" in out
    assert "TTFT seconds (mean / p90): 4.2 / 4.2" in out
    assert "gate paths: fast_pass=1" in out
    assert "data_hub 310/310 ms" in out
    assert "synthesize" in out


def test_run_one_measures_ttft_and_preserves_partial_telemetry_on_error():
    from langchain_core.messages import AIMessage, AIMessageChunk

    final_state = {
        "messages": [
            AIMessage(
                content="Take magnesium glycinate before bed.",
                additional_kwargs={"citations": []},
            )
        ],
        "synthesis_ok": True,
        "trusted_search_findings": [],
        "womens_health_search_findings": [],
        "trusted_search_status": "success",
        "womens_health_search_status": "skipped",
        "unrestricted_search_status": "skipped",
        "rag_status": "success",
        "sufficient": True,
        "answer_sources": [],
        "creator_weights": [],
        "usage_records": [
            {
                "node": "claude_synthesize",
                "provider": "anthropic",
                "model": "claude-sonnet-5-5",
                "usage": {"input_tokens": 1000, "output_tokens": 100},
            }
        ],
        "trace": [
            {
                "phase": "trusted_search",
                "status": "completed",
                "meta": {"status": "success", "duration_ms": 950, "data_hub_took_ms": 210},
            },
            {
                "phase": "gate",
                "status": "completed",
                "meta": {"sufficient": True, "path": "fast_pass", "duration_ms": 2},
            },
            {
                "phase": "synthesize",
                "status": "completed",
                "meta": {"status": "success", "duration_ms": 4000},
            },
        ],
    }

    class FakeStreamGraph:
        def stream(self, _payload, *, stream_mode):
            assert stream_mode == ["messages", "values"]
            # Non-synthesis, nostream, thinking, and empty text chunks must NOT trigger TTFT.
            yield ("messages", (AIMessageChunk(content="hi"), {"langgraph_node": "classify_womens_health"}))
            yield ("messages", (AIMessageChunk(content="hi"), {"langgraph_node": "claude_synthesize", "tags": ["nostream"]}))
            yield ("messages", (AIMessageChunk(content=[{"type": "thinking", "thinking": "..."}]), {"langgraph_node": "claude_synthesize"}))
            yield ("messages", (AIMessageChunk(content=[{"type": "text", "text": ""}]), {"langgraph_node": "claude_synthesize"}))
            # First real synthesis text chunk triggers TTFT.
            yield ("messages", (AIMessageChunk(content=[{"type": "text", "text": "Take "}]), {"langgraph_node": "claude_synthesize"}))
            yield ("values", final_state)

    item = {"id": "mag", "kind": "general", "question": "Magnesium for sleep?"}
    row = tx.run_one(FakeStreamGraph(), item)

    assert row["synthesis_ok"] is True
    assert isinstance(row["ttft_seconds"], float) and row["ttft_seconds"] >= 0.0
    assert row["gate_path"] == "fast_pass"
    assert row["phase_durations_ms"] == {"trusted_search": 950, "gate": 2, "synthesize": 4000}
    assert row["data_hub_took_ms"] == {"trusted_search": 210}
    assert "claude_synthesize" in row["node_usage"]

    # Error mid-stream preserves elapsed seconds and partial usage/trace captured so far.
    class FailingStreamGraph:
        def stream(self, _payload, *, stream_mode):
            yield (
                "values",
                {
                    "usage_records": [
                        {
                            "node": "classify_womens_health",
                            "provider": "voyage",
                            "model": "voyage-4-large",
                            "usage": {"total_tokens": 50},
                        }
                    ],
                    "trace": [
                        {
                            "phase": "trusted_search",
                            "status": "completed",
                            "meta": {"status": "success", "duration_ms": 500, "data_hub_took_ms": 115},
                        }
                    ],
                },
            )
            raise RuntimeError("synthesis failed")

    err = tx.run_one(FailingStreamGraph(), item)
    assert err["error"] == "RuntimeError: synthesis failed"
    assert err["synthesis_ok"] is False
    assert isinstance(err["seconds"], float) and err["seconds"] >= 0.0
    assert err["upstream_cost_usd"] > 0
    assert "classify_womens_health" in err["node_usage"]
    assert err["phase_durations_ms"] == {"trusted_search": 500}
    assert err["data_hub_took_ms"] == {"trusted_search": 115}


def test_evidence_snapshot_round_trips_into_gate_and_synthesis():
    from langchain_core.documents import Document
    from langchain_core.messages import HumanMessage

    from health_agent.data_hub import format_posts_for_judge
    from health_agent.graph import _has_strong_evidence, build_judge_input

    docs = [
        Document(
            page_content="Magnesium > Sleep\n\nGlycinate calms the nervous system.",
            metadata={
                "source_path": "magnesium.md",
                "title": "Magnesium",
                "author": "Grimhood",
                "header_path": "Magnesium > Sleep",
                "chunk_index": i,
                "relevance_score": 0.82,
            },
        )
        for i in range(6)
    ]
    trusted = [
        {
            "claim": "Glycinate works well.",
            "source_urls": [f"https://x.com/Grimhood/status/{i}"],
            "relevance": "",
            "posts": [
                {
                    "url": f"https://x.com/Grimhood/status/{i}",
                    "handle": "Grimhood",
                    "text": "Glycinate works well.",
                    "x_user_id": "1706137237",
                }
            ],
            "score": 0.78,
            "published_at": "2026-03-15",
        }
        for i in (1, 2)
    ]
    original_state = {
        "messages": [HumanMessage(content="Magnesium for sleep?")],
        "question": "Magnesium for sleep?",
        "is_womens_health": False,
        "target_handles": ["grimhood"],
        "trusted_refined_queries": ["magnesium glycinate sleep"],
        "trusted_search_status": "success",
        "womens_health_search_status": "skipped",
        "unrestricted_search_status": "skipped",
        "base_rag_status": "success",
        "enrich_rag_status": "success",
        "rag_status": "success",
        "merged_rag_docs": docs,
        "rag_context": "\n---\n".join(d.page_content for d in docs),
        "trusted_search_findings": trusted,
        "trusted_search_response": format_posts_for_judge(trusted),
        "womens_health_search_findings": [],
        "womens_health_search_response": "",
        "unrestricted_search_findings": [],
        "sufficient": True,
        "gate_reason": "Strong evidence covers this question.",
        "trace": [{"phase": "gate", "status": "completed", "meta": {"sufficient": True, "path": "fast_pass"}}],
    }

    item = {"id": "mag-sleep", "kind": "general", "question": "Magnesium for sleep?"}
    snap = json.loads(json.dumps(tx.extract_evidence_snapshot(item, original_state)))
    replayed = tx.evidence_to_state(snap)

    assert snap["gate_path"] == "fast_pass"
    assert snap["statuses"]["base_rag"] == "success"
    assert snap["statuses"]["enrich_rag"] == "success"
    assert snap["target_handles"] == ["grimhood"]
    assert snap["judge_input"] == build_judge_input(original_state)
    assert build_judge_input(replayed) == snap["judge_input"]
    assert _has_strong_evidence(replayed) is True
    assert [d.page_content for d in replayed["merged_rag_docs"]] == [d.page_content for d in docs]
    assert [d.metadata for d in replayed["merged_rag_docs"]] == [d.metadata for d in docs]

    # Replayed state can drive sufficiency_gate and claude_synthesize directly offline.
    from unittest.mock import MagicMock, patch
    from langchain_core.messages import AIMessage
    from health_agent.config import Settings
    from health_agent.graph import build_graph

    captured_synth = {}

    class FakeSynth:
        def invoke(self, messages):
            captured_synth["messages"] = messages
            return AIMessage(content="Magnesium glycinate helps sleep.")

    settings = Settings(anthropic_api_key="x", xai_api_key="x", voyage_api_key="x")
    with (
        patch("health_agent.graph.get_unrestricted_grok_model", return_value=MagicMock()),
        patch("health_agent.graph.get_claude_synthesis_model", return_value=FakeSynth()),
        patch("health_agent.graph.get_claude_conversational_model", return_value=MagicMock()),
        patch("health_agent.graph.get_claude_judge_model", return_value=MagicMock()),
        patch("health_agent.graph.get_claude_classifier_model", return_value=MagicMock()),
    ):
        compiled = build_graph(settings)

    gate_fn = compiled.nodes["sufficiency_gate"].bound.func
    synth_fn = compiled.nodes["claude_synthesize"].bound.func
    gate_res = gate_fn(replayed)
    assert gate_res["sufficient"] is True
    assert gate_res["trace"][0]["meta"]["path"] == "fast_pass"

    synth_res = synth_fn(replayed)
    assert synth_res["synthesis_ok"] is True
    # 6 archive docs + 2 trusted X posts + 1 text prompt block.
    assert len(captured_synth["messages"][-1].content) == 9
