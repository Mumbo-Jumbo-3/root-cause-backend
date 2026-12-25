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
