"""Offline tests for evals/trusted_x_eval.py: invariants, presentation, audit and judge checks."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk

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
    assert summary["p90_seconds"] == 30.0  # Nearest rank: the 2nd of 2.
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


# ---- telemetry, accounting, TTFT and evidence snapshots ---------------------------------


def test_p90_is_nearest_rank():
    assert tx._p90([5.0]) == 5.0
    assert tx._p90(list(range(1, 11))) == 9
    assert tx._p90(list(range(1, 12))) == 10
    assert tx._p90([3.0, 1.0, 2.0]) == 3.0


def _usage(node: str, input_tokens: int) -> dict:
    return {"node": node, "provider": "anthropic", "model": "claude-haiku-5-5",
            "usage": {"input_tokens": input_tokens, "output_tokens": 0}}


def test_summary_reports_all_attempt_cost_and_stage_latency_without_skipped_nodes(capsys):
    telemetry = [
        {"node": "classify_womens_health", "duration_ms": 800, "status": "ok",
         "timings": {"embed_prewarm_ms": 120}},
        {"node": "trusted_search", "duration_ms": 1200, "status": "ok",
         "timings": {"data_hub_rtt_ms": 400, "data_hub_server_ms": 310}},
        {"node": "womens_health_search", "duration_ms": 0, "status": "skipped"},
        {"node": "sufficiency_gate", "duration_ms": 2, "status": "ok", "meta": {"gate_path": "fast_pass"}},
    ]
    rows = [
        _row(
            "Magnesium glycinate helps sleep quality and recovery.",
            [{"evidence_id": "d", "quote": "q", "offset": 53}],
            synthesis_ok=True, ttft_seconds=4.2, gate_path="fast_pass", seconds=20.0,
            upstream_cost_usd=0.1, node_telemetry=telemetry,
            usage_records=[_usage("classify_womens_health", 100_000)],
        ),
        _row(
            "I wasn't able to assemble a complete answer from the evidence I gathered.", [],
            id="q-fallback", synthesis_ok=False, seconds=12.5, upstream_cost_usd=0.05,
            gate_path="judge_error",
            node_telemetry=[{"node": "trusted_search", "duration_ms": 3000, "status": "error",
                             "timings": {"data_hub_rtt_ms": 3000}}],
        ),
        {"id": "q-err", "error": "TimeoutError: dh", "synthesis_ok": False, "seconds": 15.2,
         "upstream_cost_usd": 0.002},
    ]

    summary = tx.invariant_summary(rows)

    assert (summary["answered"], summary["questions"]) == (1, 3)
    assert (summary["errors"], summary["synthesis_fallbacks"]) == (1, 1)
    # Cost and wall time count every attempt; quality only answered ones.
    assert summary["total_upstream_cost_usd"] == 0.152
    assert summary["all_mean_upstream_cost_usd"] == 0.051
    assert summary["all_mean_seconds"] == 15.9
    assert summary["all_p90_seconds"] == 20.0
    assert summary["mean_upstream_cost_usd"] == 0.1
    assert summary["mean_seconds"] == 20.0
    assert summary["mean_ttft_seconds"] == 4.2
    assert summary["gate_paths"] == {"fast_pass": 1, "judge_error": 1}
    stages = summary["stages"]
    assert "womens_health_search" not in stages  # Skipped every time.
    assert stages["trusted_search"]["n"] == 2
    assert stages["trusted_search"]["mean_ms"] == 2100.0
    assert stages["trusted_search"]["timings"]["data_hub_rtt_ms"] == {"mean_ms": 1700.0, "p90_ms": 3000.0, "n": 2}
    assert stages["trusted_search"]["timings"]["data_hub_server_ms"]["n"] == 1
    assert summary["node_cost_usd"] == {"classify_womens_health": 0.01}

    tx.summarize(rows, "demo", "abc123")
    out = capsys.readouterr().out
    assert "1/3 answered (errors: 1, synthesis fallbacks: 1)" in out
    assert "ERROR q-err (15.2s) ($0.0020)" in out
    assert "FALLBACK q-fallback (12.5s) ($0.0500): synthesis_ok=False" in out
    assert "all attempts, upstream cost: $0.152 total, $0.051 / attempt" in out
    assert "gate paths: fast_pass=1, judge_error=1" in out
    assert "TTFT seconds (mean / p90): 4.2 / 4.2" in out
    assert "(n=2)" in out and "data_hub_rtt" in out and "embed_prewarm" in out
    assert "womens_health_search" not in out


def test_summary_of_older_rows_without_telemetry_and_with_nothing_answered(capsys):
    summary = tx.invariant_summary([{"id": "a", "error": "x", "seconds": 3.0}])
    assert summary == {"answered": 0, "questions": 1, "errors": 1, "synthesis_fallbacks": 0,
                       "all_mean_seconds": 3.0, "all_p90_seconds": 3.0}
    tx.summarize([{"id": "a", "error": "x"}], "old")
    assert "0/1 answered" in capsys.readouterr().out


FINAL_STATE = {
    "messages": [AIMessage(content="Take magnesium glycinate before bed.",
                           additional_kwargs={"citations": []})],
    "question": "Magnesium for sleep?",
    "synthesis_ok": True,
    "trusted_search_findings": [],
    "trusted_search_response": "No relevant posts found.",
    "womens_health_search_findings": [],
    "trusted_search_status": "success",
    "womens_health_search_status": "skipped",
    "unrestricted_search_status": "skipped",
    "rag_status": "success",
    "rag_context": "No relevant documents found.",
    "sufficient": True,
    "answer_sources": [],
    "creator_weights": [],
}
ITEM = {"id": "mag", "kind": "general", "question": "Magnesium for sleep?"}


class _MeteredStreamGraph:
    """Streams like LangGraph: metered nodes run, chunks stream, then an optional crash."""

    def __init__(self, chunks, *, crash_in=None, state=FINAL_STATE):
        self.chunks, self.crash_in, self.state = chunks, crash_in, state

    def stream(self, _payload, *, stream_mode):
        from health_agent.metering import metered, record_node_meta, record_usage

        assert stream_mode == ["messages", "values"]

        def sufficiency_gate(_state):
            record_usage("anthropic", "claude-haiku-5-5", {"input_tokens": 1000, "output_tokens": 0})
            record_node_meta("gate_path", "fast_pass")
            return {}

        def claude_synthesize(_state):
            record_usage("anthropic", "claude-haiku-5-5", {"input_tokens": 2000, "output_tokens": 0})
            raise RuntimeError("synthesis failed")

        metered(sufficiency_gate)({})
        yield from self.chunks
        if self.crash_in:
            metered(claude_synthesize)({})
        yield "values", self.state


def _synth(content, cls=None) -> tuple:
    return "messages", ((cls or AIMessageChunk)(content=content), {"langgraph_node": "claude_synthesize"})


def test_run_one_measures_ttft_from_the_first_streamed_answer_text():
    graph = _MeteredStreamGraph([
        ("messages", (AIMessageChunk(content="hi"), {"langgraph_node": "classify_womens_health"})),
        ("messages", (AIMessageChunk(content="hi"),
                      {"langgraph_node": "claude_synthesize", "tags": ["nostream"]})),
        _synth([{"type": "thinking", "thinking": "..."}]),
        _synth([{"type": "text", "text": ""}]),
        _synth([{"type": "text", "text": "Take "}]),
    ])

    row = tx.run_one(graph, ITEM)

    assert row["synthesis_ok"] is True
    assert isinstance(row["ttft_seconds"], float) and row["ttft_seconds"] >= 0.0
    assert row["gate_path"] == "fast_pass"
    assert row["upstream_cost_usd"] == 0.0001
    assert row["pricing_version"]
    assert [r["node"] for r in row["usage_records"]] == ["sufficiency_gate"]
    assert [e["node"] for e in row["node_telemetry"]] == ["sufficiency_gate"]
    for removed in ("node_usage", "phase_durations_ms", "data_hub_took_ms"):
        assert removed not in row


def test_a_completed_fallback_message_is_never_a_first_token():
    row = tx.run_one(_MeteredStreamGraph([_synth("I wasn't able to assemble...", AIMessage)]), ITEM)
    assert row["ttft_seconds"] is None


def test_a_crashing_node_keeps_its_usage_and_telemetry_on_the_error_row():
    row, snapshot = tx._run_one_with_evidence(
        _MeteredStreamGraph([_synth("Take ")], crash_in=True), ITEM, save_evidence=True
    )

    assert row["error"] == "RuntimeError: synthesis failed"
    assert row["synthesis_ok"] is False
    assert isinstance(row["seconds"], float)
    assert isinstance(row["ttft_seconds"], float)
    # The synthesis node raised before returning, yet its spend is counted.
    assert [r["node"] for r in row["usage_records"]] == ["sufficiency_gate", "claude_synthesize"]
    assert row["upstream_cost_usd"] == 0.0003
    assert row["node_telemetry"][-1]["node"] == "claude_synthesize"
    assert row["node_telemetry"][-1]["status"] == "error"
    assert row["gate_path"] == "fast_pass"
    assert snapshot is None  # Never a partial snapshot.


def test_post_processing_failure_becomes_an_error_row():
    broken = {**FINAL_STATE, "messages": []}
    row, snapshot = tx._run_one_with_evidence(_MeteredStreamGraph([], state=broken), ITEM,
                                              save_evidence=True)
    assert row["error"].startswith("IndexError")
    assert row["usage_records"] and snapshot is None


def test_evidence_snapshot_uses_the_graphs_own_judge_input():
    from langchain_core.documents import Document

    from health_agent.graph import build_judge_input

    docs = [Document(page_content="Glycinate calms.", metadata={"title": "Magnesium"})]
    state = {
        **FINAL_STATE,
        "merged_rag_docs": docs,
        "target_handles": ["grimhood"],
        "base_rag_status": "success",
        "enrich_rag_status": "empty",
        "gate_reason": "Strong evidence.",
        "node_telemetry": [{"node": "sufficiency_gate", "duration_ms": 1, "status": "ok",
                            "meta": {"gate_path": "fast_pass"}}],
    }

    snap = json.loads(json.dumps(tx.extract_evidence_snapshot(ITEM, state)))

    assert snap["judge_input"] == build_judge_input(state)
    assert snap["gate_path"] == "fast_pass"
    assert snap["statuses"]["enrich_rag"] == "empty"
    assert snap["merged_rag_docs"] == [{"page_content": "Glycinate calms.",
                                        "metadata": {"title": "Magnesium"}}]
    assert not hasattr(tx, "evidence_to_state") and not hasattr(tx, "_build_judge_input")


# ---- run: preflight and incremental writes -------------------------------------------------


@pytest.fixture
def eval_run(tmp_path, monkeypatch):
    """`run()` against fake graphs: no settings, models or network."""
    import health_agent.config
    import health_agent.graph
    import health_agent.pricing

    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps([
        {"id": "ok", "kind": "general", "question": "Magnesium?"},
        {"id": "boom", "kind": "general", "question": "Crash?"},
    ]))
    monkeypatch.setattr(tx, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(health_agent.config, "get_settings", lambda: SimpleNamespace())
    monkeypatch.setattr(health_agent.pricing, "unpriced_models", lambda settings: [])

    class Graph:
        def stream(self, payload, *, stream_mode):
            if payload["messages"][0].content == "Crash?":
                raise RuntimeError("provider outage")
            yield "values", FINAL_STATE

    monkeypatch.setattr(health_agent.graph, "build_graph", lambda settings: Graph())

    def run(label="demo", **kwargs):
        tx.run(label, kwargs.pop("workers", 2), None, questions, **kwargs)
        return tx.RESULTS
    return run


def test_run_writes_every_row_and_only_complete_evidence(eval_run):
    results = eval_run(save_evidence=True)

    rows = {r["id"]: r for r in map(json.loads, (results / "demo.jsonl").read_text().splitlines())}
    assert set(rows) == {"ok", "boom"}
    assert rows["boom"]["error"] == "RuntimeError: provider outage"
    assert rows["ok"]["label"] == "demo" and rows["ok"]["workers"] == 2
    evidence = [json.loads(line) for line in (results / "demo__evidence.jsonl").read_text().splitlines()]
    assert [e["id"] for e in evidence] == ["ok"]


def test_run_refuses_to_overwrite_a_label_without_force(eval_run):
    results = eval_run(save_evidence=False)
    before = (results / "demo.jsonl").read_text()

    with pytest.raises(SystemExit, match="Refusing to overwrite demo.jsonl"):
        eval_run()
    assert (results / "demo.jsonl").read_text() == before
    # Saving evidence for a new label checks that file too.
    (results / "other__evidence.jsonl").write_text("{}\n")
    with pytest.raises(SystemExit, match="other__evidence.jsonl"):
        eval_run("other", save_evidence=True)
    eval_run(force=True, workers=1)


def test_run_aborts_before_spending_when_a_model_is_unpriced(eval_run, monkeypatch):
    import health_agent.pricing

    monkeypatch.setattr(health_agent.pricing, "unpriced_models", lambda s: ["claude-opus-9"])
    with pytest.raises(SystemExit, match="No price for configured models: claude-opus-9"):
        eval_run()
    assert not (tx.RESULTS / "demo.jsonl").exists()


# ---- judge: failures and fallbacks ---------------------------------------------------------


def _judge_rows(monkeypatch, rows_a, rows_b, calls):
    import anthropic

    runs_by_label = {"a": rows_a, "b": rows_b}
    monkeypatch.setattr(tx, "load_rows", lambda label: runs_by_label[label])
    monkeypatch.setattr(anthropic, "Anthropic", lambda: object())
    verdict = tx._judge_models()
    scores = {k: 7 for k in ("accuracy", "usefulness", "grounding", "perspectives", "readability")}

    def fake_judge_pair(client, model, question, first, second):
        calls.append((first["id"], first["answer"]))
        return verdict(a=scores, b=scores, better="A" if first["answer"] == "A wins" else "B",
                       reason="r")

    monkeypatch.setattr(tx, "judge_pair", fake_judge_pair)


def test_judge_auto_wins_failed_or_fallback_sides_without_calling_opus(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(tx, "RESULTS", tmp_path)
    rows_a = [
        _row("A wins", [], id="both"),
        _row("A wins", [], id="a-only"),
        {**_row("x", []), "id": "b-only", "error": "Timeout"},
        {**_row("x", []), "id": "neither", "error": "Timeout"},
    ]
    rows_b = [
        _row("B loses", [], id="both"),
        _row("fallback", [], id="a-only", synthesis_ok=False),
        _row("B alone", [], id="b-only"),
        _row("fallback", [], id="neither", synthesis_ok=False),
    ]
    calls: list = []
    _judge_rows(monkeypatch, rows_a, rows_b, calls)

    tx.judge("a", "b", workers=2)

    # Only the pair both sides answered reaches the judge, in both orders.
    assert sorted(calls) == [("both", "A wins"), ("both", "B loses")]
    verdicts = {v["id"]: v for v in json.loads((tmp_path / "a__vs__b.json").read_text())}
    assert verdicts["both"]["winner"] == "a" and "scores" in verdicts["both"]
    assert verdicts["a-only"] == {"id": "a-only", "kind": "general", "winner": "a", "auto_win": True,
                                  "reason": "b returned the synthesis fallback"}
    assert verdicts["b-only"]["winner"] == "b" and verdicts["b-only"]["reason"] == "a failed"
    assert verdicts["neither"]["winner"] == "both_failed" and verdicts["neither"]["both_failed"]
    out = capsys.readouterr().out
    assert "a: wins 2 (incl. 1 auto-wins)" in out
    assert "b: wins 1 (incl. 1 auto-wins)" in out
    assert "both failed: 1" in out
    assert "4/4 decided, 1 judged" in out


def test_judge_refuses_runs_that_asked_different_questions(monkeypatch):
    calls: list = []
    _judge_rows(monkeypatch, [_row("x", [])], [_row("x", [], question="Zinc for sleep?")], calls)

    with pytest.raises(SystemExit, match="Question text differs between a and b for: q1"):
        tx.judge("a", "b", workers=1)
    assert calls == []
