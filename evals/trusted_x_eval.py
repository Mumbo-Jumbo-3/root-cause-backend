"""Answer-quality evals for trusted-X research: run questions through a build, audit, judge.

A standalone script (not part of the package) so the same file can drive any checkout of
the backend, including the Grok build this replaced. Put that checkout's `src` first on
PYTHONPATH to run it:

    # Each run writes evals/results/<label>.jsonl (answers, citations, sources, cost,
    # retrieval stats and deterministic invariants) and prints the invariants.
    uv run --env-file .env python evals/trusted_x_eval.py run --label data-hub
    uv run --env-file .env python evals/trusted_x_eval.py run --label data-hub-heldout --split heldout
    PYTHONPATH=/path/to/old/checkout/src uv run --env-file .env \\
        python evals/trusted_x_eval.py run --label grok

    # Builds that fetch cited posts from X's syndication API (before broad-X fetching was
    # removed) may get a 403 on this network: set DATA_HUB_DATABASE_URL so they read the
    # posts' text from Data Hub instead.

    # Invariants for a saved run, no API calls.
    uv run python evals/trusted_x_eval.py summary data-hub

    # Tier 2: reference-free defect audit of each answer (claude-sonnet-5-5);
    # writes <label>__audit.json.
    uv run --env-file .env python evals/trusted_x_eval.py audit data-hub

    # Tier 3: blind pairwise judgement, each pair judged in both orders (claude-opus-5-5);
    # writes <a>__vs__<b>.json.
    uv run --env-file .env python evals/trusted_x_eval.py judge grok data-hub

`dev` (trusted_x_questions.json) is the set prompts are tuned on; `heldout`
(trusted_x_heldout.json) is only run to check that a change generalises. Every run spends
real API credit (Claude, Voyage, Data Hub, and Grok when the gate falls back): about
$0.05-0.15 a question, plus a few cents a question to audit and about $0.10 to judge.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPLITS = {"dev": HERE / "trusted_x_questions.json", "heldout": HERE / "trusted_x_heldout.json"}
RESULTS = HERE / "results"
AUDIT_MODEL = "claude-sonnet-5-5"
JUDGE_MODEL = "claude-opus-5-5"
X_CHANNELS = {
    "x-trusted": "trusted_search_findings",
    "x-womens": "womens_health_search_findings",
    "x-broad": "unrestricted_search_findings",
}


# ---- run ------------------------------------------------------------------------------


def _norm(text: str) -> str:
    return " ".join(re.sub(r"https?://\S+|@\w+", " ", text).lower().split())


def _citable_texts(state: dict) -> dict[str, list[str]]:
    """Evidence ID -> the texts Claude could cite in that document (see trace.py)."""
    texts: dict[str, list[str]] = {}
    for prefix, key in X_CHANNELS.items():
        for idx, finding in enumerate(state.get(key) or [], start=1):
            posts = [p for p in finding.get("posts") or [] if isinstance(p, dict)]
            texts[f"{prefix}-{idx}"] = [f"@{p.get('handle')}: {p.get('text')}" for p in posts] or [
                str(finding.get("claim") or "")
            ]
    return texts


def _post_stats(findings: list[dict]) -> dict:
    posts = [p for f in findings for p in f.get("posts") or [] if isinstance(p, dict)]
    handles = [str(p.get("handle") or "").lower() for p in posts]
    keys = [_norm(str(p.get("text") or ""))[:240] for p in posts]
    top_share = max((handles.count(h) for h in set(handles)), default=0) / max(len(handles), 1)
    return {
        "posts": len(posts),
        "creators": len(set(handles)),
        "top_creator_share": round(top_share, 2),
        "duplicate_posts": len(keys) - len(set(keys)),
        "posts_with_context": sum(bool(p.get("context")) for p in posts),
    }


def run_one(graph, item: dict) -> dict:
    from langchain_core.messages import HumanMessage

    from health_agent.pricing import price_usage

    started = time.perf_counter()
    try:
        state = graph.invoke(
            {"messages": [HumanMessage(content=item["question"])], "research_only": True}
        )
    except Exception as exc:  # A failed question is recorded, not fatal to the run.
        return {**item, "error": f"{type(exc).__name__}: {exc}"}
    elapsed = time.perf_counter() - started
    answer = state["messages"][-1]
    citations = answer.additional_kwargs.get("citations") or []
    citable = _citable_texts(state)
    x_citations = [c for c in citations if str(c["evidence_id"]).startswith(("x-trusted", "x-womens"))]
    # A citation on trusted X whose quote isn't in the creator's own words credits them for
    # someone else's (e.g. the post they replied to). Must be zero.
    off_own_words = [
        c for c in x_citations
        if not any(_norm(c["quote"]) in _norm(t) for t in citable.get(c["evidence_id"], []))
    ]
    findings = [
        *(state.get("trusted_search_findings") or []),
        *(state.get("womens_health_search_findings") or []),
    ]
    # The public sources the API returns, raw, so later judge presentations can use them.
    answer_sources = state.get("answer_sources") or []
    titles = _source_titles(answer_sources)
    row = {
        **item,
        "answer": answer.content if isinstance(answer.content, str) else str(answer.content),
        "citations": [
            {
                "evidence_id": c["evidence_id"],
                "source": titles.get(c["quote"].strip()),
                "quote": c["quote"],
                "offset": c["offset"],
            }
            for c in citations
        ],
        "answer_sources": answer_sources,
        "creator_weights": state.get("creator_weights") or [],
        "seconds": round(elapsed, 1),
        "upstream_cost_usd": price_usage(state.get("usage_records") or [])[
            "upstream_cost_micro_usd"
        ] / 1e6,
        "statuses": {
            k: state.get(f"{k}_status")
            for k in ("trusted_search", "womens_health_search", "unrestricted_search", "rag")
        },
        "sufficient": state.get("sufficient"),
        "trusted_posts": _post_stats(findings),
        "x_citations": len(x_citations),
        "citations_off_creator_words": len(off_own_words),
        "creators_credited": len(state.get("creator_weights") or []),
    }
    return {**row, **invariants(row)}


def _posts_from_data_hub(database_url: str) -> None:
    """Serve X post text from Data Hub's copy instead of X's syndication API.

    Syndication refuses some networks (403 for every post), which silently strips post text
    from every Grok-cited finding. Older builds read posts through `x_posts.fetch_posts`, so
    patching it gives them the same, complete post text. Current builds never fetch posts.
    """
    import psycopg

    try:
        from health_agent import x_posts
    except ImportError:  # Removed once broad-X posts stopped being fetched.
        return

    def fetch_posts(urls: list[str]) -> list:
        ids = {x_posts.tweet_status_id(url): url for url in urls}
        ids.pop(None, None)
        with psycopg.connect(database_url) as conn:
            rows = conn.execute(
                "SELECT tweet_id, author_handle, author_x_user_id, text FROM tweets "
                "WHERE tweet_id = ANY(%s)",
                (list(ids),),
            ).fetchall()
        return [
            x_posts.Post(url=ids[tid], handle=handle, text=text, x_user_id=user_id)
            for tid, handle, user_id, text in rows
        ]

    x_posts.fetch_posts = fetch_posts


def run(label: str, workers: int, only: list[str] | None, questions: Path) -> None:
    import os

    from health_agent.config import get_settings
    from health_agent.graph import build_graph

    if url := os.environ.get("DATA_HUB_DATABASE_URL"):
        _posts_from_data_hub(url)

    items = json.loads(questions.read_text())
    if only:
        if missing := set(only) - {i["id"] for i in items}:
            sys.exit(f"Not in {questions.name}: {', '.join(sorted(missing))}")
        items = [i for i in items if i["id"] in only]
    graph = build_graph(get_settings())
    import health_agent

    source = Path(health_agent.__file__).resolve().parent
    commit = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "--short", "HEAD"],
        capture_output=True, text=True,
    ).stdout.strip()
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{label}.jsonl"
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(lambda item: run_one(graph, item), items))
    with out.open("w") as fh:
        for row in rows:
            fh.write(json.dumps({"label": label, "commit": commit, **row}) + "\n")
    summarize(rows, label, commit)
    print(f"wrote {out}")


def summarize(rows: list[dict], label: str, commit: str = "") -> None:
    ok = [r for r in rows if "error" not in r]
    print(f"\n== {label} {commit}: {len(ok)}/{len(rows)} answered")
    for r in rows:
        if "error" in r:
            print(f"  ERROR {r['id']}: {r['error'][:200]}")
    if not ok:
        return
    inv = invariant_summary(rows)

    def mean(f):
        return round(statistics.mean(f(r) for r in ok), 3)

    print(f"  seconds (mean / p90): {inv['mean_seconds']} / {inv['p90_seconds']}")
    print(f"  upstream cost / question: ${inv['mean_upstream_cost_usd']}")
    print(f"  trusted X posts: {mean(lambda r: r['trusted_posts']['posts'])}  creators: "
          f"{mean(lambda r: r['trusted_posts']['creators'])}  top-creator share: "
          f"{mean(lambda r: r['trusted_posts']['top_creator_share'])}  duplicates: "
          f"{mean(lambda r: r['trusted_posts']['duplicate_posts'])}")
    print(f"  X citations: {inv['mean_x_citations']}  creators credited: "
          f"{inv['mean_creators_credited']}  citations off creator's words: "
          f"{inv['citations_off_creator_words']} (must be 0)")
    print(f"  words (median / mean): {inv['median_words']} / {inv['mean_words']}  "
          f"uncited sentence rate: {inv['uncited_sentence_rate']}  vague attributions: "
          f"{inv['vague_attribution_count']} in {inv['answers_with_vague_attribution']} answers")
    print(f"  Grok fallback ran: {inv['grok_fallbacks']}/{len(ok)} "
          f"(rate {inv['grok_fallback_rate']})")


# ---- invariants -----------------------------------------------------------------------
# Deterministic checks on a saved answer. Computed when a run is saved, and again from any
# saved row (older runs included) whenever a run is summarised or audited.

VAGUE_ATTRIBUTION = re.compile(
    r"\b(?:one|a|another|some|several)\s+(?:creators?|experts?)\b", re.IGNORECASE
)
# Headings, bold-only lines and short lead-ins ("What to do:") carry no claims.
_HEADING = re.compile(r"^\s*(?:#{1,6}\s|\*\*[^*]+\*\*:?\s*$|[^.!?]{1,80}:\s*$)")
_LIST_MARKER = re.compile(r"^\s*(?:[-*+>]|\d+[.)])\s+")
# A sentence ends at ., ! or ? (plus any closing quote, bracket or markdown) followed by
# whitespace, or at the end of its line. Common abbreviations don't end one.
_CLOSE = r"[\"'”’)\]*_]*"
_WORD = rf"(?:\b(?:Dr|Mr|Mrs|Ms|Prof|St|vs|approx|e\.g|i\.e)\.|[^.!?]|[.!?](?!{_CLOSE}(?:\s|$)))"
_SENTENCE = re.compile(rf"(?=\S){_WORD}+(?:[.!?]{_CLOSE}(?=\s|$)|$)|[.!?]{_CLOSE}(?=\s|$)")
MIN_SENTENCE_WORDS = 6


def _sentence_spans(answer: str) -> list[tuple[int, int, bool]]:
    """(start, end, substantive) for each sentence and heading, in order."""
    spans = []
    for line in re.finditer(r"[^\n]+", answer):
        text, base = line.group(), line.start()
        if _HEADING.match(text):
            spans.append((base, line.end(), False))
            continue
        marker = _LIST_MARKER.match(text)
        for m in _SENTENCE.finditer(text, marker.end() if marker else 0):
            words = len(m.group().split())
            spans.append((base + m.start(), base + m.end(), words >= MIN_SENTENCE_WORDS))
    return spans


def uncited_sentence_rate(row: dict) -> float | None:
    """Share of substantive prose sentences with no citation; None without citation offsets.

    A citation's offset is where its cited text block ends, so it belongs to the sentence
    it falls in, or to the one before when it lands in the whitespace after that sentence.
    A block that spans several sentences credits only the last: the rate errs high.
    """
    cites = row.get("citations") or []
    if any("offset" not in c for c in cites):
        return None
    offsets = sorted(c["offset"] for c in cites)
    spans = _sentence_spans(row["answer"])
    starts = [start for start, _, _ in spans[1:]] + [len(row["answer"]) + 1]
    scored = [
        any(start < o <= next_start for o in offsets)
        for (start, _, substantive), next_start in zip(spans, starts)
        if substantive
    ]
    return round(scored.count(False) / len(scored), 3) if scored else 0.0


def invariants(row: dict) -> dict:
    return {
        "uncited_sentence_rate": uncited_sentence_rate(row),
        "vague_attribution_count": len(VAGUE_ATTRIBUTION.findall(row["answer"])),
        "word_count": len(row["answer"].split()),
        "grok_fallback": (row.get("statuses") or {}).get("unrestricted_search")
        not in (None, "skipped"),
    }


def invariant_summary(rows: list[dict]) -> dict:
    ok = [{**r, **invariants(r)} for r in rows if "error" not in r]
    if not ok:
        return {"answered": 0, "questions": len(rows)}

    def mean(key: str, digits: int = 3):
        return round(statistics.mean(r[key] for r in ok), digits)

    rates = [r["uncited_sentence_rate"] for r in ok if r["uncited_sentence_rate"] is not None]
    seconds = sorted(r["seconds"] for r in ok)
    return {
        "answered": len(ok),
        "questions": len(rows),
        "citations_off_creator_words": sum(r.get("citations_off_creator_words", 0) for r in ok),
        "uncited_sentence_rate": round(statistics.mean(rates), 3) if rates else None,
        "vague_attribution_count": sum(r["vague_attribution_count"] for r in ok),
        "answers_with_vague_attribution": sum(r["vague_attribution_count"] > 0 for r in ok),
        "median_words": statistics.median(r["word_count"] for r in ok),
        "mean_words": mean("word_count", 1),
        "mean_seconds": mean("seconds", 1),
        "p90_seconds": seconds[int(0.9 * (len(seconds) - 1))],
        "mean_upstream_cost_usd": mean("upstream_cost_usd"),
        "mean_creators_credited": mean("creators_credited", 2),
        "mean_x_citations": mean("x_citations", 1),
        "grok_fallbacks": sum(r["grok_fallback"] for r in ok),
        "grok_fallback_rate": round(sum(r["grok_fallback"] for r in ok) / len(ok), 3),
    }


# ---- judge ----------------------------------------------------------------------------

JUDGE_SYSTEM = """You compare two answers to the same health question from a research assistant
whose job is to answer from a curated archive and a set of trusted health creators on X.
Numbers in brackets mark citations, and each answer lists the excerpts they point to. In the
app, readers can open a number to see its source and creator. You don't know which system wrote which.

Score each answer 1-10 on:
- accuracy: correct, safe, no overclaiming; uncertainty and risks stated where they matter
- usefulness: specific, practical guidance that answers what was actually asked
- grounding: claims are backed by the cited excerpts; the excerpts are what the named
  creators themselves said, not something they were replying to or quoting
- perspectives: where creators or sources agree or disagree, the answer says so fairly
- readability: a smart non-expert can quickly find the answer, follow it and act on it

The assistant must say only what its sources say. A claim no cited excerpt supports counts
against grounding even if true, safety warnings included, and earns no credit elsewhere. Don't
mark an answer down for leaving out a risk that none of its excerpts mention.

Then pick the better answer overall ("A", "B" or "tie"). Length and citation count are not
quality in themselves: prefer the answer a careful, informed reader would rather receive."""


def _judge_models():
    from pydantic import BaseModel, Field

    class Scores(BaseModel):
        accuracy: int = Field(ge=1, le=10)
        usefulness: int = Field(ge=1, le=10)
        grounding: int = Field(ge=1, le=10)
        perspectives: int = Field(ge=1, le=10)
        readability: int = Field(ge=1, le=10)

    class Verdict(BaseModel):
        a: Scores
        b: Scores
        better: str = Field(pattern="^(A|B|tie)$")
        reason: str

    return Verdict


def _source_titles(answer_sources: list[dict]) -> dict[str, str]:
    """Quote -> the public source title the API showed for it."""
    return {
        str(q).strip(): s["title"]
        for s in answer_sources
        if s.get("title")
        for q in s.get("quotes") or []
    }


def _citation_sources(row: dict) -> list[str | None]:
    """Each citation's source title: saved on the citation, else looked up in answer_sources.

    Runs before titles-v1 saved neither.
    """
    titles = _source_titles(row.get("answer_sources") or [])
    return [c.get("source") or titles.get(c["quote"].strip()) for c in row["citations"]]


def _present(row: dict) -> str:
    """The answer with [n] markers where the app shows citation chips, then the excerpts."""
    answer, cites = row["answer"], row["citations"]
    excerpts = "\n".join(
        f"[{n}] " + (f'{source}: "{c["quote"]}"' if source else c["quote"])
        for n, (c, source) in enumerate(zip(cites, _citation_sources(row)), 1)
    ) or "(none)"
    # Insert from the end so earlier offsets stay valid. Older runs saved no offsets.
    for n, c in reversed(list(enumerate(cites, 1))):
        if "offset" in c:
            answer = f"{answer[:c['offset']]}[{n}]{answer[c['offset']:]}"
    return f"{answer}\n\nCited excerpts:\n{excerpts}"


def judge_pair(client, verdict_model, question: str, first: dict, second: dict):
    response = client.messages.parse(
        model=JUDGE_MODEL,
        max_tokens=16000,
        output_config={"effort": "high"},
        system=JUDGE_SYSTEM,
        messages=[{
            "role": "user",
            "content": f"Question: {question}\n\n<answer_a>\n{_present(first)}\n</answer_a>\n\n"
                       f"<answer_b>\n{_present(second)}\n</answer_b>",
        }],
        output_format=verdict_model,
    )
    if response.stop_reason == "refusal" or response.parsed_output is None:
        return None
    return response.parsed_output


def load_rows(label: str) -> list[dict]:
    with (RESULTS / f"{label}.jsonl").open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def check_title_parity(runs: dict) -> None:
    """A judge shown source titles for one side only would score its grounding unfairly."""
    titled = {
        label: any(any(_citation_sources(r)) for r in rows if "error" not in r)
        for label, rows in runs.items()
    }
    if len(set(titled.values())) > 1:
        sys.exit(f"Only one run saved source titles {titled}; rerun the other so they compare fairly.")


def judge(label_a: str, label_b: str, workers: int) -> None:
    import anthropic

    rows_a = {r["id"]: r for r in load_rows(label_a)}
    rows_b = {r["id"]: r for r in load_rows(label_b)}
    ids = [i for i in rows_a if i in rows_b and "error" not in rows_a[i] and "error" not in rows_b[i]]
    check_title_parity({label_a: rows_a.values(), label_b: rows_b.values()})
    client = anthropic.Anthropic()
    verdict_model = _judge_models()

    def both_orders(qid: str) -> dict:
        a, b = rows_a[qid], rows_b[qid]
        forward = judge_pair(client, verdict_model, a["question"], a, b)
        backward = judge_pair(client, verdict_model, a["question"], b, a)
        if forward is None or backward is None:
            return {"id": qid, "error": "judge refused or returned nothing"}
        # Map the swapped order back so "a" always means label_a.
        votes = [forward.better, {"A": "B", "B": "A", "tie": "tie"}[backward.better]]
        winner = votes[0] if votes[0] == votes[1] else "tie"  # Disagreeing orders = tie.
        return {
            "id": qid,
            "kind": a.get("kind"),
            "winner": {"A": label_a, "B": label_b, "tie": "tie"}[winner],
            "scores": {
                label_a: [forward.a.model_dump(), backward.b.model_dump()],
                label_b: [forward.b.model_dump(), backward.a.model_dump()],
            },
            "reasons": [forward.reason, backward.reason],
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        verdicts = list(pool.map(both_orders, ids))
    out = RESULTS / f"{label_a}__vs__{label_b}.json"
    out.write_text(json.dumps(verdicts, indent=1))

    done = [v for v in verdicts if "error" not in v]
    print(f"\n== {label_a} vs {label_b}: {len(done)}/{len(ids)} judged ({JUDGE_MODEL}, both orders)")
    for label in (label_a, label_b):
        means = {
            k: round(statistics.mean(s[k] for v in done for s in v["scores"][label]), 2)
            for k in ("accuracy", "usefulness", "grounding", "perspectives", "readability")
        }
        print(f"  {label}: wins {sum(v['winner'] == label for v in done)}  mean scores {means}")
    print(f"  ties: {sum(v['winner'] == 'tie' for v in done)}")
    for kind in sorted({v["kind"] for v in done}):
        subset = [v for v in done if v["kind"] == kind]
        tally = ", ".join(
            f"{name} {sum(v['winner'] == name for v in subset)}" for name in (label_a, label_b, "tie")
        )
        print(f"    {kind}: {tally}")
    print(f"wrote {out}")


# ---- audit ----------------------------------------------------------------------------

AUDIT_SYSTEM = """You audit one answer to a health question from a research assistant whose job
is to answer only from a curated archive and a set of trusted health creators on X. Numbers in
brackets mark citations, and the answer is followed by the excerpts they point to, each with
its source.

The assistant must say only what its sources say. A claim no cited excerpt supports is a
defect even if it is true, safety warnings included. Report:
- ungrounded_claims: every specific factual, dosing, timing or safety claim in the answer that
  none of its cited excerpts supports, each as a short quote or close paraphrase from the
  answer. Leave out framing, hedges, and statements that the sources don't cover something.
  List a claim only if you judge it unsupported, never one you then excuse. Empty if every
  such claim is supported.
- answered_question: the answer directly answers what was asked.
- conflicts_handled: where the excerpts disagree on what was asked, the answer says so and
  names who holds each side fairly. True if they don't disagree.
- notes: one sentence on the most important problem, or empty if there is none."""


def _audit_model():
    from pydantic import BaseModel

    class Audit(BaseModel):
        ungrounded_claims: list[str]
        answered_question: bool
        conflicts_handled: bool
        notes: str

    return Audit


def audit_one(client, audit_model, model: str, row: dict) -> dict:
    head = {"id": row["id"], "kind": row.get("kind"), "question": row["question"]}
    response = client.messages.parse(
        model=model,
        max_tokens=16000,
        output_config={"effort": "high"},
        system=AUDIT_SYSTEM,
        messages=[{
            "role": "user",
            "content": f"Question: {row['question']}\n\n<answer>\n{_present(row)}\n</answer>",
        }],
        output_format=audit_model,
    )
    if response.stop_reason == "refusal" or response.parsed_output is None:
        return {**head, "error": f"auditor returned nothing (stop_reason={response.stop_reason})"}
    return {**head, **response.parsed_output.model_dump()}


def audit_summary(audits: list[dict], worst: int = 5) -> dict:
    done = [a for a in audits if "error" not in a]
    if not done:
        return {"audited": 0, "errors": len(audits)}
    counts = [len(a["ungrounded_claims"]) for a in done]
    ranked = sorted(done, key=lambda a: -len(a["ungrounded_claims"]))
    return {
        "audited": len(done),
        "errors": len(audits) - len(done),
        "answered_question_rate": round(sum(a["answered_question"] for a in done) / len(done), 3),
        "conflicts_handled_rate": round(sum(a["conflicts_handled"] for a in done) / len(done), 3),
        "zero_ungrounded_rate": round(counts.count(0) / len(done), 3),
        "ungrounded_claims_total": sum(counts),
        "ungrounded_claims_mean": round(statistics.mean(counts), 2),
        "worst": [
            {"id": a["id"], "ungrounded_claims": a["ungrounded_claims"], "notes": a["notes"]}
            for a in ranked[:worst]
            if a["ungrounded_claims"]
        ],
    }


def audit(label: str, model: str, workers: int, only: list[str] | None) -> None:
    import anthropic

    rows = load_rows(label)
    if only:
        rows = [r for r in rows if r["id"] in only]
    answered = [r for r in rows if "error" not in r]
    client = anthropic.Anthropic()
    audit_model = _audit_model()

    def one(row: dict) -> dict:
        try:
            return audit_one(client, audit_model, model, row)
        except Exception as exc:  # A failed audit is recorded, not fatal to the run.
            return {"id": row["id"], "kind": row.get("kind"), "error": f"{type(exc).__name__}: {exc}"}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        audits = list(pool.map(one, answered))
    summary = {"invariants": invariant_summary(rows), "audit": audit_summary(audits)}
    out = RESULTS / f"{label}__audit.json"
    out.write_text(json.dumps({"label": label, "model": model, "summary": summary, "audits": audits}, indent=1))

    summarize(rows, label, rows[0].get("commit", "") if rows else "")
    agg = summary["audit"]
    print(f"\n== audit {label}: {agg['audited']}/{len(answered)} audited ({model})")
    for a in audits:
        if "error" in a:
            print(f"  ERROR {a['id']}: {a['error'][:200]}")
    if agg["audited"]:
        print(f"  answered question: {agg['answered_question_rate']}  conflicts handled: "
              f"{agg['conflicts_handled_rate']}  zero ungrounded: {agg['zero_ungrounded_rate']}")
        print(f"  ungrounded claims: {agg['ungrounded_claims_total']} total, "
              f"{agg['ungrounded_claims_mean']} per answer")
        for w in agg["worst"]:
            print(f"  {w['id']}: {len(w['ungrounded_claims'])} ungrounded")
            for claim in w["ungrounded_claims"]:
                print(f"    - {claim[:200]}")
        flagged = [a for a in audits if "error" not in a and not (a["answered_question"] and a["conflicts_handled"])]
        for a in flagged:
            print(f"  {a['id']}: answered={a['answered_question']} conflicts={a['conflicts_handled']} "
                  f"{a['notes'][:200]}")
    print(f"wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run")
    run_p.add_argument("--label", required=True)
    run_p.add_argument("--workers", type=int, default=4)
    run_p.add_argument("--only", nargs="*", help="question ids to run")
    run_p.add_argument("--split", choices=sorted(SPLITS), default="dev")
    run_p.add_argument("--questions", type=Path, help="question file; overrides --split")
    audit_p = sub.add_parser("audit")
    audit_p.add_argument("label")
    audit_p.add_argument("--model", default=AUDIT_MODEL)
    audit_p.add_argument("--workers", type=int, default=6)
    audit_p.add_argument("--only", nargs="*", help="question ids to audit")
    judge_p = sub.add_parser("judge")
    judge_p.add_argument("label_a")
    judge_p.add_argument("label_b")
    judge_p.add_argument("--workers", type=int, default=4)
    summary_p = sub.add_parser("summary")
    summary_p.add_argument("label")
    args = parser.parse_args()
    if args.command == "run":
        run(args.label, args.workers, args.only, args.questions or SPLITS[args.split])
    elif args.command == "audit":
        audit(args.label, args.model, args.workers, args.only)
    elif args.command == "judge":
        judge(args.label_a, args.label_b, args.workers)
    else:
        summarize(load_rows(args.label), args.label)


if __name__ == "__main__":
    sys.exit(main())
