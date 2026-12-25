"""Head-to-head eval for trusted-X research: run questions through a build, then judge pairs.

A standalone script (not part of the package) so the same file can drive any checkout of
the backend, including the Grok build this replaced. Put that checkout's `src` first on
PYTHONPATH to run it:

    # Each run writes evals/results/<label>.jsonl (answers, citations, cost, retrieval stats).
    uv run --env-file .env python evals/trusted_x_eval.py run --label data-hub
    PYTHONPATH=/path/to/old/checkout/src uv run --env-file .env \\
        python evals/trusted_x_eval.py run --label grok

    # Builds that fetch cited posts from X's syndication API (before broad-X fetching was
    # removed) may get a 403 on this network: set DATA_HUB_DATABASE_URL so they read the
    # posts' text from Data Hub instead.

    # Blind pairwise judgement, each pair judged in both orders; writes <a>__vs__<b>.json.
    uv run --env-file .env python evals/trusted_x_eval.py judge grok data-hub

Every run spends real API credit (Claude, Voyage, Data Hub, and Grok when the gate falls
back): about $0.05-0.15 a question, plus about $0.10 a question to judge.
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
QUESTIONS = HERE / "trusted_x_questions.json"
RESULTS = HERE / "results"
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
    # The source title the API returns for each citation, so the judge can check attribution.
    titles = {q: s["title"] for s in state.get("answer_sources") or [] for q in s["quotes"]}
    return {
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


def run(label: str, workers: int, only: list[str] | None) -> None:
    import os

    from health_agent.config import get_settings
    from health_agent.graph import build_graph

    if url := os.environ.get("DATA_HUB_DATABASE_URL"):
        _posts_from_data_hub(url)

    items = json.loads(QUESTIONS.read_text())
    if only:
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

    def mean(f):
        return round(statistics.mean(f(r) for r in ok), 3)

    print(f"  seconds (mean / p90): {mean(lambda r: r['seconds'])} / "
          f"{sorted(r['seconds'] for r in ok)[int(0.9 * (len(ok) - 1))]}")
    print(f"  upstream cost / question: ${mean(lambda r: r['upstream_cost_usd'])}")
    print(f"  trusted X posts: {mean(lambda r: r['trusted_posts']['posts'])}  creators: "
          f"{mean(lambda r: r['trusted_posts']['creators'])}  top-creator share: "
          f"{mean(lambda r: r['trusted_posts']['top_creator_share'])}  duplicates: "
          f"{mean(lambda r: r['trusted_posts']['duplicate_posts'])}")
    print(f"  X citations: {mean(lambda r: r['x_citations'])}  creators credited: "
          f"{mean(lambda r: r['creators_credited'])}  citations off creator's words: "
          f"{sum(r['citations_off_creator_words'] for r in ok)}")
    print(f"  Grok fallback ran: "
          f"{sum(r['statuses'].get('unrestricted_search') not in (None, 'skipped') for r in ok)}"
          f"/{len(ok)}")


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


def _present(row: dict) -> str:
    """The answer with [n] markers where the app shows citation chips, then the excerpts."""
    answer, cites = row["answer"], row["citations"]
    # Older runs saved no source titles.
    excerpts = "\n".join(
        f"[{n}] " + (f'{c["source"]}: "{c["quote"]}"' if c.get("source") else c["quote"])
        for n, c in enumerate(cites, 1)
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


def judge(label_a: str, label_b: str, workers: int) -> None:
    import anthropic

    rows_a = {r["id"]: r for r in map(json.loads, (RESULTS / f"{label_a}.jsonl").open())}
    rows_b = {r["id"]: r for r in map(json.loads, (RESULTS / f"{label_b}.jsonl").open())}
    ids = [i for i in rows_a if i in rows_b and "error" not in rows_a[i] and "error" not in rows_b[i]]
    # A judge shown source titles for one side only would score its grounding unfairly.
    titled = {
        label: any(c.get("source") for r in rows.values() for c in r.get("citations", []))
        for label, rows in ((label_a, rows_a), (label_b, rows_b))
    }
    if len(set(titled.values())) > 1:
        sys.exit(f"Only one run saved source titles {titled}; rerun the other so they compare fairly.")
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run")
    run_p.add_argument("--label", required=True)
    run_p.add_argument("--workers", type=int, default=4)
    run_p.add_argument("--only", nargs="*", help="question ids to run")
    judge_p = sub.add_parser("judge")
    judge_p.add_argument("label_a")
    judge_p.add_argument("label_b")
    judge_p.add_argument("--workers", type=int, default=4)
    summary_p = sub.add_parser("summary")
    summary_p.add_argument("label")
    args = parser.parse_args()
    if args.command == "run":
        run(args.label, args.workers, args.only)
    elif args.command == "judge":
        judge(args.label_a, args.label_b, args.workers)
    else:
        summarize([json.loads(line) for line in (RESULTS / f"{args.label}.jsonl").open()], args.label)


if __name__ == "__main__":
    sys.exit(main())
