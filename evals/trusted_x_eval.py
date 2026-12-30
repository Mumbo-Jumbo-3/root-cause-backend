"""Answer-quality evals for trusted-X research: run questions through a build, audit, judge.

A standalone script (not part of the package) so the same file can drive any checkout of
the backend, including the Grok build this replaced. Put that checkout's `src` first on
PYTHONPATH to run it:

    # Each run writes evals/results/<label>.jsonl a row at a time as questions finish
    # (answers, citations, sources, raw usage records, per-node telemetry, TTFT, retrieval
    # stats and deterministic invariants), then prints the invariants. It refuses to
    # overwrite an existing label unless --force is passed.
    # Use --workers 1 for clean serial latency benchmarks and --save-evidence to write a
    # sidecar evals/results/<label>__evidence.jsonl of each answered question's
    # pre-synthesis evidence.
    uv run --env-file .env python evals/trusted_x_eval.py run --label baseline-dev --workers 1 --save-evidence
    uv run --env-file .env python evals/trusted_x_eval.py run --label baseline-heldout --split heldout --workers 1 --save-evidence
    PYTHONPATH=/path/to/old/checkout/src uv run --env-file .env \\
        python evals/trusted_x_eval.py run --label grok

    # Builds that fetch cited posts from X's syndication API (before broad-X fetching was
    # removed) may get a 403 on this network: set DATA_HUB_DATABASE_URL so they read the
    # posts' text from Data Hub instead.

    # Synthesis only, over saved evidence snapshots (retrieval, gate and fallback held
    # fixed): measures a synthesis change for about $0.07 a question, then audit/judge it.
    uv run --env-file .env python evals/trusted_x_eval.py replay --label rp-x --thinking adaptive --effort high

    # Invariants for a saved run, no API calls.
    uv run python evals/trusted_x_eval.py summary data-hub

    # Tier 2: reference-free defect audit of each answer (claude-sonnet-5-5);
    # writes <label>__audit.json.
    uv run --env-file .env python evals/trusted_x_eval.py audit data-hub

    # Tier 3: blind pairwise judgement, each pair judged in both orders (claude-opus-5-5);
    # writes <a>__vs__<b>.json. A question only one run answered is that run's win, unjudged.
    uv run --env-file .env python evals/trusted_x_eval.py judge grok data-hub

`dev` (trusted_x_questions.json) is the set prompts are tuned on; `heldout`
(trusted_x_heldout.json) is only run to check that a change generalises. Every run spends
real API credit (Claude, Voyage, Data Hub, and Grok when the gate falls back): about
$0.05-0.15 a question, plus a few cents a question to audit and about $0.10 to judge.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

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
SYNTHESIS_NODE = "claude_synthesize"
GATE_NODE = "sufficiency_gate"


# ---- run ------------------------------------------------------------------------------


def _is_answered(row: dict) -> bool:
    """True for completed, non-fallback answers. Older rows without synthesis_ok default True."""
    return "error" not in row and row.get("synthesis_ok", True) is not False


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _has_text_token(content: object) -> bool:
    if isinstance(content, str):
        return bool(content)
    if isinstance(content, list):
        return any(
            isinstance(block, dict) and block.get("type") == "text" and bool(block.get("text"))
            for block in content
        )
    return False


def _is_answer_token(message: object, metadata: dict | None) -> bool:
    """A streamed chunk of answer text. A whole message (a fallback answer) is not a first token."""
    from langchain_core.messages import AIMessageChunk

    metadata = metadata or {}
    return (
        isinstance(message, AIMessageChunk)
        and metadata.get("langgraph_node") == SYNTHESIS_NODE
        and "nostream" not in (metadata.get("tags") or [])
        and _has_text_token(message.content)
    )


def _capture_telemetry():
    """Run-level usage and node telemetry, kept even when a node raises.

    Builds from before run-level capture fall back to the graph state's own records.
    """
    try:
        from health_agent.metering import capture_run_telemetry
    except ImportError:
        return nullcontext(SimpleNamespace(usage_records=[], node_telemetry=[]))
    return capture_run_telemetry()


def _gate_path(node_telemetry: list[dict]) -> str | None:
    for entry in node_telemetry:
        if entry.get("node") == GATE_NODE and (path := (entry.get("meta") or {}).get("gate_path")):
            return path
    return None


def _telemetry_fields(usage_records: list[dict], node_telemetry: list[dict]) -> dict:
    """Raw usage and node telemetry plus what they add up to. Never raises on bad records."""
    from health_agent.pricing import price_usage

    fields: dict = {
        "usage_records": usage_records,
        "node_telemetry": node_telemetry,
        "gate_path": _gate_path(node_telemetry),
    }
    try:
        price = price_usage(usage_records)
    except (KeyError, TypeError, ValueError):
        return fields
    fields["upstream_cost_usd"] = price["upstream_cost_micro_usd"] / 1e6
    fields["pricing_version"] = price["pricing_version"]
    return fields


def extract_evidence_snapshot(item: dict, state: dict) -> dict:
    """Every pre-synthesis input the gate and synthesis saw for one question."""
    from health_agent.graph import build_judge_input

    docs = state.get("merged_rag_docs") or []
    return {
        "id": item["id"],
        "kind": item.get("kind"),
        "question": state.get("question") or item["question"],
        "is_womens_health": state.get("is_womens_health"),
        "target_handles": list(state.get("target_handles") or []),
        "trusted_refined_queries": list(state.get("trusted_refined_queries") or []),
        "statuses": {
            k: state.get(f"{k}_status")
            for k in (
                "trusted_search",
                "womens_health_search",
                "unrestricted_search",
                "base_rag",
                "enrich_rag",
                "rag",
            )
        },
        "gate_path": _gate_path(state.get("node_telemetry") or []),
        "gate_reason": state.get("gate_reason") or "",
        "sufficient": state.get("sufficient"),
        "merged_rag_docs": [
            {"page_content": doc.page_content, "metadata": dict(doc.metadata)}
            for doc in docs
        ],
        "trusted_search_findings": state.get("trusted_search_findings") or [],
        "womens_health_search_findings": state.get("womens_health_search_findings") or [],
        "unrestricted_search_findings": state.get("unrestricted_search_findings") or [],
        "judge_input": build_judge_input(state),
    }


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


def _answer_row(item: dict, state: dict) -> dict:
    """The answer, its citations, retrieval stats and invariants from a finished run's state."""
    answer = state["messages"][-1]
    answer_text = answer.content if isinstance(answer.content, str) else str(answer.content)
    citations = answer.additional_kwargs.get("citations") or []
    citable = _citable_texts(state)
    x_citations = [
        c for c in citations if str(c["evidence_id"]).startswith(("x-trusted", "x-womens"))
    ]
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
    synthesis_ok = bool(state["synthesis_ok"]) if "synthesis_ok" in state else bool(answer_text.strip())
    row = {
        **item,
        "answer": answer_text,
        "synthesis_ok": synthesis_ok,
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


def _run_one_with_evidence(graph, item: dict, *, save_evidence: bool = False) -> tuple[dict, dict | None]:
    """One question's row, and its evidence snapshot if asked for and it ran to an answer.

    Any failure, post-processing included, becomes an error row that keeps the usage and
    node telemetry recorded up to that point.
    """
    from langchain_core.messages import HumanMessage

    started = time.perf_counter()
    ttft_seconds: float | None = None
    state: dict | None = None
    snapshot: dict | None = None
    with _capture_telemetry() as telemetry:
        try:
            for mode, chunk in graph.stream(
                {"messages": [HumanMessage(content=item["question"])], "research_only": True},
                stream_mode=["messages", "values"],
            ):
                if mode == "messages":
                    if ttft_seconds is None and _is_answer_token(*chunk):
                        ttft_seconds = round(time.perf_counter() - started, 2)
                elif mode == "values" and isinstance(chunk, dict):
                    state = chunk
            if state is None:
                raise RuntimeError("Graph stream completed without emitting state")
            row = _answer_row(item, state)
            if save_evidence:
                snapshot = extract_evidence_snapshot(item, state)
        except Exception as exc:  # A failed question is recorded, not fatal to the run.
            row = {**item, "error": f"{type(exc).__name__}: {exc}", "synthesis_ok": False}
            snapshot = None
    state = state or {}
    row.update(_telemetry_fields(
        telemetry.usage_records or state.get("usage_records") or [],
        telemetry.node_telemetry or state.get("node_telemetry") or [],
    ))
    row["seconds"] = round(time.perf_counter() - started, 1)
    row["ttft_seconds"] = ttft_seconds
    return row, snapshot


def run_one(graph, item: dict) -> dict:
    row, _ = _run_one_with_evidence(graph, item)
    return row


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


def run(
    label: str,
    workers: int,
    only: list[str] | None,
    questions: Path,
    *,
    kinds: list[str] | None = None,
    save_evidence: bool = False,
    force: bool = False,
) -> None:
    import os

    from health_agent.config import get_settings
    from health_agent.graph import build_graph
    from health_agent.pricing import unpriced_models

    if workers < 1:
        sys.exit("--workers must be >= 1")

    items = json.loads(questions.read_text())
    if kinds:
        valid_kinds = {i.get("kind") for i in items}
        if unknown := set(kinds) - valid_kinds:
            sys.exit(f"Unknown --kind for {questions.name}: {', '.join(sorted(unknown))}")
        items = [i for i in items if i.get("kind") in kinds]
    if only:
        if missing := set(only) - {i["id"] for i in items}:
            sys.exit(f"Not in {questions.name}: {', '.join(sorted(missing))}")
        items = [i for i in items if i["id"] in only]

    out = RESULTS / f"{label}.jsonl"
    ev_out = RESULTS / f"{label}__evidence.jsonl"
    targets = [out, ev_out] if save_evidence else [out]
    if not force and (existing := [p.name for p in targets if p.exists()]):
        sys.exit(f"Refusing to overwrite {', '.join(existing)}; pick a new --label or pass --force.")
    # Every question's cost must be known before any money is spent on it.
    settings = get_settings()
    if unpriced := unpriced_models(settings):
        sys.exit(f"No price for configured models: {', '.join(unpriced)}")

    if url := os.environ.get("DATA_HUB_DATABASE_URL"):
        _posts_from_data_hub(url)
    graph = build_graph(settings)
    import health_agent

    source = Path(health_agent.__file__).resolve().parent
    commit = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "--short", "HEAD"],
        capture_output=True, text=True,
    ).stdout.strip()
    RESULTS.mkdir(exist_ok=True)
    total = len(items)
    rows: list[dict] = []

    def record_result(idx: int, row: dict, snapshot: dict | None, rows_fh, evidence_fh) -> None:
        rows.append(row)
        _print_progress(idx, total, row)
        rows_fh.write(json.dumps({"label": label, "commit": commit, "workers": workers, **row}) + "\n")
        rows_fh.flush()
        if evidence_fh is not None and snapshot is not None:
            evidence_fh.write(json.dumps({"label": label, "commit": commit, **snapshot}) + "\n")
            evidence_fh.flush()

    # Rows are written on this thread as each question finishes, so a crash or Ctrl-C
    # keeps every answer already paid for without running queued questions.
    with (
        out.open("w") as rows_fh,
        ev_out.open("w") if save_evidence else nullcontext() as evidence_fh,
    ):
        if workers == 1:
            for idx, item in enumerate(items, 1):
                row, snapshot = _run_one_with_evidence(graph, item, save_evidence=save_evidence)
                record_result(idx, row, snapshot, rows_fh, evidence_fh)
        else:
            pool = ThreadPoolExecutor(max_workers=workers)
            try:
                futures = {
                    pool.submit(_run_one_with_evidence, graph, item, save_evidence=save_evidence): idx
                    for idx, item in enumerate(items, 1)
                }
                for future in as_completed(futures):
                    row, snapshot = future.result()
                    record_result(futures[future], row, snapshot, rows_fh, evidence_fh)
            except KeyboardInterrupt:
                pool.shutdown(wait=False, cancel_futures=True)
                raise
            else:
                pool.shutdown(wait=True)
    summarize(rows, label, commit)
    print(f"wrote {out}")
    if save_evidence:
        print(f"wrote {ev_out}")


def _synthesis_overrides(thinking: str | None, effort: str | None) -> None:
    """Point the graph's synthesis model at another thinking mode or effort level."""
    if not thinking and not effort:
        return
    import health_agent.graph as graph_module
    from health_agent import models

    original = models.get_claude_synthesis_model

    def patched(settings):
        model = original(settings)
        updates: dict = {}
        if thinking:
            updates["thinking"] = None if thinking == "adaptive" else {"type": thinking}
        if effort:
            updates["effort"] = effort
        return model.model_copy(update=updates)

    graph_module.get_claude_synthesis_model = patched


def _replay_state(item: dict, snapshot: dict) -> tuple[dict, str]:
    """The graph state as it stood when synthesis began, and the node that had just run."""
    from langchain_core.documents import Document
    from langchain_core.messages import HumanMessage

    statuses = snapshot["statuses"]
    state = {
        "messages": [HumanMessage(content=item["question"])],
        "research_only": True,
        "route": "research",
        "question": snapshot["question"],
        "is_womens_health": bool(snapshot.get("is_womens_health")),
        "target_handles": snapshot.get("target_handles") or [],
        "trusted_refined_queries": snapshot.get("trusted_refined_queries") or [],
        **{f"{name}_status": status for name, status in statuses.items()},
        "merged_rag_docs": [Document(**doc) for doc in snapshot["merged_rag_docs"]],
        "trusted_search_findings": snapshot["trusted_search_findings"],
        "womens_health_search_findings": snapshot["womens_health_search_findings"],
        "unrestricted_search_findings": snapshot["unrestricted_search_findings"],
        "sufficient": bool(snapshot.get("sufficient")),
        "gate_reason": snapshot.get("gate_reason") or "",
        "run_started_at": time.time(),
        "synthesis_ok": False,
        "creator_weights": [],
        "answer_sources": [],
        "cited_answer": "",
    }
    after = "sufficiency_gate" if statuses.get("unrestricted_search") == "skipped" else "unrestricted_grok_search"
    if after == "sufficiency_gate":
        state["sufficient"] = True
    return state, after


def _replay_one(graph, item: dict, snapshot: dict) -> dict:
    """Synthesis alone over a frozen evidence snapshot; `ttft_seconds` is synthesis TTFT."""
    config = {"configurable": {"thread_id": f"replay-{item['id']}-{time.time_ns()}"}}
    state: dict | None = None
    started = time.perf_counter()
    ttft_seconds: float | None = None
    with _capture_telemetry() as telemetry:
        try:
            values, after = _replay_state(item, snapshot)
            graph.update_state(config, values, as_node=after)
            started = time.perf_counter()
            for mode, chunk in graph.stream(None, config, stream_mode=["messages", "values"]):
                if mode == "messages":
                    if ttft_seconds is None and _is_answer_token(*chunk):
                        ttft_seconds = round(time.perf_counter() - started, 2)
                elif mode == "values" and isinstance(chunk, dict):
                    state = chunk
            if state is None or not state.get("messages"):
                raise RuntimeError("Replay produced no answer")
            row = _answer_row(item, state)
        except Exception as exc:
            row = {**item, "error": f"{type(exc).__name__}: {exc}", "synthesis_ok": False}
    row.update(_telemetry_fields(telemetry.usage_records, telemetry.node_telemetry))
    row["seconds"] = round(time.perf_counter() - started, 1)
    row["ttft_seconds"] = ttft_seconds
    row["evidence_from"] = snapshot.get("label")
    return row


def replay(
    label: str,
    sources: list[str],
    workers: int,
    only: list[str] | None,
    *,
    thinking: str | None = None,
    effort: str | None = None,
    force: bool = False,
) -> None:
    """Re-run only synthesis over saved `<source>__evidence.jsonl` snapshots.

    Retrieval, gate and fallback search are held fixed, so a change to synthesis (prompt,
    document layout, thinking, effort) is measured without retrieval noise or cost.
    """
    from langgraph.checkpoint.memory import MemorySaver

    from health_agent.config import get_settings
    from health_agent.graph import build_graph

    items = {i["id"]: i for path in SPLITS.values() for i in json.loads(path.read_text())}
    snapshots = [
        json.loads(line)
        for source in sources
        for line in (RESULTS / f"{source}__evidence.jsonl").read_text().splitlines()
        if line.strip()
    ]
    if only:
        snapshots = [s for s in snapshots if s["id"] in only]
    out = RESULTS / f"{label}.jsonl"
    if out.exists() and not force:
        sys.exit(f"Refusing to overwrite {out.name}; pick a new --label or pass --force.")

    _synthesis_overrides(thinking, effort)
    graph = build_graph(get_settings(), checkpointer=MemorySaver())
    meta = {"label": label, "workers": workers, "replay_of": sources,
            "thinking": thinking or "default", "effort": effort or "default"}
    rows: list[dict] = []
    with out.open("w") as fh, ThreadPoolExecutor(max_workers=max(workers, 1)) as pool:
        futures = {
            pool.submit(_replay_one, graph, items.get(s["id"], {"id": s["id"], "question": s["question"], "kind": s.get("kind")}), s): idx
            for idx, s in enumerate(snapshots, 1)
        }
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            _print_progress(futures[future], len(snapshots), row)
            fh.write(json.dumps({**meta, **row}) + "\n")
            fh.flush()
    summarize(rows, label)
    print(f"wrote {out}")


def _print_progress(idx: int, total: int, row: dict) -> None:
    status = (
        "ERROR"
        if "error" in row
        else "FALLBACK"
        if row.get("synthesis_ok") is False
        else f"gate={row.get('gate_path') or '?'}"
    )
    ttft = f" ttft={row['ttft_seconds']}s" if row.get("ttft_seconds") is not None else ""
    cost = f" ${row['upstream_cost_usd']:.4f}" if "upstream_cost_usd" in row else ""
    print(f"[{idx}/{total}] {row['id']} {row.get('seconds', '?')}s{ttft}{cost} {status}", flush=True)


def _p90(values: list[float]) -> float:
    """Nearest-rank p90, as data_hub_eval.py and Data Hub's eval compute it."""
    ordered = sorted(values)
    return ordered[max(math.ceil(0.9 * len(ordered)) - 1, 0)]


def _latency(values: list[float]) -> dict:
    return {"mean_ms": round(statistics.mean(values), 1), "p90_ms": round(_p90(values), 1),
            "n": len(values)}


def summarize(rows: list[dict], label: str, commit: str = "") -> None:
    ok = [r for r in rows if _is_answered(r)]
    errors = [r for r in rows if "error" in r]
    fallbacks = [r for r in rows if "error" not in r and r.get("synthesis_ok", True) is False]
    header = f"\n== {label} {commit}: {len(ok)}/{len(rows)} answered"
    if errors or fallbacks:
        header += f" (errors: {len(errors)}, synthesis fallbacks: {len(fallbacks)})"
    print(header)
    for r in errors:
        secs = f" ({r['seconds']}s)" if "seconds" in r else ""
        cost = f" (${r['upstream_cost_usd']:.4f})" if "upstream_cost_usd" in r else ""
        print(f"  ERROR {r['id']}{secs}{cost}: {r['error'][:200]}")
    for r in fallbacks:
        secs = f" ({r['seconds']}s)" if "seconds" in r else ""
        cost = f" (${r['upstream_cost_usd']:.4f})" if "upstream_cost_usd" in r else ""
        print(f"  FALLBACK {r['id']}{secs}{cost}: synthesis_ok=False")
    inv = invariant_summary(rows)

    if "all_mean_seconds" in inv:
        print(f"  all attempts, seconds (mean / p90): {inv['all_mean_seconds']} / "
              f"{inv['all_p90_seconds']}")
    if "total_upstream_cost_usd" in inv:
        print(f"  all attempts, upstream cost: ${inv['total_upstream_cost_usd']} total, "
              f"${inv['all_mean_upstream_cost_usd']} / attempt")
    if gate_paths := inv.get("gate_paths"):
        print("  gate paths: " + ", ".join(f"{k}={v}" for k, v in sorted(gate_paths.items())))
    if ok:
        def mean(f):
            return round(statistics.mean(f(r) for r in ok), 3)

        print(f"  answered, seconds (mean / p90): {inv['mean_seconds']} / {inv['p90_seconds']}")
        if inv.get("mean_ttft_seconds") is not None:
            print(f"  TTFT seconds (mean / p90): {inv['mean_ttft_seconds']} / {inv['p90_ttft_seconds']}")
        if inv.get("mean_upstream_cost_usd") is not None:
            print(f"  upstream cost / answered question: ${inv['mean_upstream_cost_usd']}")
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

    stages = inv.get("stages") or {}
    node_costs = inv.get("node_cost_usd") or {}
    if stages or node_costs:
        total_cost = sum(node_costs.values())
        print("  stages, all attempts, skipped excluded (mean / p90 ms (n) | mean cost / attempt):")
        for node in [*stages, *(n for n in node_costs if n not in stages)]:
            stage = stages.get(node)
            latency = (
                f"{stage['mean_ms']:7.0f} / {stage['p90_ms']:7.0f} ms (n={stage['n']})"
                if stage else f"{'-':>30}"
            )
            cost = ""
            if node in node_costs:
                share = node_costs[node] / total_cost * 100 if total_cost > 0 else 0.0
                cost = f"   ${node_costs[node]:.5f} ({share:4.1f}%)"
            print(f"    {node:<26} {latency}{cost}")
            for name, t in (stage or {}).get("timings", {}).items():
                print(f"      {name.removesuffix('_ms'):<24} {t['mean_ms']:7.0f} / "
                      f"{t['p90_ms']:7.0f} ms (n={t['n']})")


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


def _stage_summary(rows: list[dict]) -> dict[str, dict]:
    """Latency per node and per sub-stage from node telemetry. Skipped nodes didn't run.

    Rows saved before node telemetry (e.g. titles-v1) have none and are left out.
    """
    durations: dict[str, list[float]] = {}
    timings: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        for entry in row.get("node_telemetry") or []:
            if entry.get("status") == "skipped" or not _is_number(entry.get("duration_ms")):
                continue
            durations.setdefault(entry["node"], []).append(entry["duration_ms"])
            for name, ms in (entry.get("timings") or {}).items():
                timings.setdefault(entry["node"], {}).setdefault(name, []).append(ms)
    return {
        node: {
            **_latency(values),
            "timings": {name: _latency(ms) for name, ms in timings.get(node, {}).items()},
        }
        for node, values in durations.items()
    }


def _node_costs(rows: list[dict]) -> dict[str, float]:
    """Mean upstream cost per attempt of each node, from the raw usage records rows keep."""
    priced = [r for r in rows if "usage_records" in r]
    if not priced:
        return {}
    try:
        from health_agent.pricing import usage_by_node
    except ImportError:  # Summarising from an older checkout.
        return {}
    totals: dict[str, float] = {}
    for row in priced:
        for node, usage in usage_by_node(row["usage_records"]).items():
            totals[node] = totals.get(node, 0.0) + usage["cost_usd"]
    return {node: round(total / len(priced), 6) for node, total in totals.items()}


def invariant_summary(rows: list[dict]) -> dict:
    """Cost, latency and gate paths over every attempt; answer quality over answered ones."""
    errors = [r for r in rows if "error" in r]
    fallbacks = [r for r in rows if "error" not in r and r.get("synthesis_ok", True) is False]
    summary: dict = {
        "answered": 0,
        "questions": len(rows),
        "errors": len(errors),
        "synthesis_fallbacks": len(fallbacks),
    }

    costs = [r["upstream_cost_usd"] for r in rows if _is_number(r.get("upstream_cost_usd"))]
    if costs:
        summary["total_upstream_cost_usd"] = round(sum(costs), 4)
        summary["all_mean_upstream_cost_usd"] = round(statistics.mean(costs), 3)
    all_seconds = [r["seconds"] for r in rows if _is_number(r.get("seconds"))]
    if all_seconds:
        summary["all_mean_seconds"] = round(statistics.mean(all_seconds), 1)
        summary["all_p90_seconds"] = _p90(all_seconds)
    gate_paths: dict[str, int] = {}
    for r in rows:
        if path := r.get("gate_path"):
            gate_paths[path] = gate_paths.get(path, 0) + 1
    if gate_paths:
        summary["gate_paths"] = gate_paths
    if stages := _stage_summary(rows):
        summary["stages"] = stages
    if node_costs := _node_costs(rows):
        summary["node_cost_usd"] = node_costs

    ok = [{**r, **invariants(r)} for r in rows if _is_answered(r)]
    if not ok:
        return summary

    def mean(key: str, digits: int = 3):
        return round(statistics.mean(r[key] for r in ok), digits)

    rates = [r["uncited_sentence_rate"] for r in ok if r["uncited_sentence_rate"] is not None]
    summary.update({
        "answered": len(ok),
        "citations_off_creator_words": sum(r.get("citations_off_creator_words", 0) for r in ok),
        "uncited_sentence_rate": round(statistics.mean(rates), 3) if rates else None,
        "vague_attribution_count": sum(r["vague_attribution_count"] for r in ok),
        "answers_with_vague_attribution": sum(r["vague_attribution_count"] > 0 for r in ok),
        "median_words": statistics.median(r["word_count"] for r in ok),
        "mean_words": mean("word_count", 1),
        "mean_seconds": mean("seconds", 1),
        "p90_seconds": _p90([r["seconds"] for r in ok]),
        "mean_creators_credited": mean("creators_credited", 2),
        "mean_x_citations": mean("x_citations", 1),
        "grok_fallbacks": sum(r["grok_fallback"] for r in ok),
        "grok_fallback_rate": round(sum(r["grok_fallback"] for r in ok) / len(ok), 3),
    })
    answered_costs = [r["upstream_cost_usd"] for r in ok if _is_number(r.get("upstream_cost_usd"))]
    if answered_costs:
        summary["mean_upstream_cost_usd"] = round(statistics.mean(answered_costs), 3)
    ttfts = [r["ttft_seconds"] for r in ok if _is_number(r.get("ttft_seconds"))]
    if ttfts:
        summary["mean_ttft_seconds"] = round(statistics.mean(ttfts), 2)
        summary["p90_ttft_seconds"] = round(_p90(ttfts), 2)
    return summary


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
        label: any(any(_citation_sources(r)) for r in rows if _is_answered(r))
        for label, rows in runs.items()
    }
    if len(set(titled.values())) > 1:
        sys.exit(f"Only one run saved source titles {titled}; rerun the other so they compare fairly.")


def _check_same_questions(label_a: str, rows_a: dict, label_b: str, rows_b: dict) -> None:
    """Pairs are only comparable if both runs answered the same question text."""
    if differ := sorted(i for i in rows_a if i in rows_b and rows_a[i]["question"] != rows_b[i]["question"]):
        sys.exit(f"Question text differs between {label_a} and {label_b} for: {', '.join(differ)}")


def _unjudged_verdict(qid: str, a: dict, b: dict, label_a: str, label_b: str) -> dict | None:
    """The verdict when at most one run answered: no judge call is needed, or fair."""
    answered = [label for label, row in ((label_a, a), (label_b, b)) if _is_answered(row)]
    if len(answered) == 2:
        return None
    head = {"id": qid, "kind": a.get("kind")}
    if not answered:
        return {**head, "winner": "both_failed", "both_failed": True}
    winner = answered[0]
    loser, row = (label_b, b) if winner == label_a else (label_a, a)
    failure = "failed" if "error" in row else "returned the synthesis fallback"
    return {**head, "winner": winner, "auto_win": True, "reason": f"{loser} {failure}"}


def judge(label_a: str, label_b: str, workers: int) -> None:
    import anthropic

    rows_a = {r["id"]: r for r in load_rows(label_a)}
    rows_b = {r["id"]: r for r in load_rows(label_b)}
    _check_same_questions(label_a, rows_a, label_b, rows_b)
    shared = [i for i in rows_a if i in rows_b]
    check_title_parity({label_a: rows_a.values(), label_b: rows_b.values()})
    unjudged = {
        qid: verdict
        for qid in shared
        if (verdict := _unjudged_verdict(qid, rows_a[qid], rows_b[qid], label_a, label_b))
    }
    to_judge = [qid for qid in shared if qid not in unjudged]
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
        judged = dict(zip(to_judge, pool.map(both_orders, to_judge)))
    verdicts = [unjudged.get(qid) or judged[qid] for qid in shared]
    out = RESULTS / f"{label_a}__vs__{label_b}.json"
    out.write_text(json.dumps(verdicts, indent=1))
    print_judge_summary(label_a, label_b, verdicts)
    print(f"wrote {out}")


def print_judge_summary(label_a: str, label_b: str, verdicts: list[dict]) -> None:
    done = [v for v in verdicts if "error" not in v]
    scored = [v for v in done if "scores" in v]
    print(f"\n== {label_a} vs {label_b}: {len(done)}/{len(verdicts)} decided, "
          f"{len(scored)} judged by {JUDGE_MODEL} (both orders)")
    for label in (label_a, label_b):
        wins = sum(v["winner"] == label for v in done)
        auto = sum(v["winner"] == label and v.get("auto_win", False) for v in done)
        line = f"  {label}: wins {wins}" + (f" (incl. {auto} auto-wins)" if auto else "")
        if scored:
            means = {
                k: round(statistics.mean(s[k] for v in scored for s in v["scores"][label]), 2)
                for k in ("accuracy", "usefulness", "grounding", "perspectives", "readability")
            }
            line += f"  mean scores {means}"
        print(line)
    print(f"  ties: {sum(v['winner'] == 'tie' for v in done)}")
    print(f"  both failed: {sum(v.get('both_failed', False) for v in done)}")
    for kind in sorted({v["kind"] for v in done}, key=str):
        subset = [v for v in done if v["kind"] == kind]
        tally = ", ".join(
            f"{name} {sum(v['winner'] == name for v in subset)}"
            for name in (label_a, label_b, "tie", "both_failed")
        )
        print(f"    {kind}: {tally}")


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
    answered = [r for r in rows if _is_answered(r)]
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
    run_p.add_argument("--kind", nargs="*", help="filter questions by kind (e.g. fallback)")
    run_p.add_argument("--split", choices=sorted(SPLITS), default="dev")
    run_p.add_argument("--questions", type=Path, help="question file; overrides --split")
    run_p.add_argument(
        "--save-evidence",
        action="store_true",
        help="write sidecar <label>__evidence.jsonl of each answered question's evidence",
    )
    run_p.add_argument("--force", action="store_true", help="overwrite an existing label's results")
    audit_p = sub.add_parser("audit")
    audit_p.add_argument("label")
    audit_p.add_argument("--model", default=AUDIT_MODEL)
    audit_p.add_argument("--workers", type=int, default=6)
    audit_p.add_argument("--only", nargs="*", help="question ids to audit")
    judge_p = sub.add_parser("judge")
    judge_p.add_argument("label_a")
    judge_p.add_argument("label_b")
    judge_p.add_argument("--workers", type=int, default=4)
    replay_p = sub.add_parser("replay", help="re-run only synthesis over saved evidence")
    replay_p.add_argument("--label", required=True)
    replay_p.add_argument("--from", dest="sources", nargs="+", default=["baseline-dev", "baseline-heldout"],
                          help="runs whose __evidence.jsonl to replay")
    replay_p.add_argument("--workers", type=int, default=4)
    replay_p.add_argument("--only", nargs="*", help="question ids to replay")
    replay_p.add_argument("--thinking", choices=["adaptive", "between_tools"])
    replay_p.add_argument("--effort", choices=["low", "medium", "high"])
    replay_p.add_argument("--force", action="store_true")
    summary_p = sub.add_parser("summary")
    summary_p.add_argument("label")
    args = parser.parse_args()
    if args.command == "replay":
        replay(args.label, args.sources, args.workers, args.only,
               thinking=args.thinking, effort=args.effort, force=args.force)
        return
    if args.command == "run":
        run(
            args.label,
            args.workers,
            args.only,
            args.questions or SPLITS[args.split],
            kinds=args.kind,
            save_evidence=args.save_evidence,
            force=args.force,
        )
    elif args.command == "audit":
        audit(args.label, args.model, args.workers, args.only)
    elif args.command == "judge":
        judge(args.label_a, args.label_b, args.workers)
    else:
        summarize(load_rows(args.label), args.label)


if __name__ == "__main__":
    sys.exit(main())
