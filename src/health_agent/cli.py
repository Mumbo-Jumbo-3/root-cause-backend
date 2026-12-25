import json
from pathlib import Path

import typer

from health_agent.config import get_settings

app = typer.Typer(help="Health Agent — RAG-powered wellness assistant")


@app.command()
def ingest(
    force: bool = typer.Option(False, "--force", "-f", help="Force re-index even if resources are unchanged"),
):
    """Ingest wellness resources from the resources directory."""
    from health_agent.rag.ingest import ingest_resources

    settings = get_settings()
    if not settings.database_url.strip():
        raise typer.BadParameter("DATABASE_URL must be set before running ingest.")

    result = ingest_resources(settings, force=force)
    print(
        "Ingest complete: "
        f"{result.added_resources} added, "
        f"{result.updated_resources} updated, "
        f"{result.deleted_resources} deleted, "
        f"{result.chunk_rows_written} chunks written."
    )


@app.command()
def predeploy():
    """Migrate the database, then ingest resources. Render's pre-deploy step runs this.

    One command rather than `alembic upgrade head && health-agent ingest`, which needs a
    shell that Render's pre-deploy step doesn't reliably provide.
    """
    from alembic import command
    from alembic.config import Config

    command.upgrade(Config("alembic.ini"), "head")
    ingest(force=False)


@app.command("sync-nutrient-resources")
def sync_nutrient_resources_command():
    """Render nutrient pages into resources/nutrients/ so ingest indexes them."""
    from health_agent.content import sync_nutrient_resources

    dest = get_settings().resources_dir / "nutrients"
    count = sync_nutrient_resources(dest)
    print(f"Wrote {count} nutrient resources to {dest}.")


@app.command("eval-rag")
def eval_rag(
    strategy: str = typer.Option(
        "both",
        "--strategy",
        help="Retrieval strategy to evaluate: legacy, hybrid_v2, or both.",
    ),
    mode: str = typer.Option(
        "retrieval",
        "--mode",
        help="Eval mode: retrieval, production-context, or production-packed.",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit raw JSON instead of a human-readable summary.",
    ),
):
    """Evaluate retrieval against the committed seed question set."""
    from health_agent.rag.evaluation import evaluate_rag_strategies

    settings = get_settings()
    if not settings.database_url.strip():
        raise typer.BadParameter("DATABASE_URL must be set before running RAG eval.")

    if strategy == "both":
        strategies = ["legacy", "hybrid_v2"]
    elif strategy in {"legacy", "hybrid_v2"}:
        strategies = [strategy]
    else:
        raise typer.BadParameter("Strategy must be one of: legacy, hybrid_v2, both.")

    if mode not in {"retrieval", "production-context", "production-packed"}:
        raise typer.BadParameter(
            "Mode must be one of: retrieval, production-context, production-packed."
        )

    results = evaluate_rag_strategies(settings, strategies, mode=mode)
    if json_output:
        print(json.dumps(results, indent=2))
        return

    for result in results:
        summary = result["summary"]
        print(
            f"{result['strategy']} ({result['mode']}): "
            f"hit_rate={summary['hit_rate']:.2f} "
            f"mrr={summary['mrr']:.2f} "
            f"unique_source_mrr={summary['unique_source_mrr']:.2f} "
            f"coverage={summary['mean_expected_source_coverage']:.2f} "
            f"mean_latency_ms={summary['mean_latency_ms']:.1f}"
        )
        for case in result["cases"]:
            rank = case["rank"] if case["rank"] is not None else "-"
            unique_rank = (
                case["unique_source_rank"]
                if case["unique_source_rank"] is not None
                else "-"
            )
            top_sources = ", ".join(case["top_sources"])
            found_sources = ", ".join(case["expected_sources_found"]) or "-"
            print(
                f"  rank={rank} unique_source_rank={unique_rank} "
                f"coverage={case['expected_source_coverage']:.2f} "
                f"question={case['question']}"
            )
            print(f"    expected_found={found_sources}")
            print(f"    top_sources={top_sources}")


@app.command("eval-data-hub")
def eval_data_hub(
    cases_path: Path = typer.Option(
        Path("evals/data_hub_cases.json"),
        "--cases",
        help="Data Hub retrieval eval cases.",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit raw JSON instead of a human-readable summary.",
    ),
):
    """Evaluate trusted-X retrieval (Data Hub search + Voyage rerank) against fixed cases."""
    from health_agent.rag.data_hub_eval import evaluate_data_hub, load_cases

    settings = get_settings()
    if not (settings.data_hub_url.strip() and settings.data_hub_api_key.strip()):
        raise typer.BadParameter("DATA_HUB_URL and DATA_HUB_API_KEY must be set.")
    if not settings.voyage_api_key.strip():
        raise typer.BadParameter("VOYAGE_API_KEY must be set.")

    result = evaluate_data_hub(settings, load_cases(cases_path))
    if json_output:
        print(json.dumps(result, indent=2))
        return

    summary = result["summary"]
    print(
        f"data-hub: {summary['cases'] - summary['errors']}/{summary['cases']} ran "
        f"hit_rate={summary['hit_rate']:.2f} "
        f"mrr={summary['mrr']:.2f} "
        f"handle_coverage={summary['expected_handle_coverage']:.2f} "
        f"posts={summary['mean_posts']:.1f} "
        f"creators={summary['mean_creators']:.1f} "
        f"top_creator_share={summary['mean_top_creator_share']:.2f} "
        f"duplicates={summary['duplicate_posts']} "
        f"latency_ms(mean/p90)={summary['mean_latency_ms']:.0f}/{summary['p90_latency_ms']:.0f}"
    )
    for case in result["cases"]:
        if "error" in case:
            print(f"  ERROR {case['id']}: {case['error'][:200]}")
            continue
        rank = case["rank"] if case["rank"] is not None else "-"
        found = ", ".join(case["expected_handles_found"]) or "-"
        print(
            f"  rank={rank} coverage={case['expected_handle_coverage']:.2f} "
            f"posts={case['posts']} creators={case['creators']} "
            f"latency_ms={case['latency_ms']:.0f} id={case['id']}"
        )
        print(f"    expected_found={found}  top_handles={', '.join(case['top_handles']) or '-'}")


@app.command("reconcile-payouts")
def reconcile_payouts_command(check_reserves: bool = True):
    """Settle open USDC payouts from chain state, then check treasury reserves."""
    from health_agent import creators

    typer.echo(creators.reconcile_open())
    if check_reserves:
        typer.echo(creators.check_reserves())


@app.command()
def chat():
    """Start an interactive chat session with the health agent."""
    from langchain_core.messages import HumanMessage

    from health_agent.graph import build_graph
    from health_agent.rag.resources import needs_reindex

    settings = get_settings()

    if not settings.database_url.strip():
        print(
            "DATABASE_URL is not configured. RAG retrieval will be unavailable until Postgres "
            "is configured and ingested.\n"
        )
    elif needs_reindex(settings):
        print(
            "RAG index is missing or stale. Run `health-agent ingest` to rebuild it. "
            "Continuing without automatic ingestion.\n"
        )

    graph = build_graph(settings)
    messages = []

    print("Health Agent (Grok search + RAG + Claude synthesis) — type 'quit' to exit\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if user_input.lower() in ("quit", "exit"):
            print("Goodbye!")
            break

        if not user_input:
            continue

        messages.append(HumanMessage(content=user_input))
        result = graph.invoke({"messages": messages})
        messages = result["messages"]

        ai_message = messages[-1]
        print(f"\nAssistant: {ai_message.content}\n")


if __name__ == "__main__":
    app()
