"""Regenerate featured pages by running their prompts through the live agent graph.

Each page's `answer.json` is the finished answer as a thread stores it: the text, its
citations and its research trace. Citations point at offsets in the text, so rerun this
instead of editing the text by hand.

    uv run --env-file .env python scripts/generate_featured.py             # every page
    uv run --env-file .env python scripts/generate_featured.py lean --out /tmp/drafts

Spends real API credit, about $0.05-0.15 a page.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from langchain_core.messages import HumanMessage

from health_agent.config import get_settings
from health_agent.content import FEATURED_ROOT, list_featured
from health_agent.graph import build_graph


def generate(graph, prompt: str) -> dict:
    state = graph.invoke({"messages": [HumanMessage(content=prompt)], "research_only": True})
    if not state["synthesis_ok"]:
        raise RuntimeError(f"no answer for {prompt!r}")
    answer = state["messages"][-1]
    return {
        "content": answer.content,
        "citations": answer.additional_kwargs["citations"],
        "research_trace": answer.additional_kwargs["research_trace"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("slugs", nargs="*", help="pages to regenerate (default: all)")
    parser.add_argument("--out", type=Path, default=FEATURED_ROOT, help="write drafts elsewhere")
    args = parser.parse_args()

    pages = {meta["slug"]: meta for meta in list_featured()}
    if unknown := set(args.slugs) - set(pages):
        parser.error(f"unknown pages: {', '.join(sorted(unknown))}")
    slugs = args.slugs or list(pages)

    graph = build_graph(get_settings())
    with ThreadPoolExecutor(max_workers=3) as pool:
        answers = pool.map(lambda slug: generate(graph, pages[slug]["description"]), slugs)
        for slug, answer in zip(slugs, answers):
            path = args.out / slug / "answer.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(answer, ensure_ascii=False, indent=1) + "\n", "utf-8")
            print(f"{slug}: {len(answer['content'])} chars, {len(answer['citations'])} citations")


if __name__ == "__main__":
    main()
