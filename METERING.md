# Research metering and creator attribution

[pricing.py](src/health_agent/pricing.py) contains rate table `2026-12-15`. Add rates for new models before changing model settings. The server refuses to start while a configured model has no rate, because answers settle only after they are delivered and an unpriced one would be free. Bump the version when a rate or billing rule changes, and keep the previous table available in Git for audits.

Each turn starts a new `usage_records` list. Each entry contains `node`, `provider`, `model` and `usage`. Usage excludes prompts and answers. The pricing function adds the entire turn in integer ticks (10,000 per micro-USD), rounds half up to whole micro-USD, and applies the configured multiplier (default 3), again rounding half up.

## Rates and usage

- [Claude pricing](https://platform.claude.com/docs/en/about-claude/pricing) covers Haiku 4.5 and Sonnet 4.6. LangChain includes cache reads and writes in input tokens. Subtract them before pricing base input. Apply the 5-minute rate to writes with no TTL breakdown.
- [Grok cost tracking](https://docs.grok.com/developers/cost-tracking) reports a per-request cost in USD ticks, including tools. A synchronous HTTP response hook preserves the Responses API usage fields that ChatXAI omits. When ticks are unavailable, apply [Grok 4.7 pricing](https://docs.grok.com/developers/pricing) to input, cached input and output. Output already includes reasoning. Add the [X Search fees](https://docs.grok.com/developers/tools/x-search) for fetched posts and profiles. If item counts are missing too, estimate one post per reported tool call, or one per executed search branch when no counts exist. This estimate may differ from the invoice. Preserve explicit zero counts.
- [Voyage pricing](https://docs.voyageai.com/docs/pricing) uses paid list rates after the account's free allowance. Use the SDK's total token count on each query embedding, archive rerank and X post matching rerank. Stop starting post matches after the five-second budget. Already submitted matches can take up to another client timeout to report usage.

Tests exercise the installed ChatXAI adapter against offline Responses API fixtures. Before enabling live charges, compare a sample of recorded usage and amounts against current provider invoices.

## Evidence and settlement

Synthesis assigns one document index per archive chunk and unique fetched X status. Multiple documents may resolve to the same research trace finding. A missing post can supply context with no attributable account. The curated Grimhood mapping uses the author ID observed in [this archived post](https://cdn.syndication.twimg.com/tweet-result?id=1405591477418225664&lang=en&token=3ensnfm6vvl) and [a second post](https://cdn.syndication.twimg.com/tweet-result?id=1557572977289469952&lang=en&token=3rx9cqao5ae).

Only settle a completed answer with `synthesis_ok`. Preserve `weight_chars` exactly as an integer or a fraction string such as `10/3`. Each cited text block divides its characters among distinct eligible document indices. Combine those shares by permanent X ID. Allocate half the actual paid debit, rounded down, using largest remainders with ties resolved by lexicographic X ID. Basis points describe the split of that pool. Zero eligible weight means zero payout.
