"""Versioned list rates, in 1/10,000 micro-USD per token (xAI USD ticks)."""

from decimal import Decimal, ROUND_HALF_UP

PRICING_VERSION = "2026-12-22"
TICKS = 10_000

# https://platform.claude.com/docs/en/about-claude/pricing
# Input, cache read, 5-minute write, 1-hour write, output.
ANTHROPIC = {
    "claude-haiku-4-5-20251001": (10_000, 1_000, 12_500, 20_000, 50_000),
    "claude-haiku-5-5": (1_000, 100, 1_250, 2_000, 5_000),
    "claude-sonnet-4-6": (30_000, 3_000, 37_500, 60_000, 150_000),
    "claude-sonnet-5": (20_000, 2_000, 25_000, 40_000, 100_000),
    "claude-sonnet-5-5": (20_000, 1_000, 25_000, 40_000, 100_000),
}


# https://docs.voyageai.com/docs/pricing (paid rates after free allowance)
VOYAGE = {"voyage-4-large": 1_200, "rerank-2.5": 500}


# https://docs.grok.com/developers/pricing (input, cached input, output)
XAI = {
    "grok-4.3": (12_500, 2_000, 25_000),
    "grok-4.7": (20_000, 5_000, 60_000),
}
# https://docs.grok.com/developers/tools/x-search
POST = 5_000 * TICKS
PROFILE = 10_000 * TICKS


def unpriced_models(settings) -> list[str]:
    """Configured models settlement could not price. Startup refuses to serve with any."""
    configured = [
        (ANTHROPIC, settings.anthropic_synthesis_model),
        (ANTHROPIC, settings.anthropic_conversational_model),
        (ANTHROPIC, settings.anthropic_judge_model),
        (ANTHROPIC, settings.anthropic_classifier_model),
        (ANTHROPIC, settings.anthropic_reply_model),
        (ANTHROPIC, settings.anthropic_approval_model),
        (VOYAGE, settings.embedding_model),
        (VOYAGE, settings.reranker_model),
        (XAI, settings.unrestricted_xai_model),
    ]
    return sorted({model for table, model in configured if model not in table})


def _count(fields: dict, key: str, default: int = 0) -> int:
    """Raw xAI JSON may send null for a field: treat it as missing."""
    value = fields.get(key)
    return default if value is None else value


def _ticks(record: dict) -> int:
    provider, model, usage = record["provider"], record["model"], record["usage"]
    if provider == "anthropic":
        base, hit, short, long, output = ANTHROPIC[model]
        # LangChain includes cache reads and writes in total input.
        details = usage.get("input_token_details") or {}
        reads = details.get("cache_read", 0)
        writes = details.get("ephemeral_5m_input_tokens", 0)
        hours = details.get("ephemeral_1h_input_tokens", 0)
        if not (writes or hours):
            writes = details.get("cache_creation", 0)
        uncached = usage["input_tokens"] - reads - writes - hours
        total = (
            uncached * base + reads * hit + writes * short + hours * long
            + usage["output_tokens"] * output
        )
        # Haiku 5.5 uses a 5x long-context tier above 100,000 input tokens.
        if model == "claude-haiku-5-5" and usage["input_tokens"] > 100_000:
            return total * 5
        return total
    if provider == "voyage":
        return VOYAGE[model] * usage["total_tokens"]
    if provider == "xai":
        # https://docs.grok.com/developers/cost-tracking includes tool charges.
        if usage.get("cost_in_usd_ticks") is not None:
            return int(usage["cost_in_usd_ticks"])
        base, hit, output = XAI[model]
        inputs = _count(usage, "input_tokens")
        cached = _count(usage.get("input_tokens_details") or {}, "cached_tokens")
        # Responses API output_tokens already includes reasoning.
        tokens = (inputs - cached) * base + cached * hit + _count(usage, "output_tokens") * output
        tools = usage.get("server_side_tool_usage_details") or {}
        posts, users = tools.get("x_posts_fetched"), tools.get("x_users_fetched")
        if posts is not None or users is not None:
            tool_cost = (posts or 0) * POST + (users or 0) * PROFILE
        else:
            # Estimate one post per tool call or per executed search branch.
            tool_cost = _count(tools, "x_search_calls", 1) * POST
        return tokens * (2 if inputs >= 200_000 else 1) + tool_cost
    raise ValueError(f"Unpriced provider: {provider}")


def _tokens(record: dict) -> dict[str, int]:
    """Input, output and cache token counts in one shape across providers."""
    provider, usage = record["provider"], record["usage"]
    if provider == "voyage":
        return {"voyage_tokens": _count(usage, "total_tokens")}
    if provider == "anthropic":
        details = usage.get("input_token_details") or {}
        writes = _count(details, "ephemeral_5m_input_tokens") + _count(details, "ephemeral_1h_input_tokens")
        return {
            "input_tokens": _count(usage, "input_tokens"),
            "output_tokens": _count(usage, "output_tokens"),
            "cache_read_tokens": _count(details, "cache_read"),
            "cache_write_tokens": writes or _count(details, "cache_creation"),
        }
    details = usage.get("input_tokens_details") or {}
    return {
        "input_tokens": _count(usage, "input_tokens"),
        "output_tokens": _count(usage, "output_tokens"),
        "cache_read_tokens": _count(details, "cached_tokens"),
    }


def usage_by_node(records: list[dict]) -> dict[str, dict]:
    """Upstream cost, calls, models and tokens per graph node, for evals and run logs.

    Cost is summed exactly and rounded once per node, so nodes add up to `price_usage`.
    """
    totals: dict[str, dict] = {}
    for record in records:
        node = totals.setdefault(str(record.get("node") or "unknown"), {
            "ticks": 0, "calls": 0, "models": [], "input_tokens": 0, "output_tokens": 0,
            "cache_read_tokens": 0, "cache_write_tokens": 0, "voyage_tokens": 0,
        })
        node["ticks"] += _ticks(record)
        node["calls"] += 1
        if record["model"] not in node["models"]:
            node["models"].append(record["model"])
        for key, count in _tokens(record).items():
            node[key] += count
    breakdown = {}
    for name, node in totals.items():
        ticks, voyage = node.pop("ticks"), node.pop("voyage_tokens")
        breakdown[name] = {"cost_usd": round(ticks / (TICKS * 1_000_000), 10), **node}
        if voyage:
            breakdown[name]["voyage_tokens"] = voyage
    return breakdown


def price_usage(records: list[dict], multiplier: Decimal = Decimal("3")) -> dict:
    """Round once per run, then apply the configured markup."""
    multiplier = Decimal(str(multiplier))
    if not multiplier.is_finite() or multiplier < 0:
        raise ValueError("Invalid pricing multiplier")
    total = 0
    for record in records:
        ticks = _ticks(record)
        if type(ticks) is not int or ticks < 0:
            raise ValueError("Invalid usage cost")
        total += ticks
    cost = (total + TICKS // 2) // TICKS
    charge = (cost * multiplier).to_integral_value(rounding=ROUND_HALF_UP)
    return {
        "pricing_version": PRICING_VERSION,
        "upstream_cost_micro_usd": cost,
        "user_charge_micro_usd": int(charge),
    }
