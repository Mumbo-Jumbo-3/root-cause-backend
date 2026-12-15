"""Exact character coverage and largest-remainder creator revenue allocation."""

from collections import defaultdict
from fractions import Fraction


def _cited_blocks(content: str | list, sources: list[dict]):
    for block in content if isinstance(content, list) else []:
        if not isinstance(block, dict) or block.get("type") != "text" or not block.get("text"):
            continue
        indices = dict.fromkeys(
            index for citation in block.get("citations") or []
            if isinstance(citation, dict)
            and type(index := citation.get("document_index")) is int
            and 0 <= index < len(sources)
        )
        yield block["text"], [sources[index] for index in indices]


def cited_sources(content: str | list, sources: list[dict]) -> list[dict]:
    """Public source list in citation order. Coalesce excerpts from the same work."""
    result = []
    for _, cited in _cited_blocks(content, sources):
        for source in cited:
            public = {k: source[k] for k in ("title", "url", "handle") if source.get(k)}
            if public not in result:
                result.append(public)
    return result


def citation_weights(content: str | list, sources: list[dict]) -> list[dict]:
    """Divide each text block among its distinct, attributable document indices."""
    weights = defaultdict(Fraction)
    handles = {}
    for text, cited in _cited_blocks(content, sources):
        eligible = [source for source in cited if source.get("x_user_id")]
        for source in eligible:
            user_id = source["x_user_id"]
            weights[user_id] += Fraction(len(text), len(eligible))
            if user_id not in handles or source.get("url"):
                handles[user_id] = source["handle"]
    # Preserve fractional characters through JSON checkpoints without floats.
    return [
        {"x_user_id": user_id, "handle": handles[user_id],
         "weight_chars": int(weight) if weight.denominator == 1 else str(weight)}
        for user_id, weight in sorted(weights.items())
    ]


def _split(weights: list[Fraction], pool: int) -> list[int]:
    total = sum(weights)
    quotas = [weight * pool / total for weight in weights]
    amounts = [int(quota) for quota in quotas]
    # Stable sort retains the caller's X ID order for equal remainders.
    priority = sorted(range(len(weights)), key=lambda i: amounts[i] - quotas[i])
    for i in priority[:pool - sum(amounts)]:
        amounts[i] += 1
    return amounts


def allocate_shares(creator_weights: list[dict], paid_debit_micro_usd: int) -> list[dict]:
    """Allocate half the paid debit. Basis points describe shares of the pool."""
    rows = sorted(
        (row for row in creator_weights if Fraction(row["weight_chars"]) > 0),
        key=lambda row: row["x_user_id"],
    )
    if paid_debit_micro_usd < 0:
        raise ValueError("Paid debit must be nonnegative")
    weights = [Fraction(row["weight_chars"]) for row in rows]
    return [
        {**row, "share_bps": points, "amount_micro_usd": amount}
        for row, points, amount in zip(
            rows, _split(weights, 10_000), _split(weights, paid_debit_micro_usd // 2)
        )
    ]
