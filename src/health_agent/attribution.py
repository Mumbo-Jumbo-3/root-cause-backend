"""Which sources an answer cites, where, and how its creator revenue is split."""

import re
import string
from collections import defaultdict
from fractions import Fraction


def _cited_blocks(content: str | list, sources: list[dict]):
    """Yield each text block with its (source, quotes) pairs, one pair per cited document."""
    for block in content if isinstance(content, list) else []:
        if not isinstance(block, dict) or block.get("type") != "text" or not block.get("text"):
            continue
        quotes = {}
        for citation in block.get("citations") or []:
            if (
                isinstance(citation, dict)
                and type(index := citation.get("document_index")) is int
                and 0 <= index < len(sources)
            ):
                quotes.setdefault(index, []).append((citation.get("cited_text") or "").strip())
        yield block["text"], [(sources[index], found) for index, found in quotes.items()]


def cited_sources(content: str | list, sources: list[dict]) -> list[dict]:
    """Public source list in citation order, each with the passages the answer relied on.

    Coalesce excerpts from the same work. Paid archives get the link to buy the work in
    place of their passages.
    """
    result = {}
    for _, cited in _cited_blocks(content, sources):
        for source, found in cited:
            public = {k: source[k] for k in ("title", "url", "handle") if source.get(k)}
            if locked_url := source.get("locked_url"):
                public |= {"url": locked_url, "locked": True}
                result.setdefault(tuple(public.items()), {**public, "quotes": []})
                continue
            quotes = result.setdefault(tuple(public.items()), {**public, "quotes": []})["quotes"]
            quotes.extend(q for q in dict.fromkeys(found) if q and q not in quotes)
    return list(result.values())


# The rest of a word, including inner joiners like the hyphen in "HMG-CoA".
_WORD_REST = re.compile(r"(?:[^\W_]|['’-](?=[^\W_]))*")
_CLOSING_PUNCTUATION = re.compile(r"[.!?)\]*_\"'”’]*")
_BEFORE_PAUSE = string.whitespace + ",;:"


def _label(source: dict) -> str:
    if locked_url := source.get("locked_url"):
        return f"[{source['title']}]({locked_url})"
    if url := source.get("url"):
        return f"[@{source['handle']}]({url})" if source.get("handle") else f"[X post]({url})"
    return source["title"]


def _anchor(text: str, offset: int) -> int:
    """Where a citation reads naturally: after a sentence's full stop, before a comma.

    Claude's cited blocks can end mid-word or in whitespace, so finish the word first,
    as the web app does for its citation chips (`anchorOffset` in citations.tsx).
    """
    end = len(text[:offset].rstrip(_BEFORE_PAUSE))
    if end and text[end - 1].isalnum():
        end = _WORD_REST.match(text, end).end()
    return _CLOSING_PUNCTUATION.match(text, end).end()


def _continues(text: str, last: dict, start: int, at: int, labels: dict) -> bool:
    """Whether a cited passage runs straight on from the last one, from the same sources.

    Uncited words between them, a new paragraph or bullet, or a new table cell end the run,
    so a shared citation never covers a claim its source didn't make.
    """
    return (
        labels == last["labels"]
        and not any(char.isalnum() for char in text[last["at"]:start])
        and not re.search(r"[\n|]", text[last["at"]:at])
    )


# A Markdown link (left alone) or an X handle: 1-15 word characters after "@", not part of
# an email address, a URL path or a longer word.
_LINK_OR_HANDLE = re.compile(
    r"(?P<link>\[[^\]]*\]\([^)]*\))|(?<![\w@/.])@(?P<handle>[A-Za-z0-9_]{1,15})(?![A-Za-z0-9_])"
)


def link_handles(markdown: str) -> str:
    """Link each @handle in prose to that account on X, leaving existing links alone."""
    return _LINK_OR_HANDLE.sub(
        lambda m: m["link"] or f"[@{m['handle']}](https://x.com/{m['handle']})", markdown
    )


def inline_citations(content: str | list, sources: list[dict]) -> str:
    """The answer in Markdown with each claim's sources named and linked beside it.

    Consecutive passages from the same sources share one citation, after the last of them.
    For agents, which see only text. The web app draws chips from offsets instead, and links
    handles as it renders.
    """
    if isinstance(content, str):
        return link_handles(content)
    text, passages = "", []
    for block, cited in _cited_blocks(content, sources):
        start = len(text)
        text += block
        if cited:
            labels = dict.fromkeys(_label(source) for source, _ in cited)
            passages.append((start, len(text), labels))
    runs: list[dict] = []
    for start, end, labels in passages:
        # Never move back: the last anchor may have finished a word this block ends inside.
        at = max(_anchor(text, end), runs[-1]["at"] if runs else 0)
        if runs and runs[-1]["at"] == at:
            runs[-1]["labels"] |= labels
        elif runs and _continues(text, runs[-1], start, at, labels):
            runs[-1]["at"] = at
        else:
            runs.append({"at": at, "labels": labels})
    result, cursor = "", 0
    for run in runs:
        result += f"{text[cursor:run['at']]} ({', '.join(run['labels'])})"
        cursor = run["at"]
    return link_handles(result + text[cursor:])


def citation_weights(content: str | list, sources: list[dict]) -> list[dict]:
    """Divide each text block among its distinct, attributable document indices."""
    weights = defaultdict(Fraction)
    handles = {}
    for text, cited in _cited_blocks(content, sources):
        eligible = [source for source, _ in cited if source.get("x_user_id")]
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
