"""What a creator does with the post they reply to or quote.

Other people's words must not reach an answer unless the creator backed them. Synthesis was
told so and still stated strangers' claims, cited to the creator's reply. So it never sees
their posts: a small model reads each reply and passes on only the topic or question it was
about and, if the creator backed a claim, that claim word for word (checked here).
"""

from __future__ import annotations

import html
import logging
import re
from contextlib import nullcontext
from dataclasses import dataclass

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from health_agent.config import Settings
from health_agent.metering import record_usage, timed
from health_agent.models import get_claude_reply_model

logger = logging.getLogger(__name__)

MAX_PARALLEL = 16
MAX_OWN_CHARS = 2000
MAX_OTHERS_CHARS = 3000
MAX_BACKED_CHARS = 500

# Where each post starts in older Data Hub's flat `context` string, and who wrote it.
_CONTEXT_POST_RE = re.compile(r"^\[(?:Context —|Quoting) @(\w{1,15})\]: ", re.MULTILINE)


@dataclass(frozen=True)
class _ContextPost:
    """A post the hit replies to or quotes: who wrote it, its words, and its prompt line."""

    handle: str  # "" when the author is unknown
    by_creator: bool
    text: str
    line: str


def _creator(hit: dict) -> str:
    return str(hit.get("author_handle") or "").strip().lower()


def _context_posts(hit: dict) -> list[_ContextPost]:
    """The posts in the hit's context, from Data Hub's `context_posts` when it sends them."""
    posts = hit.get("context_posts")
    if isinstance(posts, list):
        return [post for item in posts if isinstance(item, dict) and (post := _structured(item, hit))]
    return _parsed_context(hit)


def _structured(post: dict, hit: dict) -> _ContextPost | None:
    text = str(post.get("text") or "").strip()
    if not text:
        return None
    handle = str(post.get("author_handle") or "").strip().lstrip("@")
    author_id = str(post.get("author_x_user_id") or "").strip()
    creator_id = str(hit.get("author_x_user_id") or "").strip()
    by_creator = author_id == creator_id if author_id and creator_id else handle.lower() == _creator(hit)
    label = "Quoting" if post.get("relation") == "quote" else "Context —"
    return _ContextPost(handle, by_creator, text, f"[{label} @{handle}]: {text}")


def _parsed_context(hit: dict) -> list[_ContextPost]:
    """Posts split out of the flat `context` string older Data Hub builds send.

    Text before the first label, or with no label at all, has no known author.
    """
    context = str(hit.get("context") or "").strip()
    starts = [(m.start(), m.end(), m.group(1)) for m in _CONTEXT_POST_RE.finditer(context)]
    if not starts or starts[0][0] > 0:
        starts.insert(0, (0, 0, ""))
    ends = [start for start, _, _ in starts[1:]] + [len(context)]
    return [
        _ContextPost(handle, handle.lower() == _creator(hit), context[body:end].strip(), line)
        for (start, body, handle), end in zip(starts, ends)
        if (line := context[start:end].strip())
    ]


def others_context(hit: dict) -> str:
    """What other people wrote in the posts this hit replies to or quotes."""
    return "\n".join(post.line for post in _context_posts(hit) if not post.by_creator)


def own_context(hit: dict) -> str:
    """The creator's own earlier posts in the hit's context."""
    return "\n".join(post.line for post in _context_posts(hit) if post.by_creator)


READER_SYSTEM = """A health creator on X replied to or quoted other people's posts. An answer
to a health question will use the creator's words, and will never see the other posts. Say what
it needs to know about them.

- "makes_health_point": true if the creator's own words give health information: a fact,
  advice, an opinion, an experience, or a correction, however brief. False for thanks, jokes, insults,
  promotion, or a question that asserts nothing ("how is it impossible?").
- "about": what the creator was responding to, as a short neutral topic or question, so their
  words make sense alone. Include a detail (a dose, a form, a condition) only if the creator's
  words need it. If they reject or correct a claim, ask whether it is true ("whether NMN is
  proven to work"). Never pass on advice, findings, results or stories from the other posts.
  Good: "whether 144 mg of magnesium threonate is enough", "rebuilding the gut after
  antibiotics", "losing muscle on GLP-1 drugs". Bad: "taking a strong probiotic with every dose".
- "approving_words": the creator's own words, copied exactly, that agree with or praise what
  another post says, or null. There are two kinds:
  - Agreement: "Yes", "Exactly", "That's spot on", "You're correct", "I agree", "This is true".
  - Praise of the content: "Superb recommendations", "Good list", "Important study", "This is a
    massive trial that provides vital information". Praise counts even if it comes with a plug.
  These are not approval: making their own point on the same subject, even one that fits what
  the other post says; explaining or adding detail; answering a question; "yes" to a question;
  "interesting"; asking; thanking; congratulating; looking forward to results ("Eager to see
  the outcome!"); promoting their own episode, article or guide; agreeing with one person
  while the claim is someone else's; praise followed by "but" or "on the other hand".
- "backs": if there are approving words, the claim they approve of, copied exactly from the
  other post. Otherwise null.
  - It must be a statement, never a question or a topic heading, and it must make sense alone.
  - If they agree with only part ("true, but..."), copy only that part.
  - Copy one continuous passage from one post, character for character, 400 characters at
    most. For a list or a study, copy the most important recommendations or findings. Keep
    words that limit it, such as "may", "in mice" or "not".

When unsure whether the creator approves of something, use null."""


class _ReaderOutput(BaseModel):
    makes_health_point: bool
    about: str = Field(description="Neutral topic or question the creator was responding to")
    approving_words: str | None = Field(description="Creator's approving words, copied, or null")
    backs: str | None = Field(description="The claim they approve of, copied exactly, or null")


@dataclass(frozen=True)
class ReplyReading:
    """The only things an answer learns about the posts a creator replied to or quoted."""

    about: str = ""
    backs: str = ""
    backs_author: str = ""


_QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"})


def _plain(text: str) -> str:
    return " ".join(html.unescape(text).translate(_QUOTES).split()).lower()


def _backed_claim(output: _ReaderOutput, hit: dict) -> tuple[str, str]:
    """(claim, author) the creator backed, else blanks.

    Both halves are checked: the creator really wrote the approving words, and someone else's
    post really contains the claim, word for word. A question is never a claim.
    """
    claim = " ".join((output.backs or "").split()).strip(' "“”')
    approval = _plain(output.approving_words or "")
    if not claim or not approval or claim.endswith("?") or len(claim) > MAX_BACKED_CHARS:
        return "", ""
    if approval not in _plain(_own_text(hit)):
        return "", ""
    for post in _context_posts(hit):
        if post.handle and not post.by_creator and _plain(claim) in _plain(post.text):
            return claim, f"@{post.handle}"
    return "", ""


def _own_text(hit: dict) -> str:
    raw = hit["own_text"] if "own_text" in hit else (hit.get("content") or "")
    return str(raw or "")


def _prompt(hit: dict) -> str:
    own = _own_text(hit)[:MAX_OWN_CHARS]
    return (
        f"<other_peoples_posts>\n{others_context(hit)[:MAX_OTHERS_CHARS]}\n</other_peoples_posts>\n\n"
        f"<creators_words>\n@{hit.get('author_handle')}: {own}\n</creators_words>"
    )


def _read(hits: list[dict], settings: Settings, model: str) -> list[_ReaderOutput | None]:
    """One reading per hit, in order; None for any that failed."""
    if not hits:
        return []
    reader = get_claude_reply_model(settings, model).with_structured_output(
        _ReaderOutput, method="json_schema", include_raw=True
    )
    results = reader.batch(
        [[SystemMessage(READER_SYSTEM), HumanMessage(_prompt(hit))] for hit in hits],
        config={"max_concurrency": MAX_PARALLEL, "tags": ["nostream"]},
        return_exceptions=True,
    )
    outputs: list[_ReaderOutput | None] = []
    for result in results:
        if isinstance(result, Exception):
            outputs.append(None)
            continue
        if (raw := result.get("raw")) is not None:
            record_usage("anthropic", model, raw.usage_metadata)
        outputs.append(result.get("parsed"))
    if failed := outputs.count(None):
        logger.warning("%s could not read %d of %d replies", model, failed, len(hits))
    return outputs


def read_replies(hits: list[dict], settings: Settings) -> list[tuple[dict, ReplyReading | None]]:
    """Pair each hit with a reading of its reply, leaving out replies that say nothing.

    Posts with nobody else's words in them need no reading. If one can't be read, it keeps the
    creator's words and loses the context: other people's text is never passed on instead.
    """
    replies = [i for i, hit in enumerate(hits) if others_context(hit)]
    with timed("replies_read_ms") if replies else nullcontext():
        outputs = dict(zip(
            replies, _read([hits[i] for i in replies], settings, settings.anthropic_reply_model)
        ))
    approvals = [i for i, out in outputs.items() if out and _backed_claim(out, hits[i])[0]]
    with timed("replies_confirm_ms") if approvals else nullcontext():
        confirmed = dict(zip(
            approvals, _read([hits[i] for i in approvals], settings, settings.anthropic_approval_model)
        ))

    paired: list[tuple[dict, ReplyReading | None]] = []
    for i, hit in enumerate(hits):
        output = outputs.get(i)
        if output is None:
            paired.append((hit, None))
            continue
        second = confirmed.get(i)
        backs, author = _backed_claim(second, hit) if second else ("", "")
        if output.makes_health_point or backs:
            paired.append((hit, ReplyReading(
                about=output.about.strip(),
                backs=backs,
                backs_author=author,
            )))
    return paired
