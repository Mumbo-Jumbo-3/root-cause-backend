"""Paid archives: their text is only for synthesis and never leaves the server.

Clients get a locked doc's title, author and section, plus where to buy the work. The
graph keeps full text internally (Claude reads it, and checkpoints store it), so every
output boundary redacts: the live stream, saved and shared threads, featured answers,
and the agent API. Answers themselves may still paraphrase these works.
"""

from __future__ import annotations

from typing import Any

# Keyed by the `author` frontmatter of the archive's resources.
LOCKED_ARCHIVES: dict[str, dict[str, str]] = {
    "Grimhood": {"url": "https://www.patreon.com/cw/grimmsapothecary", "label": "Patreon"},
    "George Ferman": {"url": "https://fitandball.gumroad.com/", "label": "Gumroad"},
}


def archive_lock(author: object) -> dict[str, str] | None:
    lock = LOCKED_ARCHIVES.get(str(author or ""))
    return dict(lock) if lock else None


def lock_doc(info: dict) -> dict:
    """A trace doc without its text when its archive is paid."""
    lock = archive_lock(info.get("author"))
    if lock is None:
        return info
    return {**info, "text": "", "locked": lock}


def _lock_detail(detail: Any, locked_ids: set[str]) -> Any:
    if not isinstance(detail, dict) or not isinstance(detail.get("docs"), dict):
        return detail
    docs = {}
    for key, info in detail["docs"].items():
        if isinstance(info, dict):
            info = lock_doc(info)
            if info.get("locked"):
                locked_ids.add(str(key))
        docs[key] = info
    return {**detail, "docs": docs}


def redact_trace(trace: Any) -> tuple[Any, set[str]]:
    """The trace with paid docs locked, and the evidence ids of those docs."""
    locked_ids: set[str] = set()
    if not isinstance(trace, dict) or not isinstance(trace.get("events"), list):
        return trace, locked_ids
    events = [
        {**event, "detail": _lock_detail(event["detail"], locked_ids)}
        if isinstance(event, dict) and "detail" in event
        else event
        for event in trace["events"]
    ]
    return {**trace, "events": events}, locked_ids


def redact_answer(message: dict) -> dict:
    """A serialized AI message (or featured answer) with no paid text in its trace or quotes."""
    if "research_trace" not in message and "citations" not in message:
        return message
    trace, locked_ids = redact_trace(message.get("research_trace"))
    out = dict(message)
    if "research_trace" in message:
        out["research_trace"] = trace
    if isinstance(message.get("citations"), list):
        out["citations"] = [
            {**c, "quote": ""}
            if isinstance(c, dict) and c.get("evidence_id") in locked_ids
            else c
            for c in message["citations"]
        ]
    return out


class StreamRedactor:
    """Redacts one run's live events.

    Docs arrive in phase events before synthesis starts; the synthesize event lists the
    evidence order that streamed citations index into.
    """

    def __init__(self) -> None:
        self.locked_ids: set[str] = set()
        self.evidence: list[str] = []

    def __call__(self, name: str, payload: dict) -> dict:
        if name == "phase":
            detail = payload.get("detail")
            if isinstance(detail, dict):
                if isinstance(detail.get("evidence"), list):
                    self.evidence = [str(e) for e in detail["evidence"]]
                return {**payload, "detail": _lock_detail(detail, self.locked_ids)}
        elif name == "token" and payload.get("citations"):
            return {**payload, "citations": [self._citation(c) for c in payload["citations"]]}
        return payload

    def _citation(self, citation: dict) -> dict:
        index = citation.get("document_index")
        known = isinstance(index, int) and 0 <= index < len(self.evidence)
        # Fail closed: a citation we can't place could be to a paid doc.
        if known and self.evidence[index] not in self.locked_ids:
            return citation
        return {**citation, "cited_text": ""}
