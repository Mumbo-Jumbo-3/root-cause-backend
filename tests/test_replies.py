"""What reaches an answer from the posts creators reply to or quote."""

from types import SimpleNamespace
from unittest.mock import patch

from health_agent import replies
from health_agent.config import Settings
from health_agent.replies import _backed_claim, _ReaderOutput, read_replies

SETTINGS = Settings(anthropic_api_key="test")


def _hit(own: str, context: str = "[Context — @Stranger]: Creatine aids memory &amp; mood. Buy mine.") -> dict:
    return {"author_handle": "hubermanlab", "own_text": own, "context": context}


def _output(**fields) -> _ReaderOutput:
    base = {"makes_health_point": True, "about": "creatine", "approving_words": None, "backs": None}
    return _ReaderOutput(**{**base, **fields})


AGREES = _output(approving_words="Exactly", backs="Creatine aids memory & mood.")


def test_a_backed_claim_must_be_word_for_word_in_someone_elses_post():
    hit = _hit("Exactly.")
    assert _backed_claim(AGREES, hit) == ("Creatine aids memory & mood.", "@Stranger")
    paraphrase = _output(approving_words="Exactly", backs="Creatine improves memory.")
    assert _backed_claim(paraphrase, hit) == ("", "")
    own_post = _hit("Exactly.", "[Context — @HubermanLab]: Creatine aids memory & mood.")
    assert _backed_claim(AGREES, own_post) == ("", "")


def test_approval_must_be_in_the_creators_own_words():
    assert _backed_claim(AGREES, _hit("Eager to see the outcome!")) == ("", "")
    assert _backed_claim(_output(backs="Creatine aids memory & mood."), _hit("Exactly.")) == ("", "")


def test_a_question_is_never_a_backed_claim():
    hit = _hit("Yes.", "[Context — @s]: Does creatine cause hair loss?")
    output = _output(approving_words="Yes", backs="Does creatine cause hair loss?")
    assert _backed_claim(output, hit) == ("", "")


def _read_with(answers: dict[str, dict[str, _ReaderOutput | None]], hits: list[dict]):
    """Run read_replies with canned outputs per model, keyed by the creator's words."""
    calls = []

    def fake_read(batch, _settings, model):
        calls.append((model, [hit["own_text"] for hit in batch]))
        return [answers[model][hit["own_text"]] for hit in batch]

    with patch.object(replies, "_read", side_effect=fake_read):
        return read_replies(hits, SETTINGS), calls


def test_only_proposed_approvals_are_confirmed_and_both_must_agree():
    small, strong = SETTINGS.anthropic_reply_model, SETTINGS.anthropic_approval_model
    hits = [_hit("Exactly."), _hit("Exactly, though."), _hit("Take 5 g."), _hit("Alone.", "")]
    results, calls = _read_with(
        {
            small: {"Exactly.": AGREES, "Exactly, though.": AGREES, "Take 5 g.": _output()},
            strong: {"Exactly.": AGREES, "Exactly, though.": _output()},
        },
        hits,
    )
    assert calls == [
        (small, ["Exactly.", "Exactly, though.", "Take 5 g."]),
        (strong, ["Exactly.", "Exactly, though."]),
    ]
    assert [hit["own_text"] for hit, _ in results] == [hit["own_text"] for hit in hits]
    assert [reading.backs if reading else None for _, reading in results] == [
        "Creatine aids memory & mood.", "", "", None,
    ]


def test_replies_that_say_nothing_are_left_out_and_unread_ones_lose_context():
    small, strong = SETTINGS.anthropic_reply_model, SETTINGS.anthropic_approval_model
    silent = {"makes_health_point": False}
    results, _ = _read_with(
        {
            small: {
                "Eager to see it!": _output(**silent),
                "Exactly": AGREES.model_copy(update=silent),
                "Failed.": None,
            },
            strong: {"Exactly": AGREES},
        },
        [_hit("Eager to see it!"), _hit("Exactly"), _hit("Failed.")],
    )
    # A bare "Exactly" is kept for the claim it backs.
    assert [(hit["own_text"], bool(reading)) for hit, reading in results] == [
        ("Exactly", True), ("Failed.", False),
    ]


def test_a_failed_call_counts_as_unread_and_good_ones_are_billed():
    usage = {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}
    batch = [{"raw": SimpleNamespace(usage_metadata=usage), "parsed": AGREES}, TimeoutError()]
    model = SimpleNamespace(
        with_structured_output=lambda *a, **k: SimpleNamespace(batch=lambda *a, **k: batch)
    )
    with (
        patch.object(replies, "get_claude_reply_model", return_value=model),
        patch.object(replies, "record_usage") as record,
    ):
        assert replies._read([_hit("a"), _hit("b")], SETTINGS, "claude-haiku-5-5") == [AGREES, None]
    record.assert_called_once_with("anthropic", "claude-haiku-5-5", usage)
