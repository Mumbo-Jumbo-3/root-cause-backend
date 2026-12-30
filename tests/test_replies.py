"""What reaches an answer from the posts creators reply to or quote."""

from types import SimpleNamespace
from unittest.mock import patch

from health_agent import replies
from health_agent.config import Settings
from health_agent.replies import (
    READER_SYSTEM,
    ReplyReading,
    _ReaderOutput,
    others_context,
    own_context,
    read_replies,
)

SETTINGS = Settings(anthropic_api_key="test")


def _hit(own: str, context: str = "[Context — @Stranger]: Creatine aids memory &amp; mood. Buy mine.") -> dict:
    return {"author_handle": "hubermanlab", "own_text": own, "context": context}


def _output(**fields) -> _ReaderOutput:
    return _ReaderOutput(**{"makes_health_point": True, "about": "creatine", **fields})


SILENT = _output(makes_health_point=False)


def test_a_reading_carries_only_the_topic():
    # Nothing in a reading can hold other people's words but the neutral topic.
    assert set(_ReaderOutput.model_fields) == {"makes_health_point", "about"}
    assert set(ReplyReading.__dataclass_fields__) == {"about"}
    assert "backs" not in READER_SYSTEM and "approving_words" not in READER_SYSTEM


def _read_with(answers: dict[str, _ReaderOutput | None], hits: list[dict]):
    """Run read_replies with canned outputs keyed by the creator's words."""
    calls = []

    def fake_read(batch, _settings, model):
        calls.append((model, [hit["own_text"] for hit in batch]))
        return [answers[hit["own_text"]] for hit in batch]

    with patch.object(replies, "_read", side_effect=fake_read):
        return read_replies(hits, SETTINGS), calls


def test_every_reply_is_read_once_by_the_reply_model():
    hits = [_hit("Exactly."), _hit("Take 5 g."), _hit("Alone.", "")]
    results, calls = _read_with({"Exactly.": SILENT, "Take 5 g.": _output()}, hits)
    # One round, one model; a post with nobody else's words needs no reading.
    assert calls == [(SETTINGS.anthropic_reply_model, ["Exactly.", "Take 5 g."])]
    assert [(hit["own_text"], reading) for hit, reading in results] == [
        ("Take 5 g.", ReplyReading(about="creatine")), ("Alone.", None),
    ]


def test_replies_that_say_nothing_are_left_out_and_unread_ones_lose_context():
    results, _ = _read_with(
        {"Eager to see it!": SILENT, "Exactly": SILENT, "Failed.": None},
        [_hit("Eager to see it!"), _hit("Exactly"), _hit("Failed.")],
    )
    # A bare "Exactly" says nothing once the claim it agreed with is withheld.
    assert [(hit["own_text"], bool(reading)) for hit, reading in results] == [("Failed.", False)]


def test_a_failed_call_counts_as_unread_and_good_ones_are_billed():
    usage = {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}
    batch = [{"raw": SimpleNamespace(usage_metadata=usage), "parsed": _output()}, TimeoutError()]
    seen = {}

    def fake_batch(_messages, config, **_kwargs):
        seen.update(config)
        return batch

    model = SimpleNamespace(
        with_structured_output=lambda *a, **k: SimpleNamespace(batch=fake_batch)
    )
    with (
        patch.object(replies, "get_claude_reply_model", return_value=model),
        patch.object(replies, "record_usage") as record,
    ):
        assert replies._read([_hit("a"), _hit("b")], SETTINGS, "claude-haiku-5-5") == [_output(), None]
    record.assert_called_once_with("anthropic", "claude-haiku-5-5", usage)
    # Synthesis takes at most this many trusted posts, so all replies are read in one round.
    assert seen["max_concurrency"] == SETTINGS.data_hub_trusted_max_posts


# ---- structured context_posts from Data Hub ----------------------------------------------


def _structured_hit(own: str, *posts: dict, **extra) -> dict:
    return {
        "author_handle": "hubermanlab", "author_x_user_id": "42", "own_text": own,
        # Older Data Hub's flat string: ignored whenever context_posts is present.
        "context": "[Context — @Ignored]: Never read when context_posts is sent.",
        "context_posts": list(posts), **extra,
    }


STRANGER = {"tweet_id": "1", "author_x_user_id": "7", "author_handle": "Stranger",
            "relation": "parent", "text": "Creatine aids memory &amp; mood. Buy mine."}
QUOTED_SELF = {"tweet_id": "2", "author_x_user_id": "42", "author_handle": "HubermanLab",
               "relation": "quote", "text": "I covered creatine last week."}


def test_structured_context_posts_split_creator_from_others_by_user_id():
    # Renamed account: the handle no longer matches, but the X user id does.
    renamed_self = {**QUOTED_SELF, "author_handle": "old_handle"}
    hit = _structured_hit("Exactly.", STRANGER, renamed_self)

    assert others_context(hit) == "[Context — @Stranger]: Creatine aids memory &amp; mood. Buy mine."
    assert own_context(hit) == "[Quoting @old_handle]: I covered creatine last week."


def test_structured_context_posts_fall_back_to_handles_without_user_ids():
    stranger = {**STRANGER, "author_x_user_id": "", "relation": "quote"}
    self_post = {**QUOTED_SELF, "author_x_user_id": "", "relation": "parent"}
    hit = _structured_hit("Exactly.", stranger, self_post, {"author_handle": "x", "text": "  "})

    assert others_context(hit) == "[Quoting @Stranger]: Creatine aids memory &amp; mood. Buy mine."
    assert own_context(hit) == "[Context — @HubermanLab]: I covered creatine last week."
    # An empty context_posts list means no context: the flat string is not parsed instead.
    assert others_context(_structured_hit("Exactly.")) == ""


def test_reading_time_is_recorded_only_when_replies_are_read():
    from health_agent.metering import metered

    def search(state):
        results, _ = _read_with({"Exactly.": _output()}, state["hits"])
        return {"results": results}

    read = metered(search)({"hits": [_hit("Exactly.")]})["node_telemetry"][0]["timings"]
    assert set(read) == {"replies_read_ms"}
    alone = metered(search)({"hits": [_hit("Alone.", "")]})["node_telemetry"][0]
    assert "timings" not in alone
