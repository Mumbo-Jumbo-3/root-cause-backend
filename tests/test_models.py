import httpx
from langchain_anthropic import ChatAnthropic
from langchain_xai import ChatXAI

from health_agent.config import Settings
from health_agent.models import (
    CLAUDE_CLASSIFIER_MAX_RETRIES,
    CLAUDE_CLASSIFIER_TIMEOUT_SECONDS,
    CLAUDE_CONVERSATIONAL_MAX_RETRIES,
    CLAUDE_CONVERSATIONAL_TIMEOUT_SECONDS,
    CLAUDE_JUDGE_MAX_RETRIES,
    CLAUDE_JUDGE_TIMEOUT_SECONDS,
    CLAUDE_REPLY_MAX_RETRIES,
    CLAUDE_REPLY_TIMEOUT_SECONDS,
    CLAUDE_SYNTHESIS_MAX_RETRIES,
    CLAUDE_SYNTHESIS_TIMEOUT_SECONDS,
    GROK_SEARCH_MAX_RETRIES,
    GROK_SEARCH_TIMEOUT,
    VOYAGE_INGEST_MAX_RETRIES,
    VOYAGE_INGEST_TIMEOUT_SECONDS,
    VOYAGE_MAX_RETRIES,
    VOYAGE_TIMEOUT_SECONDS,
    get_claude_classifier_model,
    get_claude_conversational_model,
    get_claude_judge_model,
    get_claude_reply_model,
    get_claude_synthesis_model,
    get_unrestricted_grok_model,
    voyage_client,
)


def test_unrestricted_grok_model():
    settings = Settings(xai_api_key="test-key")
    model = get_unrestricted_grok_model(settings)

    assert isinstance(model, ChatXAI)
    assert model.disable_streaming == "tool_calling"
    assert model.reasoning == {"effort": "medium"}
    assert model.request_timeout == GROK_SEARCH_TIMEOUT
    assert model.max_retries == GROK_SEARCH_MAX_RETRIES
    assert model.root_client.timeout == GROK_SEARCH_TIMEOUT
    assert model.root_client.max_retries == GROK_SEARCH_MAX_RETRIES
    assert model.root_client._client.timeout == GROK_SEARCH_TIMEOUT
    assert model.root_async_client.timeout == GROK_SEARCH_TIMEOUT
    assert model.root_async_client.max_retries == GROK_SEARCH_MAX_RETRIES
    assert isinstance(GROK_SEARCH_TIMEOUT, httpx.Timeout)
    assert GROK_SEARCH_TIMEOUT.connect <= 15.0
    assert GROK_SEARCH_TIMEOUT.read >= 60.0


def test_claude_synthesis_model():
    settings = Settings(anthropic_api_key="test-key")
    model = get_claude_synthesis_model(settings)

    assert isinstance(model, ChatAnthropic)
    assert model.model == "claude-sonnet-5-5"
    assert model.max_tokens == 16000
    # Adaptive thinking (the API default) at high effort.
    assert model.thinking is None
    assert model.effort == "high"
    assert model.default_request_timeout == CLAUDE_SYNTHESIS_TIMEOUT_SECONDS
    assert model.max_retries == CLAUDE_SYNTHESIS_MAX_RETRIES
    assert model._client.timeout == CLAUDE_SYNTHESIS_TIMEOUT_SECONDS
    assert model._client.max_retries == CLAUDE_SYNTHESIS_MAX_RETRIES


def test_claude_judge_and_classifier_models_disable_pre_response_thinking():
    settings = Settings(anthropic_api_key="test-key")
    judge = get_claude_judge_model(settings)
    classifier = get_claude_classifier_model(settings)
    conversational = get_claude_conversational_model(settings)
    reply = get_claude_reply_model(settings, settings.anthropic_reply_model)

    assert judge.model == "claude-sonnet-5"
    assert judge.thinking == {"type": "disabled"}
    assert judge.default_request_timeout == CLAUDE_JUDGE_TIMEOUT_SECONDS
    assert judge.max_retries == CLAUDE_JUDGE_MAX_RETRIES

    assert classifier.model == "claude-haiku-5-5"
    assert classifier.thinking == {"type": "disabled"}
    assert classifier.default_request_timeout == CLAUDE_CLASSIFIER_TIMEOUT_SECONDS
    assert classifier.max_retries == CLAUDE_CLASSIFIER_MAX_RETRIES

    assert conversational.model == "claude-haiku-5-5"
    assert conversational.thinking == {"type": "disabled"}
    assert conversational.default_request_timeout == CLAUDE_CONVERSATIONAL_TIMEOUT_SECONDS
    assert conversational.max_retries == CLAUDE_CONVERSATIONAL_MAX_RETRIES

    assert reply.default_request_timeout == CLAUDE_REPLY_TIMEOUT_SECONDS
    assert reply.max_retries == CLAUDE_REPLY_MAX_RETRIES


def test_voyage_client_sets_bounded_timeouts_and_retry_budgets():
    voyage_client.cache_clear()
    try:
        runtime = voyage_client("test-key")
        ingest = voyage_client(
            "test-key",
            timeout=VOYAGE_INGEST_TIMEOUT_SECONDS,
            max_retries=VOYAGE_INGEST_MAX_RETRIES,
        )

        assert runtime is not ingest
        assert runtime._params["request_timeout"] == VOYAGE_TIMEOUT_SECONDS
        assert runtime.max_retries == VOYAGE_MAX_RETRIES
        assert ingest._params["request_timeout"] == VOYAGE_INGEST_TIMEOUT_SECONDS
        assert ingest.max_retries == VOYAGE_INGEST_MAX_RETRIES
    finally:
        voyage_client.cache_clear()


def test_legacy_claude_override_omits_thinking_override():
    settings = Settings(anthropic_api_key="test-key", anthropic_synthesis_model="claude-sonnet-4-6")
    model = get_claude_synthesis_model(settings)

    assert model.model == "claude-sonnet-4-6"
    assert model.thinking is None
