from health_agent.config import Settings
from health_agent.models import (
    get_claude_classifier_model,
    get_claude_conversational_model,
    get_claude_judge_model,
    get_claude_synthesis_model,
    get_trusted_grok_model,
    get_unrestricted_grok_model,
)


def test_trusted_grok_model():
    settings = Settings(xai_api_key="test-key")
    model = get_trusted_grok_model(settings)
    from langchain_xai import ChatXAI

    assert isinstance(model, ChatXAI)
    assert model.disable_streaming == "tool_calling"
    assert model.reasoning == {"effort": "low"}


def test_unrestricted_grok_model():
    settings = Settings(xai_api_key="test-key")
    model = get_unrestricted_grok_model(settings)
    from langchain_xai import ChatXAI

    assert isinstance(model, ChatXAI)
    assert model.disable_streaming == "tool_calling"
    assert model.reasoning == {"effort": "medium"}


def test_claude_synthesis_model():
    settings = Settings(anthropic_api_key="test-key")
    model = get_claude_synthesis_model(settings)
    from langchain_anthropic import ChatAnthropic

    assert isinstance(model, ChatAnthropic)
    assert model.model == "claude-sonnet-5-5"
    assert model.max_tokens == 8192
    assert model.thinking == {"type": "between_tools"}


def test_claude_judge_and_classifier_models_disable_pre_response_thinking():
    settings = Settings(anthropic_api_key="test-key")
    judge = get_claude_judge_model(settings)
    classifier = get_claude_classifier_model(settings)
    conversational = get_claude_conversational_model(settings)

    assert judge.model == "claude-sonnet-5"
    assert judge.thinking == {"type": "disabled"}
    assert classifier.model == "claude-haiku-5-5"
    assert classifier.thinking == {"type": "disabled"}
    assert conversational.model == "claude-haiku-5-5"
    assert conversational.thinking == {"type": "disabled"}


def test_legacy_claude_override_omits_thinking_override():
    settings = Settings(anthropic_api_key="test-key", anthropic_synthesis_model="claude-sonnet-4-6")
    model = get_claude_synthesis_model(settings)

    assert model.model == "claude-sonnet-4-6"
    assert model.thinking is None
