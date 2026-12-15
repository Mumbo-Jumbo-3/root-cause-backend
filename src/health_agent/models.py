from functools import lru_cache

import httpx
import voyageai
from langchain_anthropic import ChatAnthropic
from langchain_xai import ChatXAI

from health_agent.config import Settings
from health_agent.metering import record_usage


def _search_client(model: str) -> httpx.Client:
    # ChatXAI strips Grok's billable item counts and exact cost during
    # normalization. All three tool-bound searches use non-streaming Responses.
    def capture(response: httpx.Response):
        if not response.is_success:
            return
        response.read()
        try:
            usage = response.json().get("usage")
        except (ValueError, AttributeError):
            return
        if isinstance(usage, dict):
            record_usage("xai", model, usage)

    return httpx.Client(event_hooks={"response": [capture]})


def get_trusted_grok_model(settings: Settings) -> ChatXAI:
    return ChatXAI(
        model=settings.trusted_xai_model,
        http_client=_search_client(settings.trusted_xai_model),
        api_key=settings.xai_api_key,
        disable_streaming="tool_calling",
        extra_body={"reasoning_effort": settings.trusted_xai_reasoning_effort},
    )


def get_unrestricted_grok_model(settings: Settings) -> ChatXAI:
    return ChatXAI(
        model=settings.unrestricted_xai_model,
        http_client=_search_client(settings.unrestricted_xai_model),
        api_key=settings.xai_api_key,
        disable_streaming="tool_calling",
        extra_body={"reasoning_effort": settings.unrestricted_xai_reasoning_effort},
    )


def get_claude_synthesis_model(settings: Settings) -> ChatAnthropic:
    return ChatAnthropic(
        model=settings.anthropic_synthesis_model,
        api_key=settings.anthropic_api_key,
    )


def get_claude_judge_model(settings: Settings) -> ChatAnthropic:
    return ChatAnthropic(
        model=settings.anthropic_judge_model,
        api_key=settings.anthropic_api_key,
    )


def get_claude_classifier_model(settings: Settings) -> ChatAnthropic:
    return ChatAnthropic(
        model=settings.anthropic_classifier_model,
        api_key=settings.anthropic_api_key,
    )


@lru_cache(maxsize=2)
def voyage_client(api_key: str, *, post_matching: bool = False) -> voyageai.Client:
    # Keep in-flight matching calls bounded when the post budget expires.
    if post_matching:
        return voyageai.Client(api_key=api_key, timeout=5, max_retries=1)
    # Reuse clients across calls. Each client caches its own tokenizer, so building one per call leaks memory.
    # Retries ride out a transient 429 or 5xx, which would otherwise fail a whole deploy's ingest.
    return voyageai.Client(api_key=api_key, max_retries=3)
