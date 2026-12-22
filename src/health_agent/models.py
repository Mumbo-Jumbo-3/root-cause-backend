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


def _anthropic_thinking_kwargs(model: str) -> dict:
    # Claude 5.x models enable adaptive thinking by default, adding 5-7s TTFT and hidden output
    # tokens. Sonnet 5.5 uses "between_tools" to skip pre-response thinking; Sonnet 5 and Haiku 5.5
    # use "disabled". Older models (e.g. Sonnet 4.6) need no thinking override.
    if model == "claude-sonnet-5-5":
        return {"thinking": {"type": "between_tools"}}
    if model in ("claude-sonnet-5", "claude-haiku-5-5"):
        return {"thinking": {"type": "disabled"}}
    return {}


def get_unrestricted_grok_model(settings: Settings) -> ChatXAI:
    return ChatXAI(
        model=settings.unrestricted_xai_model,
        http_client=_search_client(settings.unrestricted_xai_model),
        api_key=settings.xai_api_key,
        disable_streaming="tool_calling",
        reasoning={"effort": settings.unrestricted_xai_reasoning_effort},
    )


def get_claude_synthesis_model(settings: Settings) -> ChatAnthropic:
    return ChatAnthropic(
        model=settings.anthropic_synthesis_model,
        api_key=settings.anthropic_api_key,
        max_tokens=8192,
        **_anthropic_thinking_kwargs(settings.anthropic_synthesis_model),
    )


def get_claude_conversational_model(settings: Settings) -> ChatAnthropic:
    return ChatAnthropic(
        model=settings.anthropic_conversational_model,
        api_key=settings.anthropic_api_key,
        **_anthropic_thinking_kwargs(settings.anthropic_conversational_model),
    )


def get_claude_judge_model(settings: Settings) -> ChatAnthropic:
    return ChatAnthropic(
        model=settings.anthropic_judge_model,
        api_key=settings.anthropic_api_key,
        **_anthropic_thinking_kwargs(settings.anthropic_judge_model),
    )


def get_claude_classifier_model(settings: Settings) -> ChatAnthropic:
    return ChatAnthropic(
        model=settings.anthropic_classifier_model,
        api_key=settings.anthropic_api_key,
        **_anthropic_thinking_kwargs(settings.anthropic_classifier_model),
    )


def get_claude_reply_model(settings: Settings, model: str) -> ChatAnthropic:
    # Replies are read one per call, in parallel. A slow one is worth less than the wait.
    return ChatAnthropic(
        model=model,
        api_key=settings.anthropic_api_key,
        max_tokens=1024,
        timeout=15,
        max_retries=1,
        **_anthropic_thinking_kwargs(model),
    )


@lru_cache(maxsize=2)
def voyage_client(api_key: str, *, post_matching: bool = False) -> voyageai.Client:
    # Keep in-flight matching calls bounded when the post budget expires.
    if post_matching:
        return voyageai.Client(api_key=api_key, timeout=5, max_retries=1)
    # Reuse clients across calls. Each client caches its own tokenizer, so building one per call leaks memory.
    # Retries ride out a transient 429 or 5xx, which would otherwise fail a whole deploy's ingest.
    return voyageai.Client(api_key=api_key, max_retries=3)
