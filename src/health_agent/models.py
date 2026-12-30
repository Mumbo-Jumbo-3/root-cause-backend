from functools import lru_cache

import httpx
import voyageai
from langchain_anthropic import ChatAnthropic
from langchain_xai import ChatXAI

from health_agent.config import Settings
from health_agent.metering import record_usage

# Explicit HTTP timeout and retry budgets for upstream LLM / Voyage clients.
# Keep worst-case wall time bounded under Render's 100s/120s shutdown drain so a dead
# TCP socket degrades cleanly instead of stalling a user run.
CLAUDE_CLASSIFIER_TIMEOUT_SECONDS = 15.0
CLAUDE_CLASSIFIER_MAX_RETRIES = 1

CLAUDE_JUDGE_TIMEOUT_SECONDS = 20.0
CLAUDE_JUDGE_MAX_RETRIES = 1

CLAUDE_REPLY_TIMEOUT_SECONDS = 15.0
CLAUDE_REPLY_MAX_RETRIES = 1

CLAUDE_CONVERSATIONAL_TIMEOUT_SECONDS = 30.0
CLAUDE_CONVERSATIONAL_MAX_RETRIES = 1

# Synthesis streams in production (read timeout is per-chunk idle time, not total duration);
# 45s also covers non-streaming CLI answers while keeping 2 attempts under the 100s drain.
CLAUDE_SYNTHESIS_TIMEOUT_SECONDS = 45.0
CLAUDE_SYNTHESIS_MAX_RETRIES = 1

# Unrestricted Grok x_search legitimately runs 25-55s (non-streaming tool call).
# Tight connect timeout fails dead sockets fast; max_retries=0 avoids both a 150s stall
# and billing a duplicate x_search when xAI is simply slow.
GROK_SEARCH_TIMEOUT = httpx.Timeout(connect=10.0, read=75.0, write=15.0, pool=10.0)
GROK_SEARCH_MAX_RETRIES = 0

# voyageai passes max_retries to tenacity.stop_after_attempt(), so it counts TOTAL attempts
# (2 = 1 initial + 1 retry), unlike Anthropic/OpenAI which count retries after the first.
VOYAGE_TIMEOUT_SECONDS = 15.0
VOYAGE_MAX_RETRIES = 2
# Predeploy ingest embeds 128-chunk batches offline; allow more headroom and one extra retry.
VOYAGE_INGEST_TIMEOUT_SECONDS = 60.0
VOYAGE_INGEST_MAX_RETRIES = 3


def _search_client(model: str, timeout: httpx.Timeout = GROK_SEARCH_TIMEOUT) -> httpx.Client:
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

    return httpx.Client(timeout=timeout, event_hooks={"response": [capture]})


def _anthropic_thinking_kwargs(model: str) -> dict:
    # Claude 5.x models enable adaptive thinking by default, adding 5-7s TTFT and hidden output
    # tokens; the internal calls below don't need it. Sonnet 5.5 rejects "disabled" and takes
    # "between_tools" instead, though without tools it still thinks before about half its
    # answers. Older models (e.g. Sonnet 4.6) need no thinking override. Synthesis thinks.
    if model == "claude-sonnet-5-5":
        return {"thinking": {"type": "between_tools"}}
    if model in ("claude-sonnet-5", "claude-haiku-5-5"):
        return {"thinking": {"type": "disabled"}}
    return {}


def get_unrestricted_grok_model(settings: Settings) -> ChatXAI:
    return ChatXAI(
        model=settings.unrestricted_xai_model,
        http_client=_search_client(settings.unrestricted_xai_model, timeout=GROK_SEARCH_TIMEOUT),
        api_key=settings.xai_api_key,
        timeout=GROK_SEARCH_TIMEOUT,
        max_retries=GROK_SEARCH_MAX_RETRIES,
        disable_streaming="tool_calling",
        reasoning={"effort": settings.unrestricted_xai_reasoning_effort},
    )


def get_claude_synthesis_model(settings: Settings) -> ChatAnthropic:
    # Synthesis is where answer quality is made, so it thinks (adaptive, the default) at high
    # effort. Replayed over the frozen 2026-12-29 baselines, this thought before 98% of answers
    # (`between_tools` did on 56%, at random) and beat it 22-10 with 18 ties in the pairwise
    # judge, handling conflicts in 49/50 answers vs 45/50, for ~2.7s more mean TTFT and the
    # same p90. Medium effort almost never thought and lost to high 7-37. Thinking counts
    # toward max_tokens: the longest replayed answer used 4,951.
    return ChatAnthropic(
        model=settings.anthropic_synthesis_model,
        api_key=settings.anthropic_api_key,
        max_tokens=16000,
        timeout=CLAUDE_SYNTHESIS_TIMEOUT_SECONDS,
        max_retries=CLAUDE_SYNTHESIS_MAX_RETRIES,
        effort="high",
    )


def get_claude_conversational_model(settings: Settings) -> ChatAnthropic:
    return ChatAnthropic(
        model=settings.anthropic_conversational_model,
        api_key=settings.anthropic_api_key,
        timeout=CLAUDE_CONVERSATIONAL_TIMEOUT_SECONDS,
        max_retries=CLAUDE_CONVERSATIONAL_MAX_RETRIES,
        **_anthropic_thinking_kwargs(settings.anthropic_conversational_model),
    )


def get_claude_judge_model(settings: Settings) -> ChatAnthropic:
    return ChatAnthropic(
        model=settings.anthropic_judge_model,
        api_key=settings.anthropic_api_key,
        timeout=CLAUDE_JUDGE_TIMEOUT_SECONDS,
        max_retries=CLAUDE_JUDGE_MAX_RETRIES,
        **_anthropic_thinking_kwargs(settings.anthropic_judge_model),
    )


def get_claude_classifier_model(settings: Settings) -> ChatAnthropic:
    return ChatAnthropic(
        model=settings.anthropic_classifier_model,
        api_key=settings.anthropic_api_key,
        timeout=CLAUDE_CLASSIFIER_TIMEOUT_SECONDS,
        max_retries=CLAUDE_CLASSIFIER_MAX_RETRIES,
        **_anthropic_thinking_kwargs(settings.anthropic_classifier_model),
    )


def get_claude_reply_model(settings: Settings, model: str) -> ChatAnthropic:
    # Replies are read one per call, in parallel. A slow one is worth less than the wait.
    return ChatAnthropic(
        model=model,
        api_key=settings.anthropic_api_key,
        max_tokens=1024,
        timeout=CLAUDE_REPLY_TIMEOUT_SECONDS,
        max_retries=CLAUDE_REPLY_MAX_RETRIES,
        **_anthropic_thinking_kwargs(model),
    )


@lru_cache(maxsize=4)
def voyage_client(
    api_key: str,
    *,
    timeout: float = VOYAGE_TIMEOUT_SECONDS,
    max_retries: int = VOYAGE_MAX_RETRIES,
) -> voyageai.Client:
    # Reuse clients across calls. Each client caches its own tokenizer, so building one per call leaks memory.
    return voyageai.Client(api_key=api_key, timeout=timeout, max_retries=max_retries)
