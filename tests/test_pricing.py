from decimal import Decimal

import pytest

from health_agent.config import Settings
from health_agent.pricing import price_usage, unpriced_models, usage_by_node


def test_price_claude_subtracts_cache_reads_and_both_write_ttls_from_normalized_input():
    records = [
        # Haiku: 10 base + 1 hit + 5 writes + 15 output = 31
        {"provider": "anthropic", "model": "claude-haiku-4-5-20251001", "usage": {
            "input_tokens": 24, "output_tokens": 3,
            "input_token_details": {"cache_read": 10, "cache_creation": 4},
        }},
        # Sonnet: 30 base + 3 hits + 15 short + 12 long + 15 output = 75
        {"provider": "anthropic", "model": "claude-sonnet-4-6", "usage": {
            "input_tokens": 26, "output_tokens": 1,
            "input_token_details": {
                "cache_read": 10, "cache_creation": 0,
                "ephemeral_5m_input_tokens": 4, "ephemeral_1h_input_tokens": 2,
            },
        }},
    ]
    assert price_usage(records) == {
        "pricing_version": "2026-12-22",
        "upstream_cost_micro_usd": 106,
        "user_charge_micro_usd": 318,
    }


def test_round_once_after_combining_voyage_with_exact_xai_cost_including_tools():
    records = [
        {"provider": "xai", "model": "grok-4.3", "usage": {
            "cost_in_usd_ticks": 50_001_600,
            "server_side_tool_usage_details": {"x_posts_fetched": 1},
        }},
        {"provider": "voyage", "model": "voyage-4-large", "usage": {"total_tokens": 2}},
        {"provider": "voyage", "model": "rerank-2.5", "usage": {"total_tokens": 2}},
    ]
    # 5000.16 + 0.24 + 0.10 = 5000.50
    assert price_usage(records, Decimal("2.5")) == {
        "pricing_version": "2026-12-22",
        "upstream_cost_micro_usd": 5001,
        "user_charge_micro_usd": 12503,
    }


def test_xai_without_ticks_uses_billable_items_then_calls_then_one_search_per_branch():
    def cost(tool_usage, inputs=18):
        record = {"provider": "xai", "model": "grok-4.3", "usage": {
            "input_tokens": inputs, "input_tokens_details": {"cached_tokens": 10},
            "output_tokens": 5, "output_tokens_details": {"reasoning_tokens": 3},
            "server_side_tool_usage_details": tool_usage,
        }}
        return price_usage([record])["upstream_cost_micro_usd"]

    # 10 uncached + 10 cached + 5 output, including reasoning = 24.50
    assert cost({"x_search_calls": 4, "x_posts_fetched": 3, "x_users_fetched": 1}) == 25_025
    assert cost({"x_search_calls": 4, "x_posts_fetched": 0, "x_users_fetched": 0}) == 25
    assert cost({"x_search_calls": 2}) == 10_025
    assert cost(None) == 5_025
    assert cost({"x_search_calls": 0}, inputs=200_000) == 500_004


def test_grok_4_7_without_ticks_uses_its_own_rates_and_doubles_long_prompts():
    def cost(inputs):
        record = {"provider": "xai", "model": "grok-4.7", "usage": {
            "input_tokens": inputs, "input_tokens_details": {"cached_tokens": 1_000},
            "output_tokens": 1_000,
            "server_side_tool_usage_details": {"x_posts_fetched": 0},
        }}
        return price_usage([record])["upstream_cost_micro_usd"]

    # 1000 uncached ($2/M) + 1000 cached ($0.50/M) + 1000 output ($6/M)
    assert cost(2_000) == 2_000 + 500 + 6_000
    # From 200k prompt tokens, every token costs double.
    assert cost(200_000) == 2 * (398_000 + 500 + 6_000)


def test_xai_null_usage_fields_count_as_missing():
    def cost(tool_usage):
        record = {"provider": "xai", "model": "grok-4.3", "usage": {
            "cost_in_usd_ticks": None, "input_tokens": None,
            "input_tokens_details": {"cached_tokens": None}, "output_tokens": None,
            "server_side_tool_usage_details": tool_usage,
        }}
        return price_usage([record])["upstream_cost_micro_usd"]

    assert cost({"x_posts_fetched": 2, "x_users_fetched": None}) == 10_000
    assert cost({"x_posts_fetched": None, "x_users_fetched": None, "x_search_calls": None}) == 5_000


def test_invalid_money_inputs_cannot_generate_negative_charges():
    import pytest

    record = {"provider": "xai", "model": "grok-4.3", "usage": {"cost_in_usd_ticks": 1_000_000}}
    with pytest.raises(ValueError):
        price_usage([record], Decimal("-1"))
    with pytest.raises(ValueError):
        price_usage([record, {**record, "usage": {"cost_in_usd_ticks": -1}}])


def test_every_default_model_is_priced_and_an_unpriced_one_is_named():
    assert unpriced_models(Settings()) == []
    settings = Settings(anthropic_synthesis_model="claude-opus-9", embedding_model="voyage-9")
    assert unpriced_models(settings) == ["claude-opus-9", "voyage-9"]


def test_claude_5_and_5_5_models_price_accurately_including_haiku_long_context():
    # Sonnet 5.5: 1000 in ($2/M = 2000 micro) + 1000 out ($10/M = 10000 micro) = 12000 micro-USD
    sonnet_5_5 = {"provider": "anthropic", "model": "claude-sonnet-5-5", "usage": {
        "input_tokens": 1_000, "output_tokens": 1_000,
    }}
    assert price_usage([sonnet_5_5])["upstream_cost_micro_usd"] == 12_000

    # Haiku 5.5 <=100k: 10_000 in ($0.10/M = 1000 micro) + 2_000 out ($0.50/M = 1000 micro) = 2000
    haiku_short = {"provider": "anthropic", "model": "claude-haiku-5-5", "usage": {
        "input_tokens": 10_000, "output_tokens": 2_000,
    }}
    assert price_usage([haiku_short])["upstream_cost_micro_usd"] == 2_000

    # Haiku 5.5 >100k: 5x tier -> 100_001 in ($0.50/M = 50000.5 micro) + 1_000 out ($2.50/M = 2500) = 52501
    haiku_long = {"provider": "anthropic", "model": "claude-haiku-5-5", "usage": {
        "input_tokens": 100_001, "output_tokens": 1_000,
    }}
    assert price_usage([haiku_long])["upstream_cost_micro_usd"] == 52_501


def test_usage_by_node_adds_up_to_price_usage_with_tokens_per_provider():
    records = [
        {"node": "classify_womens_health", "provider": "anthropic", "model": "claude-haiku-5-5",
         "usage": {"input_tokens": 500, "output_tokens": 80,
                   "input_token_details": {"cache_read": 200, "ephemeral_5m_input_tokens": 100}}},
        {"node": "classify_womens_health", "provider": "voyage", "model": "voyage-4-large",
         "usage": {"total_tokens": 42}},
        {"node": "trusted_search", "provider": "voyage", "model": "rerank-2.5",
         "usage": {"total_tokens": 3500}},
        {"node": "unrestricted_grok_search", "provider": "xai", "model": "grok-4.7",
         "usage": {"input_tokens": 1200, "output_tokens": None,
                   "input_tokens_details": {"cached_tokens": 300},
                   "cost_in_usd_ticks": 125_400_000}},
        {"node": "claude_synthesize", "provider": "anthropic", "model": "claude-sonnet-5-5",
         "usage": {"input_tokens": 20_000, "output_tokens": 1_200,
                   "input_token_details": {"cache_read": 1_500, "cache_creation": 500}}},
    ]

    nodes = usage_by_node(records)

    total = price_usage(records)["upstream_cost_micro_usd"] / 1e6
    assert sum(n["cost_usd"] for n in nodes.values()) == pytest.approx(total, abs=5e-7)
    assert list(nodes) == [
        "classify_womens_health", "trusted_search", "unrestricted_grok_search", "claude_synthesize",
    ]
    assert nodes["classify_womens_health"] == {
        "cost_usd": nodes["classify_womens_health"]["cost_usd"],
        "calls": 2, "models": ["claude-haiku-5-5", "voyage-4-large"],
        "input_tokens": 500, "output_tokens": 80,
        "cache_read_tokens": 200, "cache_write_tokens": 100, "voyage_tokens": 42,
    }
    assert nodes["unrestricted_grok_search"]["cost_usd"] == 0.012540
    assert nodes["unrestricted_grok_search"]["output_tokens"] == 0  # null counts as missing
    assert nodes["unrestricted_grok_search"]["cache_read_tokens"] == 300
    assert nodes["claude_synthesize"]["cache_write_tokens"] == 500
    assert "voyage_tokens" not in nodes["claude_synthesize"]
    assert usage_by_node([]) == {}
