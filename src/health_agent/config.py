from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # A blank env var (e.g. an unset Render secret) keeps the default rather than "".
    model_config = {"env_ignore_empty": True}

    public_backend_url: str = "https://api.rootcausehealth.xyz"
    privy_app_id: str = ""
    privy_app_secret: str = ""
    # PEM public key from Privy Dashboard > Configuration > App settings.
    privy_verification_key: str = ""
    frontend_url: str = "https://rootcausehealth.xyz"
    billing_multiplier: Decimal = Field(default=Decimal("3"), ge=0)
    minimum_balance_micro_usd: int = Field(default=250_000, ge=0)
    # Below this, agents are told to mention the balance and the billing link.
    low_balance_micro_usd: int = Field(default=1_000_000, ge=0)
    # A run lock older than this is treated as abandoned by a crashed process.
    run_lock_ttl_seconds: int = Field(default=900, gt=0)
    stripe_secret_key: str = ""
    stripe_webhook_secret: str = ""
    # Creator payouts. The treasury secret is a base58 Solana keypair.
    solana_rpc_url: str = "https://api.mainnet-beta.solana.com"
    solana_treasury_secret: str = ""
    solana_priority_micro_lamports: int = Field(default=0, ge=0)
    usdc_mint: str = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
    treasury_reserve_buffer_bps: int = Field(default=12_000, ge=0)
    treasury_min_sol_lamports: int = Field(default=500_000_000, ge=0)
    treasury_alert_webhook_url: str = ""
    # Earnings wait this long before USDC withdrawal, so card disputes can surface first.
    creator_earnings_hold_days: int = Field(default=60, ge=0)
    payout_reconcile_seconds: int = Field(default=30, gt=0)
    treasury_check_seconds: int = Field(default=900, gt=0)
    voyage_api_key: str = ""
    anthropic_api_key: str = ""
    xai_api_key: str = ""
    data_hub_url: str = ""
    data_hub_api_key: str = ""
    data_hub_trusted_list: str = "root-cause:trusted"
    data_hub_womens_health_list: str = "root-cause:womens-health"
    # Cold-cache filtered HNSW scans on Neon can occasionally take >10s; wait rather than
    # dropping vetted Data Hub results for unvetted Grok fallback.
    data_hub_timeout_seconds: float = Field(default=15.0, gt=0)
    data_hub_fetch_limit: int = Field(default=100, ge=1, le=100)
    # Ceilings on relevant posts passed to synthesis; a guard on prompt size, not a quota.
    data_hub_trusted_max_posts: int = Field(default=40, ge=1, le=100)
    data_hub_womens_health_max_posts: int = Field(default=24, ge=1, le=100)
    data_hub_rerank_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    database_url: str = ""
    # Direct (non-pooled) connection for migrations; falls back to database_url.
    database_url_unpooled: str = ""

    unrestricted_xai_model: str = "grok-4.7"
    unrestricted_xai_reasoning_effort: str = "medium"
    anthropic_synthesis_model: str = "claude-sonnet-5-5"
    anthropic_conversational_model: str = "claude-haiku-5-5"
    anthropic_judge_model: str = "claude-sonnet-5"
    anthropic_classifier_model: str = "claude-haiku-5-5"
    # Reads what a creator does with the post they reply to or quote (replies.py). The small
    # model finds approval too readily, so the approval model must confirm each one it finds.
    anthropic_reply_model: str = "claude-haiku-5-5"
    anthropic_approval_model: str = "claude-sonnet-5-5"

    embedding_model: str = "voyage-4-large"

    reranker_model: str = "rerank-2.5"
    reranker_top_k: int = 12
    reranker_max_candidates: int = 80
    reranker_max_per_source: int = 5
    hnsw_ef_search: int = 100
    retrieval_strategy: Literal["legacy", "hybrid_v2"] = "legacy"
    retrieval_k: int = 10
    keyword_k: int = 30
    retrieval_fetch_k: int = 80
    keyword_fetch_k: int = 80
    rrf_k: int = 60
    keyword_weight: float = 0.4
    vector_weight: float = 0.6
    reranker_score_threshold: float = 0.3

    trusted_x_accounts: list[str] = [
        "helios_movement",
        "grimhood",
        "aestheticprimal",
        "hubermanlab",
        "foundmyfitness",
        "outdoctrination",
        "AJA_Cortes",
        "ChrisMasterjohn",
        "BradStanfieldMD",
        "theholisticnick",
    ]

    womens_health_x_accounts: list[str] = [
        "BioavailableNd",
        "iam_preethi",
        "LilyNicholsRDN",
        "celestialbe1ng",
    ]

    resources_dir: Path = Path("resources")
    chunk_size: int = 1000
    chunk_overlap: int = 200


def get_settings() -> Settings:
    return Settings()
