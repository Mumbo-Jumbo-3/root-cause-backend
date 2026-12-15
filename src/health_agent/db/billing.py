"""Immutable settlements and the creator balances funded by them."""

from datetime import datetime
from uuid import UUID

from sqlalchemy import BigInteger, DateTime, ForeignKey, Integer, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from health_agent.db.models import Base, utc_now


class CreatorAccount(Base):
    __tablename__ = "creator_accounts"

    x_user_id: Mapped[str] = mapped_column(Text, primary_key=True)
    latest_handle: Mapped[str] = mapped_column(Text)
    claimable_balance_micro_usd: Mapped[int] = mapped_column(BigInteger, server_default="0")
    lifetime_earned_micro_usd: Mapped[int] = mapped_column(BigInteger, server_default="0")
    lifetime_withdrawn_micro_usd: Mapped[int] = mapped_column(BigInteger, server_default="0")
    lifetime_converted_micro_usd: Mapped[int] = mapped_column(BigInteger, server_default="0")


class QueryBillingRecord(Base):
    __tablename__ = "query_billing_records"
    __table_args__ = (UniqueConstraint("thread_id", "message_id"),)

    id: Mapped[UUID] = mapped_column(primary_key=True)  # server-generated graph run ID
    user_id: Mapped[UUID] = mapped_column(ForeignKey("credit_accounts.user_id"))
    thread_id: Mapped[str] = mapped_column(ForeignKey("threads.thread_id"))
    message_id: Mapped[str] = mapped_column(Text)
    pricing_version: Mapped[str] = mapped_column(Text)
    multiplier: Mapped[str] = mapped_column(Text)
    usage_records: Mapped[list[dict]] = mapped_column(JSONB)
    upstream_cost_micro_usd: Mapped[int] = mapped_column(BigInteger)
    user_charge_micro_usd: Mapped[int] = mapped_column(BigInteger)
    promo_debit_micro_usd: Mapped[int] = mapped_column(BigInteger)
    paid_debit_micro_usd: Mapped[int] = mapped_column(BigInteger)
    funded_paid_micro_usd: Mapped[int] = mapped_column(BigInteger)
    absorbed_micro_usd: Mapped[int] = mapped_column(BigInteger)
    creator_share_micro_usd: Mapped[int] = mapped_column(BigInteger)
    remaining_balance_micro_usd: Mapped[int] = mapped_column(BigInteger)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class QueryCreatorAttribution(Base):
    __tablename__ = "query_creator_attributions"

    billing_record_id: Mapped[UUID] = mapped_column(ForeignKey("query_billing_records.id"), primary_key=True)
    x_user_id: Mapped[str] = mapped_column(ForeignKey("creator_accounts.x_user_id"), primary_key=True)
    weight_chars: Mapped[str] = mapped_column(Text)
    share_bps: Mapped[int] = mapped_column(Integer)
    amount_micro_usd: Mapped[int] = mapped_column(BigInteger)
