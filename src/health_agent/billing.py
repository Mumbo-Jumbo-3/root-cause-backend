"""Credit accounting. All amounts are integer micro-USD until the HTTP boundary."""

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import time
from datetime import datetime
from decimal import Decimal
from typing import Literal
from uuid import UUID

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select, text, tuple_
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from health_agent.attribution import allocate_shares
from health_agent.auth import Principal, require_balance, require_privy
from health_agent.config import get_settings
from health_agent.db import get_session_factory
from health_agent.db.billing import CreatorAccount, QueryBillingRecord, QueryCreatorAttribution
from health_agent.db.models import CreditAccount, CreditLedgerEntry
from health_agent.pricing import price_usage

MAX_DEBT = 50_000
PACKS_USD = (10, 25, 50)
STRIPE_API = "https://api.stripe.com"
STRIPE_TOLERANCE_SECONDS = 300
FULFILLING_EVENTS = ("checkout.session.completed", "checkout.session.async_payment_succeeded")

router = APIRouter()
logger = logging.getLogger(__name__)


def usd(micro: int) -> str:
    return f"{Decimal(micro).scaleb(-6):.6f}"


def usage(record: QueryBillingRecord) -> dict:
    return {
        "cost_usd": usd(record.user_charge_micro_usd),
        "creator_share_usd": usd(record.creator_share_micro_usd),
        "remaining_balance_usd": usd(record.remaining_balance_micro_usd),
    }


def settle(user_id: UUID, run_id: UUID, thread_id: str, message_id: str, values: dict) -> dict:
    """Debit one successful answer and accrue its creator pool in one transaction.

    Promo pays first. Paid may go at most MAX_DEBT below zero; Root Cause absorbs
    the rest. Only paid credit that existed before this run funds creators.
    """
    settings = get_settings()
    records = values["usage_records"]
    price = price_usage(records, settings.billing_multiplier)
    charge = price["user_charge_micro_usd"]
    with get_session_factory(settings).begin() as session:
        account = session.get(CreditAccount, user_id, with_for_update=True)
        promo = min(charge, account.promo_balance_micro_usd)
        paid = max(0, min(charge - promo, account.paid_balance_micro_usd + MAX_DEBT))
        funded = min(paid, max(account.paid_balance_micro_usd, 0))
        # A share that pays nothing writes nothing, so promo-only runs lock no creator rows.
        shares = [row for row in allocate_shares(values["creator_weights"], funded)
                  if row["amount_micro_usd"]]

        account.promo_balance_micro_usd -= promo
        account.paid_balance_micro_usd -= paid
        record = QueryBillingRecord(
            id=run_id, user_id=user_id, thread_id=thread_id, message_id=message_id,
            pricing_version=price["pricing_version"], multiplier=str(settings.billing_multiplier),
            usage_records=records, upstream_cost_micro_usd=price["upstream_cost_micro_usd"],
            user_charge_micro_usd=promo + paid, promo_debit_micro_usd=promo,
            paid_debit_micro_usd=paid, funded_paid_micro_usd=funded,
            absorbed_micro_usd=charge - promo - paid,
            creator_share_micro_usd=sum(row["amount_micro_usd"] for row in shares),
            remaining_balance_micro_usd=account.promo_balance_micro_usd + account.paid_balance_micro_usd,
        )
        session.add(record)
        session.add(CreditLedgerEntry(
            user_id=user_id, kind="query", idempotency_key=f"query:{run_id}",
            promo_delta_micro_usd=-promo, paid_delta_micro_usd=-paid,
        ))
        session.flush()

        # allocate_shares returns stable X ID order. Take creator locks in that
        # order after the credit lock, so conversions and payouts cannot deadlock.
        for row in shares:
            creator = CreatorAccount
            amount = row["amount_micro_usd"]
            session.execute(insert(creator).values(
                x_user_id=row["x_user_id"], latest_handle=row["handle"],
                claimable_balance_micro_usd=amount, lifetime_earned_micro_usd=amount,
            ).on_conflict_do_update(index_elements=[creator.x_user_id], set_={
                "latest_handle": row["handle"],
                "claimable_balance_micro_usd": creator.claimable_balance_micro_usd + amount,
                "lifetime_earned_micro_usd": creator.lifetime_earned_micro_usd + amount,
            }))
            session.add(QueryCreatorAttribution(
                billing_record_id=run_id, x_user_id=row["x_user_id"],
                weight_chars=str(row["weight_chars"]), share_bps=row["share_bps"],
                amount_micro_usd=amount,
            ))
        return usage(record)


def billing_url() -> str:
    return get_settings().frontend_url.rstrip("/") + "/billing"


def get_balance(user_id: UUID) -> dict:
    with get_session_factory(get_settings())() as session:
        account = session.get(CreditAccount, user_id)
        if account is None:
            raise HTTPException(404, "not found")
        return {
            "paid_balance_usd": usd(account.paid_balance_micro_usd),
            "promo_balance_usd": usd(account.promo_balance_micro_usd),
            "total_balance_usd": usd(account.promo_balance_micro_usd + account.paid_balance_micro_usd),
            "billing_url": billing_url(),
        }


@router.get("/v1/balance")
def balance(principal: Principal = Depends(require_balance)):
    return get_balance(principal.user_id)


def check_funds(session: Session, user_id: UUID) -> None:
    settings = get_settings()
    account = session.get(CreditAccount, user_id)
    total = account.promo_balance_micro_usd + account.paid_balance_micro_usd
    if total < settings.minimum_balance_micro_usd:
        raise HTTPException(402, {
            "code": "insufficient_credits",
            "billing_url": billing_url(),
            "minimum_balance_usd": usd(settings.minimum_balance_micro_usd),
            "total_balance_usd": usd(total),
        })


def acquire_run(session: Session, user_id: UUID, run_id: UUID) -> None:
    """Hold the user's single run slot, or 409 while another run is live."""
    claimed = session.execute(text("""
        INSERT INTO active_runs (user_id, run_id) VALUES (:user_id, :run_id)
        ON CONFLICT (user_id) DO UPDATE SET run_id = excluded.run_id, started_at = now()
         WHERE active_runs.started_at < now() - make_interval(secs => :ttl)
        RETURNING run_id
    """), {"user_id": user_id, "run_id": run_id, "ttl": get_settings().run_lock_ttl_seconds}).first()
    if claimed is None:
        raise HTTPException(409, "Another question is still being researched")


def release_run(user_id: UUID, run_id: UUID) -> None:
    with get_session_factory(get_settings()).begin() as session:
        session.execute(text("DELETE FROM active_runs WHERE user_id = :user_id AND run_id = :run_id"),
                        {"user_id": user_id, "run_id": run_id})


def unbilled(user_id: UUID) -> dict:
    """Usage of a run that produced no answer: nothing charged, nothing shared."""
    with get_session_factory(get_settings())() as session:
        account = session.get(CreditAccount, user_id)
        remaining = account.promo_balance_micro_usd + account.paid_balance_micro_usd
    return {"cost_usd": usd(0), "creator_share_usd": usd(0), "remaining_balance_usd": usd(remaining)}


# ---- Ledger -------------------------------------------------------------------


def encode_cursor(*parts) -> str:
    return base64.urlsafe_b64encode("|".join(map(str, parts)).encode()).decode().rstrip("=")


def decode_cursor(cursor: str) -> list[str]:
    try:
        return base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)).decode().split("|")
    except (ValueError, UnicodeDecodeError):
        raise HTTPException(422, "Invalid cursor") from None


def _parse_cursor(cursor: str) -> tuple[datetime, UUID]:
    try:
        created_at, entry_id = decode_cursor(cursor)
        return datetime.fromisoformat(created_at), UUID(entry_id)
    except ValueError:
        raise HTTPException(422, "Invalid cursor") from None


@router.get("/v1/billing/ledger")
def ledger(
    cursor: str | None = None,
    limit: int = Query(50, ge=1, le=100),
    principal: Principal = Depends(require_privy),
):
    query = select(CreditLedgerEntry).where(CreditLedgerEntry.user_id == principal.user_id)
    if cursor:
        query = query.where(
            tuple_(CreditLedgerEntry.created_at, CreditLedgerEntry.id) < _parse_cursor(cursor)
        )
    query = query.order_by(CreditLedgerEntry.created_at.desc(), CreditLedgerEntry.id.desc())
    with get_session_factory(get_settings())() as session:
        rows = session.scalars(query.limit(limit + 1)).all()
    page = rows[:limit]
    return {
        "items": [{
            "id": str(row.id),
            "kind": row.kind,
            "promo_delta_usd": usd(row.promo_delta_micro_usd),
            "paid_delta_usd": usd(row.paid_delta_micro_usd),
            "created_at": row.created_at.isoformat(),
        } for row in page],
        "next_cursor": encode_cursor(page[-1].created_at.isoformat(), page[-1].id) if len(rows) > limit else None,
    }


# ---- Stripe -------------------------------------------------------------------


def stripe_request(path: str, form: dict) -> dict:
    """Stripe API boundary. Tests replace this function."""
    response = httpx.post(
        STRIPE_API + path, data=form,
        auth=(get_settings().stripe_secret_key, ""), timeout=20,
    )
    response.raise_for_status()
    return response.json()


class Checkout(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pack_usd: Literal[10, 25, 50]


@router.post("/v1/billing/checkout")
def checkout(body: Checkout, principal: Principal = Depends(require_privy)):
    settings = get_settings()
    if not settings.stripe_secret_key:
        raise HTTPException(503, "Payments are not configured")
    front = settings.frontend_url.rstrip("/")
    user = str(principal.user_id)
    form = {
        "mode": "payment",
        "success_url": f"{front}/billing?checkout=success",
        "cancel_url": f"{front}/billing?checkout=cancel",
        "client_reference_id": user,
        "line_items[0][quantity]": "1",
        "line_items[0][price_data][currency]": "usd",
        "line_items[0][price_data][unit_amount]": str(body.pack_usd * 100),
        "line_items[0][price_data][product_data][name]": f"Root Cause credits (${body.pack_usd})",
        "metadata[user_id]": user,
        "metadata[pack_usd]": str(body.pack_usd),
        "payment_intent_data[metadata][user_id]": user,
    }
    try:
        created = stripe_request("/v1/checkout/sessions", form)
    except httpx.HTTPError:
        logger.exception("Stripe checkout session failed")
        raise HTTPException(502, "Payment provider unavailable") from None
    return {"url": created["url"]}


def verify_stripe_signature(payload: bytes, header: str, secret: str) -> dict:
    fields = [part.split("=", 1) for part in header.split(",") if "=" in part]
    timestamp = next((value for key, value in fields if key == "t"), "")
    signatures = [value for key, value in fields if key == "v1"]
    try:
        age = abs(time.time() - int(timestamp))
    except ValueError:
        raise HTTPException(400, "Invalid signature") from None
    expected = hmac.new(secret.encode(), timestamp.encode() + b"." + payload, hashlib.sha256).hexdigest()
    if age > STRIPE_TOLERANCE_SECONDS or not any(hmac.compare_digest(expected, s) for s in signatures):
        raise HTTPException(400, "Invalid signature")
    try:
        return json.loads(payload)
    except ValueError:
        raise HTTPException(400, "Invalid payload") from None


def _paid_pack(checkout_session: dict) -> tuple[UUID, int] | None:
    metadata = checkout_session.get("metadata") or {}
    try:
        pack = int(metadata.get("pack_usd"))
        user_id = UUID(metadata.get("user_id"))
    except (TypeError, ValueError):
        return None
    if (
        pack in PACKS_USD
        and checkout_session.get("mode") == "payment"
        and checkout_session.get("payment_status") == "paid"
        and checkout_session.get("currency") == "usd"
        and checkout_session.get("amount_total") == pack * 100
        and checkout_session.get("client_reference_id") == str(user_id)
    ):
        return user_id, pack
    return None


def fulfill(event: dict) -> str:
    event_id, kind = event.get("id"), event.get("type")
    if not isinstance(event_id, str) or not isinstance(kind, str):
        raise HTTPException(400, "Invalid event")
    with get_session_factory(get_settings()).begin() as session:
        first = session.execute(text("""
            INSERT INTO stripe_events (event_id, type) VALUES (:id, :type)
            ON CONFLICT DO NOTHING RETURNING event_id
        """), {"id": event_id, "type": kind}).first()
        if first is None:
            return "duplicate_event"
        if kind not in FULFILLING_EVENTS:
            return "ignored"
        checkout_session = (event.get("data") or {}).get("object") or {}
        paid = _paid_pack(checkout_session)
        if paid is None:
            if checkout_session.get("payment_status") != "paid":
                return "unpaid"  # delayed methods settle in async_payment_succeeded
            logger.error("Rejected Stripe checkout session %s", checkout_session.get("id"))
            return "rejected"
        user_id, pack = paid
        account = session.get(CreditAccount, user_id, with_for_update=True)
        if account is None:
            logger.error("Stripe checkout session %s names an unknown user", checkout_session.get("id"))
            return "rejected"
        # Checked under the account lock: two events for one session credit once.
        key = f"stripe:{checkout_session['id']}"
        if session.scalar(select(CreditLedgerEntry.id).where(CreditLedgerEntry.idempotency_key == key)):
            return "duplicate_session"
        amount = pack * 1_000_000
        account.paid_balance_micro_usd += amount  # nets any capped debt automatically
        session.add(CreditLedgerEntry(
            user_id=user_id, kind="stripe_topup", idempotency_key=key,
            promo_delta_micro_usd=0, paid_delta_micro_usd=amount,
        ))
        return "credited"


@router.post("/webhooks/stripe")
async def stripe_webhook(request: Request):
    secret = get_settings().stripe_webhook_secret
    if not secret:
        raise HTTPException(503, "Payments are not configured")
    payload = await request.body()
    event = verify_stripe_signature(payload, request.headers.get("stripe-signature", ""), secret)
    return {"received": True, "result": await asyncio.to_thread(fulfill, event)}
