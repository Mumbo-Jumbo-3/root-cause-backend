"""Public creator earnings, and private conversion and USDC withdrawal for verified X owners.

Lock order matches settlement: credit account, then creator account. Payout
rows are locked before their creator account only during reconciliation,
which never holds a credit lock.
"""

import base64
import json
import logging
from dataclasses import replace
from datetime import datetime, timedelta
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import text
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from health_agent import solana
from health_agent.auth import Principal, identity_accounts, live_accounts, require_privy, x_account
from health_agent.billing import usd
from health_agent.config import get_settings
from health_agent.db import get_session_factory
from health_agent.db.models import CreditAccount, CreditLedgerEntry

MIN_WITHDRAWAL_MICRO_USD = 10_000_000
UNSIGNED_GRACE = timedelta(minutes=5)

router = APIRouter()
logger = logging.getLogger(__name__)


# ---- Public profiles ----------------------------------------------------------

PROFILE = """
    SELECT c.x_user_id, c.latest_handle, c.claimable_balance_micro_usd, c.lifetime_earned_micro_usd,
           c.lifetime_withdrawn_micro_usd, c.lifetime_converted_micro_usd,
           (SELECT count(DISTINCT billing_record_id) FROM query_creator_attributions a
             WHERE a.x_user_id = c.x_user_id AND a.amount_micro_usd > 0) AS citation_count
      FROM creator_accounts c
"""


def profile(row) -> dict:
    return {
        "handle": row.latest_handle,
        "lifetime_earned_usd": usd(row.lifetime_earned_micro_usd),
        "claimable_balance_usd": usd(row.claimable_balance_micro_usd),
        "citation_count": row.citation_count,
    }


def _encode(*parts) -> str:
    return base64.urlsafe_b64encode("|".join(map(str, parts)).encode()).decode().rstrip("=")


def _decode(cursor: str) -> list[str]:
    try:
        return base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)).decode().split("|")
    except (ValueError, UnicodeDecodeError):
        raise HTTPException(422, "Invalid cursor") from None


@router.get("/v1/creators")
def leaderboard(cursor: str | None = None, limit: int = Query(50, ge=1, le=100)):
    where, params = "WHERE c.lifetime_earned_micro_usd > 0", {"limit": limit + 1}
    if cursor:
        try:
            earned, x_user_id = _decode(cursor)
            params.update(earned=int(earned), x_user_id=x_user_id)
        except ValueError:
            raise HTTPException(422, "Invalid cursor") from None
        # Earnings descend and ties ascend by X ID.
        where += (" AND (c.lifetime_earned_micro_usd < :earned"
                  " OR (c.lifetime_earned_micro_usd = :earned AND c.x_user_id > :x_user_id))")
    with get_session_factory(get_settings())() as session:
        rows = session.execute(text(
            PROFILE + where + " ORDER BY c.lifetime_earned_micro_usd DESC, c.x_user_id LIMIT :limit"
        ), params).all()
    page = rows[:limit]
    last = page[-1] if page else None
    return {
        "items": [profile(row) for row in page],
        "next_cursor": _encode(last.lifetime_earned_micro_usd, last.x_user_id) if len(rows) > limit else None,
    }


@router.get("/v1/creators/{handle}")
def creator_profile(handle: str):
    handle = handle.removeprefix("@").lower()
    with get_session_factory(get_settings())() as session:
        row = session.execute(text(
            PROFILE + " WHERE lower(c.latest_handle) = :handle"
            " ORDER BY c.lifetime_earned_micro_usd DESC, c.x_user_id LIMIT 1"
        ), {"handle": handle}).first()
    if row is None:
        raise HTTPException(404, "not found")
    return profile(row)


# ---- Private creator dashboard ------------------------------------------------


def withdrawable(session: Session, x_user_id: str, claimable: int) -> int:
    """Claimable less earnings still inside the hold. A card can be disputed months after
    payment, and USDC cannot be recalled, so newer earnings only convert to credit, and a
    conversion spends them first.

    Every earning inside the window is still held, and a conversion before the window could
    only have spent earnings that have since matured, so a running total over the window,
    floored at zero, is the held amount no conversion has spent."""
    events = session.execute(text("""
        SELECT r.created_at AS at, a.amount_micro_usd AS delta FROM query_creator_attributions a
          JOIN query_billing_records r ON r.id = a.billing_record_id
         WHERE a.x_user_id = :x AND r.created_at > now() - make_interval(days => :days)
        UNION ALL
        SELECT created_at, -amount_micro_usd FROM creator_payouts
         WHERE x_user_id = :x AND kind = 'credit_conversion'
           AND created_at > now() - make_interval(days => :days)
        ORDER BY at, delta
    """), {"x": x_user_id, "days": get_settings().creator_earnings_hold_days})
    held = 0
    for _, delta in events:
        held = max(0, held + delta)  # converting more than is held spends matured earnings
    return max(0, claimable - held)


def _with_x(principal: Principal, accounts: list[dict]) -> Principal:
    if (x := x_account(accounts)) is None:
        raise HTTPException(403, "Link a verified X account to manage creator earnings")
    return replace(principal, x_user_id=x[0], x_handle=x[1])


def require_creator(request: Request, principal: Principal = Depends(require_privy)) -> Principal:
    """The caller's verified X link, from their signed Privy identity token."""
    return _with_x(principal, identity_accounts(request, principal.privy_did))


def require_live_creator(principal: Principal = Depends(require_privy)) -> Principal:
    """The caller's X link read from Privy now, so unlinking X ends claim authority at once."""
    return _with_x(principal, live_accounts(principal.privy_did))


Creator = Annotated[Principal, Depends(require_creator)]
LiveCreator = Annotated[Principal, Depends(require_live_creator)]


@router.get("/v1/creator/me")
def me(creator: Creator):
    hold = {"earnings_hold_days": get_settings().creator_earnings_hold_days}
    with get_session_factory(get_settings())() as session:
        row = session.execute(text(PROFILE + " WHERE c.x_user_id = :x"), {"x": creator.x_user_id}).first()
        available = row and withdrawable(session, creator.x_user_id, row.claimable_balance_micro_usd)
    if row is None:
        return {"handle": creator.x_handle, "lifetime_earned_usd": usd(0),
                "claimable_balance_usd": usd(0), "withdrawable_balance_usd": usd(0), "citation_count": 0,
                "x_user_id": creator.x_user_id, "lifetime_withdrawn_usd": usd(0),
                "lifetime_converted_usd": usd(0), **hold}
    return {**profile(row), "handle": creator.x_handle or row.latest_handle,
            "x_user_id": creator.x_user_id, "withdrawable_balance_usd": usd(available),
            "lifetime_withdrawn_usd": usd(row.lifetime_withdrawn_micro_usd),
            "lifetime_converted_usd": usd(row.lifetime_converted_micro_usd), **hold}


def payout_view(row) -> dict:
    return {
        "id": str(row.id),
        "kind": row.kind,
        "amount_usd": usd(row.amount_micro_usd),
        "destination_address": row.destination_address,
        "status": row.status,
        "tx_signature": row.tx_signature,
        "created_at": row.created_at.isoformat(),
    }


@router.get("/v1/creator/payouts")
def payouts(creator: Creator, cursor: str | None = None, limit: int = Query(50, ge=1, le=100)):
    where, params = "WHERE x_user_id = :x", {"x": creator.x_user_id, "limit": limit + 1}
    if cursor:
        try:
            created_at, payout_id = _decode(cursor)
            params.update(created_at=datetime.fromisoformat(created_at), id=UUID(payout_id))
        except ValueError:
            raise HTTPException(422, "Invalid cursor") from None
        where += " AND (created_at, id) < (:created_at, :id)"
    with get_session_factory(get_settings())() as session:
        rows = session.execute(text(
            f"SELECT * FROM creator_payouts {where} ORDER BY created_at DESC, id DESC LIMIT :limit"
        ), params).all()
    page = rows[:limit]
    return {
        "items": [payout_view(row) for row in page],
        "next_cursor": _encode(page[-1].created_at.isoformat(), page[-1].id) if len(rows) > limit else None,
    }


def intent_key(idempotency_key: str | None = Header(None)) -> UUID:
    try:
        return UUID(idempotency_key or "")
    except ValueError:
        raise HTTPException(422, "Idempotency-Key must be a UUID, reused when retrying") from None


Intent = Annotated[UUID, Depends(intent_key)]


class Conversion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    amount_micro_usd: int = Field(gt=0)


class Withdrawal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    amount_micro_usd: int = Field(ge=MIN_WITHDRAWAL_MICRO_USD)
    destination_address: str = Field(min_length=32, max_length=44)


def _event(session: Session, payout_id, status: str, **detail) -> None:
    session.execute(text("""
        INSERT INTO creator_payout_events (payout_id, status, detail)
        VALUES (:id, :status, CAST(:detail AS jsonb))
    """), {"id": payout_id, "status": status, "detail": json.dumps(detail)})


def _replay(session: Session, creator: Principal, key: UUID, kind: str, amount: int,
            destination: str | None):
    """The payout already created for this intent, or None. A reused key must match."""
    row = session.execute(text(
        "SELECT * FROM creator_payouts WHERE x_user_id = :x AND idempotency_key = :key"
    ), {"x": creator.x_user_id, "key": key}).first()
    if row and (row.kind, row.amount_micro_usd, row.destination_address, row.user_id) != (
        kind, amount, destination, creator.user_id
    ):
        raise HTTPException(409, "Idempotency-Key was used for a different request")
    return row


def _lock_creator(session: Session, x_user_id: str):
    return session.execute(text(
        "SELECT * FROM creator_accounts WHERE x_user_id = :x FOR UPDATE"
    ), {"x": x_user_id}).first()


@router.post("/v1/creator/convert")
def convert(body: Conversion, creator: LiveCreator, key: Intent):
    amount = body.amount_micro_usd
    with get_session_factory(get_settings()).begin() as session:
        account = session.get(CreditAccount, creator.user_id, with_for_update=True)
        account_row = _lock_creator(session, creator.x_user_id)
        if existing := _replay(session, creator, key, "credit_conversion", amount, None):
            return payout_view(existing)
        if account_row is None or account_row.claimable_balance_micro_usd < amount:
            raise HTTPException(409, "Insufficient claimable balance")
        session.execute(text("""
            UPDATE creator_accounts
               SET claimable_balance_micro_usd = claimable_balance_micro_usd - :amount,
                   lifetime_converted_micro_usd = lifetime_converted_micro_usd + :amount
             WHERE x_user_id = :x
        """), {"amount": amount, "x": creator.x_user_id})
        row = session.execute(text("""
            INSERT INTO creator_payouts (x_user_id, user_id, kind, amount_micro_usd, status, idempotency_key)
            VALUES (:x, :user, 'credit_conversion', :amount, 'confirmed', :key) RETURNING *
        """), {"x": creator.x_user_id, "user": creator.user_id, "amount": amount, "key": key}).one()
        account.paid_balance_micro_usd += amount
        session.add(CreditLedgerEntry(
            user_id=creator.user_id, kind="credit_conversion", idempotency_key=f"conversion:{row.id}",
            promo_delta_micro_usd=0, paid_delta_micro_usd=amount,
        ))
        _event(session, row.id, "confirmed", kind="credit_conversion")
        return payout_view(row)


@router.post("/v1/creator/withdraw")
async def withdraw(body: Withdrawal, creator: LiveCreator, key: Intent):
    settings = get_settings()
    destination = solana.wallet_address(body.destination_address)
    if destination is None:
        raise HTTPException(422, "Enter a Solana wallet address")
    if not solana.configured(settings):
        raise HTTPException(503, "USDC withdrawals are not available yet")
    try:
        receivable = await run_in_threadpool(solana.receivable, solana.rpc(), settings, destination)
    except Exception as exc:
        logger.warning("Could not check withdrawal destination: %s", exc)
        raise HTTPException(503, "Could not check the wallet address. Try again.") from exc
    if not receivable:
        raise HTTPException(422, "Enter a personal Solana wallet address, not a program, token or mint address")
    row = await run_in_threadpool(reserve, creator, key, body.amount_micro_usd, str(destination))
    if row.status == "pending" and row.tx_signature is None:
        await run_in_threadpool(broadcast, row.id)
        await run_in_threadpool(check_reserves_safely)
    with get_session_factory(settings)() as session:
        row = session.execute(text("SELECT * FROM creator_payouts WHERE id = :id"), {"id": row.id}).one()
    return payout_view(row)


def reserve(creator: Principal, key: UUID, amount: int, destination: str):
    """Move the amount out of the claimable balance into a pending payout."""
    with get_session_factory(get_settings()).begin() as session:
        account_row = _lock_creator(session, creator.x_user_id)
        if existing := _replay(session, creator, key, "usdc_solana", amount, destination):
            return existing
        if account_row is None or account_row.claimable_balance_micro_usd < amount:
            raise HTTPException(409, "Insufficient claimable balance")
        if withdrawable(session, creator.x_user_id, account_row.claimable_balance_micro_usd) < amount:
            days = get_settings().creator_earnings_hold_days
            raise HTTPException(409, f"Earnings can be withdrawn {days} days after they are earned")
        session.execute(text("""
            UPDATE creator_accounts
               SET claimable_balance_micro_usd = claimable_balance_micro_usd - :amount,
                   lifetime_withdrawn_micro_usd = lifetime_withdrawn_micro_usd + :amount
             WHERE x_user_id = :x
        """), {"amount": amount, "x": creator.x_user_id})
        row = session.execute(text("""
            INSERT INTO creator_payouts
                (x_user_id, user_id, kind, amount_micro_usd, destination_address, status, idempotency_key)
            VALUES (:x, :user, 'usdc_solana', :amount, :destination, 'pending', :key) RETURNING *
        """), {"x": creator.x_user_id, "user": creator.user_id, "amount": amount,
               "destination": destination, "key": key}).one()
        _event(session, row.id, "pending", destination_address=destination)
        return row


def broadcast(payout_id: UUID) -> None:
    """Sign, persist, then send. Anything after persisting is settled by reconcile()."""
    settings = get_settings()
    client = solana.rpc()
    with get_session_factory(settings)() as session:
        row = session.execute(text("SELECT * FROM creator_payouts WHERE id = :id"), {"id": payout_id}).one()
    try:
        blockhash, last_valid = client.latest_blockhash()
        signed = solana.sign_transfer(settings, solana.wallet_address(row.destination_address),
                                      row.amount_micro_usd, blockhash, last_valid,
                                      memo=f"Root Cause creator payout {row.id}")
    except Exception as exc:
        logger.exception("Could not prepare payout %s", payout_id)
        refund(payout_id, f"Could not prepare the transfer: {type(exc).__name__}", ("pending",))
        return
    with get_session_factory(settings).begin() as session:
        updated = session.execute(text("""
            UPDATE creator_payouts
               SET status = 'submitted', tx_signature = :signature, signed_transaction = :tx,
                   last_valid_block_height = :height, updated_at = now()
             WHERE id = :id AND status = 'pending' AND tx_signature IS NULL
        """), {"id": payout_id, "signature": signed.signature, "tx": signed.transaction_b64,
               "height": signed.last_valid_block_height}).rowcount
        if not updated:
            return  # another worker owns this payout
        _event(session, payout_id, "submitted", tx_signature=signed.signature)
    try:
        client.send(signed.transaction_b64)
    except Exception as exc:
        # Unknown whether the network saw it. The signature decides later.
        logger.warning("Broadcast of payout %s uncertain: %s", payout_id, exc)
        with get_session_factory(settings).begin() as session:
            _event(session, payout_id, "broadcast_uncertain", error=str(exc)[:500])


def refund(payout_id: UUID, reason: str, from_statuses=("pending", "submitted")) -> bool:
    with get_session_factory(get_settings()).begin() as session:
        row = session.execute(text(
            "SELECT * FROM creator_payouts WHERE id = :id FOR UPDATE"), {"id": payout_id}).one()
        if row.status not in from_statuses:
            return False
        _lock_creator(session, row.x_user_id)
        session.execute(text("""
            UPDATE creator_accounts
               SET claimable_balance_micro_usd = claimable_balance_micro_usd + :amount,
                   lifetime_withdrawn_micro_usd = lifetime_withdrawn_micro_usd - :amount
             WHERE x_user_id = :x
        """), {"amount": row.amount_micro_usd, "x": row.x_user_id})
        session.execute(text("""
            UPDATE creator_payouts SET status = 'failed', failure_reason = :reason, updated_at = now()
             WHERE id = :id
        """), {"id": payout_id, "reason": reason})
        _event(session, payout_id, "failed", reason=reason, refunded_micro_usd=row.amount_micro_usd)
        return True


def reconcile(payout_id: UUID) -> str:
    """Advance one open payout from chain state. Returns its resulting status."""
    settings = get_settings()
    client = solana.rpc()
    with get_session_factory(settings).begin() as session:
        row = session.execute(text(
            "SELECT * FROM creator_payouts WHERE id = :id FOR UPDATE SKIP LOCKED"), {"id": payout_id}).first()
        if row is None or row.status not in ("pending", "submitted"):
            return row.status if row else "locked"
        if row.tx_signature is None:
            age = session.execute(text("SELECT now() - :at"), {"at": row.created_at}).scalar()
            if age < UNSIGNED_GRACE:
                return "pending"
    if row.tx_signature is None:
        # Never signed, so it can never land.
        return "failed" if refund(payout_id, "Transfer was never sent", ("pending",)) else "pending"

    status = client.status(row.tx_signature)
    if status is not None:
        # Only a finalized result is final: a failure on a dropped fork can still
        # land and succeed on the canonical one, so refunding earlier could pay twice.
        if status.get("confirmationStatus") != "finalized":
            return "submitted"
        if status.get("err") is not None:
            refund(payout_id, f"Transaction failed on chain: {status['err']}", ("submitted",))
            return "failed"
        with get_session_factory(settings).begin() as session:
            done = session.execute(text("""
                UPDATE creator_payouts SET status = 'confirmed', updated_at = now()
                 WHERE id = :id AND status = 'submitted'
            """), {"id": payout_id}).rowcount
            if done:
                _event(session, payout_id, "confirmed", slot=status.get("slot"))
        return "confirmed"
    if client.block_height() > row.last_valid_block_height:
        # Past the finalized height no canonical block can include it. Re-check
        # after the height read: a late landing would show up here.
        if client.status(row.tx_signature) is None:
            refund(payout_id, "Transaction expired before it landed", ("submitted",))
            return "failed"
        return "submitted"
    try:
        client.send(row.signed_transaction)  # same bytes, same signature
    except Exception as exc:
        logger.info("Rebroadcast of payout %s: %s", payout_id, exc)
    return "submitted"


def reconcile_open() -> dict[str, int]:
    with get_session_factory(get_settings())() as session:
        ids = session.execute(text(
            "SELECT id FROM creator_payouts WHERE status IN ('pending', 'submitted') ORDER BY created_at"
        )).scalars().all()
    counts: dict[str, int] = {}
    for payout_id in ids:
        try:
            outcome = reconcile(payout_id)
        except Exception:
            logger.exception("Reconciling payout %s failed", payout_id)
            outcome = "error"
        counts[outcome] = counts.get(outcome, 0) + 1
    return counts


def check_reserves() -> dict:
    """Compare treasury USDC and SOL with what creators can still claim or are being sent."""
    settings = get_settings()
    client = solana.rpc()
    owner = solana.treasury(settings).pubkey()
    usdc = client.token_balance(solana.associated_token_address(owner, solana.Pubkey.from_string(settings.usdc_mint)))
    lamports = client.lamports(owner)
    with get_session_factory(settings)() as session:
        liability = session.execute(text("""
            SELECT (SELECT coalesce(sum(claimable_balance_micro_usd), 0) FROM creator_accounts)
                 + (SELECT coalesce(sum(amount_micro_usd), 0) FROM creator_payouts
                     WHERE kind = 'usdc_solana' AND status IN ('pending', 'submitted'))
        """)).scalar()
    report = {"usdc_micro_usd": usdc, "liability_micro_usd": int(liability), "sol_lamports": lamports,
              "usdc_ok": usdc * 10_000 >= liability * settings.treasury_reserve_buffer_bps,
              "sol_ok": lamports >= settings.treasury_min_sol_lamports}
    if not report["usdc_ok"]:
        solana.alert("USDC reserve below buffer", **report)
    if not report["sol_ok"]:
        solana.alert("SOL for fees and rent is low", **report)
    return report


def check_reserves_safely() -> None:
    try:
        check_reserves()
    except Exception:
        logger.exception("Treasury reserve check failed")
