"""Authenticate Privy tokens and bind the corresponding Privy user to a local account.

Every private request verifies its access token offline against the app's
verification key and finds the user by DID, with no call to Privy. Linked
accounts come from Privy's signed identity token, read only on first login
and on creator routes. Moving creator money re-reads the user from Privy so
that unlinking X ends claim authority at once.
"""

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from uuid import UUID

import httpx
import jwt
from cryptography.hazmat.primitives.asymmetric.ec import EllipticCurvePublicKey
from cryptography.hazmat.primitives.serialization import load_pem_public_key
from fastapi import HTTPException, Request
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from health_agent.config import Settings, get_settings
from health_agent.db import get_session_factory
from health_agent.db.models import CreditAccount, CreditLedgerEntry, User
from health_agent.trace import X_USER_ID_RE

STARTER_GRANT_MICRO_USD = 1_000_000
IDENTITY_TOKEN_HEADER = "privy-id-token"
# The API sets the *_verified_at fields; identity tokens carry `lv` (latest verified).
VERIFIED_KEYS = ("lv", "verified_at", "first_verified_at", "latest_verified_at")


@dataclass(frozen=True)
class Principal:
    user_id: UUID
    privy_did: str | None = None
    x_user_id: str | None = None
    x_handle: str | None = None


@lru_cache(maxsize=4)
def _verification_key(pem: str):
    # Env vars often carry the dashboard's PEM with escaped newlines.
    key = load_pem_public_key(pem.replace("\\n", "\n").encode())
    if not isinstance(key, EllipticCurvePublicKey):
        raise ValueError("Privy verification key must be an EC public key")
    return key


def _verify(token: str, settings: Settings, required: tuple[str, ...], what: str) -> dict:
    if not settings.privy_app_id or not settings.privy_verification_key:
        raise HTTPException(503, "Authentication is not configured")
    try:
        key = _verification_key(settings.privy_verification_key)
    except ValueError:
        raise HTTPException(503, "Authentication is not configured") from None
    try:
        claims = jwt.decode(
            token,
            key,
            algorithms=["ES256"],
            audience=settings.privy_app_id,
            issuer="privy.io",
            options={"require": ["sub", "iat", "exp", *required], "strict_aud": True},
        )
        if not re.fullmatch(r"did:privy:[A-Za-z0-9_-]+", claims["sub"]):
            raise jwt.InvalidTokenError
        return claims
    except (jwt.PyJWTError, ValueError, TypeError):
        raise HTTPException(401, f"Invalid {what}") from None


def _access_did(request: Request, settings: Settings) -> str:
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(401, "Sign in required")
    claims = _verify(token, settings, ("sid",), "access token")
    # An identity token carries linked accounts and must not pass as an access token.
    if "linked_accounts" in claims or not isinstance(claims["sid"], str) or not claims["sid"]:
        raise HTTPException(401, "Invalid access token")
    return claims["sub"]


def _verified(accounts: list) -> list[dict]:
    return [
        account
        for account in accounts
        if isinstance(account, dict) and any(account.get(k) for k in VERIFIED_KEYS)
    ]


def identity_accounts(request: Request, did: str) -> list[dict]:
    """Verified linked accounts from the caller's identity token, issued for `did`."""
    token = request.headers.get(IDENTITY_TOKEN_HEADER)
    if not token:
        raise HTTPException(401, "Identity token required")
    claims = _verify(token, get_settings(), ("linked_accounts",), "identity token")
    try:
        accounts = json.loads(claims["linked_accounts"])
    except (TypeError, ValueError):
        raise HTTPException(401, "Invalid identity token") from None
    if claims["sub"] != did or not isinstance(accounts, list):
        raise HTTPException(401, "Invalid identity token")
    return _verified(accounts)


def live_accounts(did: str) -> list[dict]:
    """Verified linked accounts read from Privy now. Rate limited: money moves only."""
    settings = get_settings()
    try:
        response = httpx.get(
            f"https://api.privy.io/v1/users/{did}",
            auth=(settings.privy_app_id, settings.privy_app_secret),
            headers={"privy-app-id": settings.privy_app_id},
            timeout=5,
        )
        if response.status_code == 404:
            raise HTTPException(401, "Unknown user")
        response.raise_for_status()
        profile = response.json()
        accounts = profile.get("linked_accounts")
        if profile.get("id") != did or not isinstance(accounts, list):
            raise ValueError
        return _verified(accounts)
    except (httpx.HTTPError, ValueError, AttributeError):
        raise HTTPException(503, "Privy unavailable") from None


def x_account(accounts: list[dict]) -> tuple[str, str] | None:
    """The linked X account's numeric id and current handle, if one is linked."""
    linked = [account for account in accounts if account.get("type") == "twitter_oauth"]
    if not linked:
        return None
    if len(linked) > 1:
        raise HTTPException(409, "Multiple X accounts linked")
    x_id, handle = linked[0].get("subject"), linked[0].get("username")
    if not isinstance(x_id, str) or not X_USER_ID_RE.fullmatch(x_id):
        raise HTTPException(403, "Invalid X account")
    if not isinstance(handle, str) or not re.fullmatch(r"[A-Za-z0-9_]{1,15}", handle):
        raise HTTPException(403, "Invalid X username")
    return x_id, handle


def _emails(accounts: list[dict]) -> set[str]:
    emails = set()
    for account in accounts:
        if account.get("type") == "email":
            address = account.get("address")
        elif account.get("type") in ("google_oauth", "apple_oauth"):
            address = account.get("email")
        else:
            continue
        if isinstance(address, str) and "@" in address:
            emails.add(address.strip().lower())
    return emails


def require_privy(request: Request) -> Principal:
    settings = get_settings()
    did = _access_did(request, settings)
    factory = get_session_factory(settings)
    with factory() as session:
        user_id = session.scalar(select(User.id).where(User.privy_did == did))
    if user_id is None:
        emails = _emails(identity_accounts(request, did))
        with factory.begin() as session:
            user_id = _provision(session, did, emails)
    return Principal(user_id, did)


def _provision(session: Session, did: str, emails: set[str]) -> UUID:
    # A first login has no user row to lock. Serialize provisioning for this DID.
    session.execute(text("SELECT pg_advisory_xact_lock(hashtextextended(:did, 0))"), {"did": did})
    if user_id := session.scalar(select(User.id).where(User.privy_did == did)):
        return user_id
    # Only an unclaimed legacy account can be recovered by email. Every other
    # row already belongs to a Privy user, so it never blocks a new one.
    matches = session.scalars(
        select(User)
        .where(User.privy_did.is_(None))
        .where(User.email.in_(emails) | User.ambiguous_legacy_email.in_(emails))
        .order_by(User.id)
        .with_for_update()
    ).all()
    if len(matches) > 1 or (matches and matches[0].ambiguous_legacy_email):
        raise HTTPException(409, "Identity conflict")
    user = matches[0] if matches else User()
    user.privy_did = did
    session.add(user)
    session.flush()
    session.add(CreditAccount(user_id=user.id, promo_balance_micro_usd=STARTER_GRANT_MICRO_USD))
    session.flush()
    session.add(
        CreditLedgerEntry(
            user_id=user.id,
            kind="starter_grant",
            promo_delta_micro_usd=STARTER_GRANT_MICRO_USD,
            idempotency_key=f"starter:{user.id}",
        )
    )
    return user.id


AGENT_TOKEN_PREFIXES = ("bmx_live_", "bmx_access_")


def _require_scope(request: Request, scope: str) -> Principal:
    """Accept a Privy session, a personal API key or an OAuth token carrying `scope`."""
    authorization = request.headers.get("authorization", "")
    _, _, token = authorization.partition(" ")
    if not token.startswith(AGENT_TOKEN_PREFIXES):
        return require_privy(request)
    from health_agent.agent_auth import authenticate_agent, challenge

    user_id, scopes = authenticate_agent(authorization)
    if scope not in scopes:
        raise challenge(scope)
    return Principal(user_id)


def require_ask(request: Request) -> Principal:
    return _require_scope(request, "ask")


def require_balance(request: Request) -> Principal:
    return _require_scope(request, "balance")
