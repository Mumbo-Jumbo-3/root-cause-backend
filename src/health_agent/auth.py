"""Authenticate access tokens and bind the corresponding Privy user to a local account."""

import re
from dataclasses import dataclass
from functools import lru_cache
from uuid import UUID

import httpx
import jwt
from fastapi import HTTPException, Request
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from health_agent.config import Settings, get_settings
from health_agent.db import get_session_factory
from health_agent.db.models import CreditAccount, CreditLedgerEntry, User

STARTER_GRANT_MICRO_USD = 1_000_000


@dataclass(frozen=True)
class Principal:
    user_id: UUID
    x_user_id: str | None = None
    x_handle: str | None = None


@lru_cache(maxsize=4)
def _jwks(app_id: str) -> jwt.PyJWKClient:
    # Privy's API rejects urllib's default User-Agent with 403, so name the client.
    return jwt.PyJWKClient(
        f"https://api.privy.io/v1/apps/{app_id}/jwks.json",
        timeout=5,
        headers={"User-Agent": "root-cause-backend"},
    )


def _authenticate(token: str, settings: Settings) -> str:
    app_id = settings.privy_app_id
    if not app_id or not settings.privy_app_secret:
        raise HTTPException(503, "Authentication is not configured")
    try:
        header = jwt.get_unverified_header(token)
        if header.get("typ") != "JWT" or header.get("alg") != "ES256" or not header.get("kid"):
            raise jwt.InvalidTokenError
        key = _jwks(app_id).get_signing_key(header["kid"])
        claims = jwt.decode(
            token,
            key.key,
            algorithms=["ES256"],
            audience=app_id,
            issuer="privy.io",
            options={"require": ["sub", "iat", "exp", "sid"], "strict_aud": True},
        )
        if (
            "linked_accounts" in claims
            or not re.fullmatch(r"did:privy:[A-Za-z0-9_-]+", claims["sub"])
            or not isinstance(claims["sid"], str)
            or not claims["sid"]
        ):
            raise jwt.InvalidTokenError
        return claims["sub"]
    except jwt.exceptions.PyJWKClientConnectionError:
        raise HTTPException(503, "Privy unavailable") from None
    except (jwt.PyJWTError, ValueError, TypeError):
        raise HTTPException(401, "Invalid access token") from None


def _linked_accounts(did: str, settings: Settings) -> list[dict]:
    # Fetch on every request so unlinking an account also ends its claim authority.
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
        return [
            account
            for account in accounts
            if isinstance(account, dict)
            and any(
                account.get(k) for k in ("verified_at", "first_verified_at", "latest_verified_at")
            )
        ]
    except (httpx.HTTPError, ValueError, AttributeError):
        raise HTTPException(503, "Privy unavailable") from None


def require_privy(request: Request) -> Principal:
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(401, "Sign in required")
    settings = get_settings()
    did = _authenticate(token, settings)
    accounts = _linked_accounts(did, settings)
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

    x_accounts = [account for account in accounts if account.get("type") == "twitter_oauth"]
    if len(x_accounts) > 1:
        raise HTTPException(409, "Multiple X accounts linked")
    x_id, handle = None, None
    if x_accounts:
        x_id = x_accounts[0].get("subject")
        handle = x_accounts[0].get("username")
        if not isinstance(x_id, str) or not re.fullmatch(r"[1-9][0-9]{0,19}", x_id):
            raise HTTPException(403, "Invalid X account")
        if not isinstance(handle, str) or not re.fullmatch(r"[A-Za-z0-9_]{1,15}", handle):
            raise HTTPException(403, "Invalid X username")
    try:
        with get_session_factory(settings).begin() as session:
            user = _bind_user(session, did, emails)
            user.x_user_id, user.x_handle = x_id, handle
            return Principal(user.id, x_id, handle)
    except IntegrityError as exc:
        if getattr(exc.orig, "sqlstate", None) == "23505":
            raise HTTPException(409, "Identity conflict") from None
        raise


def _bind_user(session: Session, did: str, emails: set[str]) -> User:
    # A first login has no user row to lock. Serialize provisioning for this DID.
    session.execute(text("SELECT pg_advisory_xact_lock(hashtextextended(:did, 0))"), {"did": did})
    user = session.scalar(select(User).where(User.privy_did == did))
    if user is None:
        matches = session.scalars(
            select(User)
            .where(User.email.in_(emails) | User.ambiguous_legacy_email.in_(emails))
            .order_by(User.id)
            .with_for_update()
        ).all()
        if len(matches) > 1 or (
            matches
            and (
                matches[0].privy_did
                or matches[0].ambiguous_legacy_email
                or not matches[0].legacy_clerk_user_id
            )
        ):
            raise HTTPException(409, "Identity conflict")
        user = matches[0] if matches else User(email=min(emails, default=None))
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
    return user


AGENT_TOKEN_PREFIXES = ("rc_live_", "rc_access_")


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
