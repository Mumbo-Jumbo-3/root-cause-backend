"""Dynamic registration and Privy consent for MCP authorization code grants."""

import re
from base64 import urlsafe_b64encode
from secrets import compare_digest
from uuid import UUID

from starlette.concurrency import run_in_threadpool
from secrets import token_urlsafe
from urllib.parse import parse_qs, urlencode, urlsplit

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, StrictBool
from sqlalchemy import text

from health_agent.agent_auth import NO_CACHE, SCOPES, Owner, digest, issuer, resource
from health_agent.config import get_settings
from health_agent.db import get_session_factory

router = APIRouter()


def error(name: str):
    return JSONResponse({"error": name}, status_code=400, headers=NO_CACHE)


def valid_redirect(uri: str) -> bool:
    # Reject ambiguous browser parsing and reserved authorization response fields.
    if not re.fullmatch(r"[!-~]{1,2048}", uri) or any(c in uri for c in "#\\"):
        return False
    try:
        parsed = urlsplit(uri)
        host = parsed.hostname
        if not host or parsed.username is not None or parsed.port == 0 or "%" in parsed.netloc:
            return False
        if parsed.scheme != "https" and not (
            parsed.scheme == "http" and host in ("127.0.0.1", "::1", "localhost")
        ):
            return False
        return not {"code", "state", "error", "iss"}.intersection(parse_qs(parsed.query, True))
    except ValueError:
        return False


def scopes_for(value, allowed=SCOPES) -> list[str] | None:
    if not isinstance(value, str):
        return None
    scopes = value.split(" ")
    if not set(scopes).issubset(allowed):
        return None
    return list(dict.fromkeys(scopes))


@router.post("/oauth/register")
def register(body: dict):
    # Clients may send JSON null for optional metadata; treat it as absent.
    body = {key: value for key, value in body.items() if value is not None}
    urls = body.get("redirect_uris")
    if (
        not isinstance(urls, list) or not 1 <= len(urls) <= 10
        or not all(isinstance(url, str) and valid_redirect(url) for url in urls)
    ):
        return error("invalid_redirect_uri")
    name = body.get("client_name", urlsplit(urls[0]).hostname)
    grants = body.get("grant_types", ["authorization_code"])
    scopes = scopes_for(body.get("scope", " ".join(SCOPES)))
    if (
        not isinstance(name, str) or not name.strip() or not name.isprintable() or len(name) > 100
        or not scopes
        or body.get("token_endpoint_auth_method", "none") != "none"
        or body.get("response_types", ["code"]) != ["code"]
        or not isinstance(grants, list) or "authorization_code" not in grants
        or any(g not in ("authorization_code", "refresh_token") for g in grants)
    ):
        return error("invalid_client_metadata")
    client_id = token_urlsafe(24)
    with get_session_factory(get_settings()).begin() as db:
        db.execute(
            text("""
                INSERT INTO oauth_clients(client_id, client_name, redirect_uris, scopes, allow_refresh)
                VALUES (:client_id, :name, :urls, :scopes, :refresh)
            """),
            dict(client_id=client_id, name=name, urls=urls, scopes=scopes,
                 refresh="refresh_token" in grants),
        )
    return JSONResponse(
        dict(client_id=client_id, client_name=name, redirect_uris=urls, scope=" ".join(scopes),
             grant_types=grants, response_types=["code"], token_endpoint_auth_method="none"),
        status_code=201, headers=NO_CACHE,
    )


@router.get("/oauth/authorize")
def authorize(request: Request):
    q = request.query_params
    if (
        len(q.multi_items()) != len(q)
        or q.get("response_type") != "code"
        or q.get("code_challenge_method") != "S256"
        or not re.fullmatch(r"[a-zA-Z0-9_-]{43}", q.get("code_challenge", ""))
        # PKCE carries CSRF protection, so state is optional (OAuth 2.1).
        or ("state" in q and not re.fullmatch(r"[!-~]{1,1024}", q["state"]))
        or not re.fullmatch(r"[a-zA-Z0-9_-]{32}", q.get("client_id", ""))
    ):
        return error("invalid_request")
    if q.get("resource") != resource():
        return error("invalid_target")
    request_id = token_urlsafe(32)
    with get_session_factory(get_settings()).begin() as db:
        client = db.execute(
            text("SELECT * FROM oauth_clients WHERE client_id = :id"), dict(id=q["client_id"])
        ).first()
        if not client or q.get("redirect_uri") not in client.redirect_uris:
            return error("invalid_request")
        scopes = scopes_for(q.get("scope", " ".join(client.scopes)), client.scopes)
        if not scopes:
            return error("invalid_scope")
        db.execute(text("DELETE FROM oauth_requests WHERE expires_at <= now()"))
        db.execute(
            text("""
                INSERT INTO oauth_requests
                    (request_hash, client_id, redirect_uri, state, challenge, scopes, resource)
                VALUES (:digest, :client, :uri, :state, :challenge, :scopes, :resource)
            """),
            dict(digest=digest(request_id), client=client.client_id, uri=q["redirect_uri"],
                 state=q.get("state"), challenge=q["code_challenge"], scopes=scopes,
                 resource=resource()),
        )
    frontend = get_settings().frontend_url.rstrip("/")
    return RedirectResponse(
        f"{frontend}/oauth/authorize?request_id={request_id}", status_code=302, headers=NO_CACHE
    )


@router.get("/v1/oauth/consent/{request_id}")
def consent(request_id: str, owner: Owner, response: Response):
    with get_session_factory(get_settings())() as db:
        info = db.execute(
            text("""
                SELECT client_name, r.scopes, redirect_uri
                FROM oauth_requests r JOIN oauth_clients USING (client_id)
                WHERE request_hash = :digest AND expires_at > now() AND resource = :resource
            """),
            dict(digest=digest(request_id), resource=resource()),
        ).mappings().first()
    if not info:
        raise HTTPException(404, "This request has expired or was used. Reconnect from your agent.")
    response.headers.update(NO_CACHE)
    return info


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    approve: StrictBool


@router.post("/v1/oauth/consent/{request_id}")
def decide(request_id: str, body: Decision, owner: Owner, response: Response):
    with get_session_factory(get_settings()).begin() as db:
        pending = db.execute(
            text("""
                DELETE FROM oauth_requests
                WHERE request_hash = :digest AND expires_at > now() AND resource = :resource
                RETURNING *
            """),
            dict(digest=digest(request_id), resource=resource()),
        ).first()
        if not pending:
            raise HTTPException(404, "Authorization request expired or used")
        params = dict(iss=issuer())
        if pending.state is not None:
            params["state"] = pending.state
        if body.approve:
            params["code"] = token_urlsafe(32)
            db.execute(
                text("""
                    INSERT INTO oauth_grants
                        (user_id, client_id, scopes, resource, redirect_uri, challenge, code_hash)
                    VALUES (:owner, :client, :scopes, :resource, :uri, :challenge, :code)
                """),
                dict(owner=owner.user_id, client=pending.client_id, scopes=pending.scopes,
                     resource=pending.resource, uri=pending.redirect_uri,
                     challenge=pending.challenge, code=digest(params["code"])),
            )
        else:
            params["error"] = "access_denied"
    separator = "&" if "?" in pending.redirect_uri else "?"
    response.headers.update(NO_CACHE)
    return {"redirect_url": pending.redirect_uri + separator + urlencode(params)}


@router.get("/v1/oauth/grants")
def grants(owner: Owner):
    with get_session_factory(get_settings())() as db:
        rows = db.execute(
            text("""
                SELECT g.id, client_name, g.scopes, g.created_at
                FROM oauth_grants g JOIN oauth_clients USING (client_id)
                WHERE g.user_id = :owner AND g.revoked_at IS NULL AND (
                    (code_hash IS NOT NULL AND g.created_at > now() - interval '2 minutes')
                    OR EXISTS (
                        SELECT FROM oauth_tokens WHERE grant_id = g.id AND rotated_at IS NULL
                        AND (access_expires > now() OR refresh_expires > now())
                    )
                ) ORDER BY g.created_at DESC
            """),
            dict(owner=owner.user_id),
        ).mappings().all()
    return {"items": rows}


@router.delete("/v1/oauth/grants/{grant_id}", status_code=204)
def revoke(grant_id: UUID, owner: Owner):
    with get_session_factory(get_settings()).begin() as db:
        result = db.execute(
            text("""
                UPDATE oauth_grants SET revoked_at = now()
                WHERE id = :grant AND user_id = :owner AND revoked_at IS NULL
            """),
            dict(grant=grant_id, owner=owner.user_id),
        )
        if not result.rowcount:
            raise HTTPException(404, "Grant not found")


@router.post("/oauth/token")
async def token(request: Request):
    media_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if media_type != "application/x-www-form-urlencoded":
        return error("invalid_request")
    form = await request.form()
    if len(form.multi_items()) != len(form) or any(
        not isinstance(v, str) or "\x00" in v or len(v) > 2048 for v in form.values()
    ):
        return error("invalid_request")
    return await run_in_threadpool(exchange, dict(form))


def exchange(form: dict[str, str]):
    # Each grant is already bound to our single resource, so the indicator may be omitted.
    if "resource" in form and form["resource"] != resource():
        return error("invalid_target")
    if form.get("grant_type") == "refresh_token":
        return rotate(form)
    if form.get("grant_type") != "authorization_code":
        return error("unsupported_grant_type")
    verifier = form.get("code_verifier", "")
    if not re.fullmatch(r"[a-zA-Z0-9._~-]{43,128}", verifier):
        return error("invalid_grant")
    with get_session_factory(get_settings()).begin() as db:
        grant = db.execute(
            text("""
                SELECT g.id, g.scopes, g.challenge, c.allow_refresh
                FROM oauth_grants g JOIN oauth_clients c USING (client_id)
                WHERE code_hash = :code AND g.client_id = :client AND redirect_uri = :uri
                  AND resource = :resource AND revoked_at IS NULL
                  AND g.created_at > now() - interval '2 minutes' FOR UPDATE OF g
            """),
            dict(code=digest(form.get("code", "")), client=form.get("client_id"),
                 uri=form.get("redirect_uri"), resource=resource()),
        ).first()
        challenge = urlsafe_b64encode(digest(verifier)).decode().rstrip("=")
        if not grant or not compare_digest(grant.challenge, challenge):
            return error("invalid_grant")
        db.execute(text("UPDATE oauth_grants SET code_hash = NULL WHERE id = :id"), dict(id=grant.id))
        return issue_tokens(db, grant)


def issue_tokens(db, grant):
    access = "bmx_access_" + token_urlsafe(32)
    response = dict(access_token=access, token_type="Bearer", expires_in=900,
                    scope=" ".join(grant.scopes))
    refresh = None
    if grant.allow_refresh:
        response["refresh_token"] = "bmx_refresh_" + token_urlsafe(32)
        refresh = digest(response["refresh_token"])
    db.execute(
        text("""
            INSERT INTO oauth_tokens
                (grant_id, access_hash, access_expires, refresh_hash, refresh_expires)
            VALUES (:grant, :access, now() + interval '15 minutes', :refresh,
                    CASE WHEN :allow THEN now() + interval '30 days' END)
        """),
        dict(grant=grant.id, access=digest(access), refresh=refresh, allow=grant.allow_refresh),
    )
    return JSONResponse(response, headers=NO_CACHE)


def rotate(form: dict[str, str]):
    fingerprint = digest(form.get("refresh_token", ""))
    with get_session_factory(get_settings()).begin() as db:
        grant = db.execute(
            text("""
                SELECT g.id, g.scopes, c.allow_refresh, t.rotated_at
                FROM oauth_grants g JOIN oauth_clients c USING (client_id)
                JOIN oauth_tokens t ON g.id = t.grant_id
                WHERE refresh_hash = :digest AND g.client_id = :client AND allow_refresh
                  AND resource = :resource AND revoked_at IS NULL AND refresh_expires > now()
                FOR UPDATE OF g, t
            """),
            dict(digest=fingerprint, client=form.get("client_id"), resource=resource()),
        ).first()
        if not grant:
            return error("invalid_grant")
        if grant.rotated_at is not None:
            # Commit this revocation even though the response is an OAuth error.
            db.execute(
                text("UPDATE oauth_grants SET revoked_at = now() WHERE id = :id"),
                dict(id=grant.id),
            )
            return error("invalid_grant")
        if "scope" in form and set(form["scope"].split(" ")) != set(grant.scopes):
            return error("invalid_scope")
        db.execute(
            text("UPDATE oauth_tokens SET rotated_at = now() WHERE refresh_hash = :digest"),
            dict(digest=fingerprint),
        )
        return issue_tokens(db, grant)
