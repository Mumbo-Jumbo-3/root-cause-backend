import json
from urllib.parse import parse_qs, urlencode, urlsplit

import pytest
from fastapi.testclient import TestClient

from health_agent.mcp_server import TOOL_SCOPES
from health_agent.server import app
from tests.test_identity import privy  # noqa: F401


@pytest.fixture
def client(db_session_factory, monkeypatch):
    monkeypatch.setenv("PUBLIC_BACKEND_URL", "https://research.example")
    monkeypatch.setenv("FRONTEND_URL", "https://web.example")
    return TestClient(app, base_url="https://research.example", follow_redirects=False)


def bearer(key):
    return {"Authorization": "Bearer " + key}


def test_keys_shown_once_and_managed_only_by_privy_owner(client, privy):
    owner, other = privy("owner"), privy("other")
    keys = "/v1/api-keys"
    response = client.post(keys, headers=owner, json={"label": "Laptop"})
    assert response.status_code == 201
    assert response.headers["cache-control"] == "no-store"
    key = response.json()
    assert key["key"].startswith(key["prefix"])
    assert key["prefix"].startswith("rc_live_")
    assert len(key["key"]) - len(key["prefix"]) > 30
    assert client.get(keys, headers=bearer(key["key"])).status_code == 401
    assert client.get(keys, headers=other).json()["items"] == []
    listing = client.get(keys, headers=owner)
    assert key["key"] not in listing.text
    item, = listing.json()["items"]
    assert item["label"] == "Laptop" and item["prefix"] == key["prefix"]
    assert item["last_used_at"] is item["revoked_at"] is None
    path = keys + "/" + key["id"]
    assert client.delete(path, headers=other).status_code == 404
    assert client.delete(path, headers=owner).status_code == 204
    assert client.get(keys, headers=owner).json()["items"][0]["revoked_at"]


def test_mcp_discovery_and_key_access(client, privy, monkeypatch):
    monkeypatch.setattr("health_agent.server.build_graph", lambda *a, **kw: object())
    with client:
        challenge = client.post("/mcp")
        assert challenge.status_code == 401
        metadata_url = "https://research.example/.well-known/oauth-protected-resource"
        assert f'resource_metadata="{metadata_url}"' in challenge.headers["www-authenticate"]
        resource = client.get(metadata_url).json()
        assert resource["resource"] == "https://research.example/mcp"
        assert resource["authorization_servers"] == ["https://research.example"]
        metadata = client.get("/.well-known/oauth-authorization-server").json()
        assert metadata["code_challenge_methods_supported"] == ["S256"]
        assert metadata["scopes_supported"] == ["ask", "balance"]
        owner = privy("member")
        key = client.post("/v1/api-keys", json={"label": "test"}, headers=owner).json()
        headers = {**bearer(key["key"]), "Accept": "application/json, text/event-stream"}
        rpc = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
        assert client.post("/mcp", headers={**headers, "Origin": "https://untrusted.example"},
                           json=rpc).status_code == 403
        assert client.post("/mcp", headers=owner, json=rpc).status_code == 401
        response = client.post("/mcp", headers=headers, json=rpc)
        assert response.status_code == 200
        for method in ("GET", "DELETE"):
            refused = client.request(method, "/mcp", headers=headers)
            assert refused.status_code == 405 and refused.headers["allow"] == "POST"
        assert "result" in response.json()
        assert client.get("/v1/api-keys", headers=owner).json()["items"][0]["last_used_at"]
        client.delete("/v1/api-keys/" + key["id"], headers=owner)
        assert client.post("/mcp", headers=headers, json=rpc).status_code == 401


REDIRECT = "https://client.example/callback?tab=agent"
RESOURCE = "https://research.example/mcp"
VERIFIER = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"
REGISTRATION = {
    "client_name": "Desk Agent",
    "redirect_uris": [REDIRECT],
    "grant_types": ["authorization_code", "refresh_token"],
    "token_endpoint_auth_method": "none",
}


def authorization(client, scope="ask balance", **registration):
    registered = client.post("/oauth/register", json={**REGISTRATION, **registration})
    assert registered.status_code == 201
    return {
        "client_id": registered.json()["client_id"],
        "response_type": "code",
        "redirect_uri": REDIRECT,
        "resource": RESOURCE,
        "state": "secret+state/xyz",
        "scope": scope,
        "code_challenge": "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM",
        "code_challenge_method": "S256",
    }


def consent_path(client, params):
    response = client.get("/oauth/authorize", params=params)
    assert response.is_redirect
    prefix = "https://web.example/oauth/authorize?request_id="
    assert response.headers["location"].startswith(prefix)
    return "/v1/oauth/consent/" + response.headers["location"].removeprefix(prefix)


def test_authorization_requires_safe_registration_exact_redirect_pkce_and_consent(client, privy):
    for url in ("http://remote.example", "https://x/#fragment", "https://bad@client.example",
                "https://client.example?code=fake", "javascript:alert(1)"):
        response = client.post("/oauth/register", json={**REGISTRATION, "redirect_uris": [url]})
        assert response.status_code == 400 and response.json()["error"] == "invalid_redirect_uri"
    params = authorization(client)
    for invalid in [
        {"client_id": "other"}, {"state": ""}, {"scope": "ask payout"},
        {"redirect_uri": REDIRECT + "2"}, {"resource": "https://another.example/mcp"},
        {"code_challenge": "short"}, {"code_challenge_method": "plain"},
    ]:
        response = client.get("/oauth/authorize", params={**params, **invalid})
        assert response.status_code == 400
    path = consent_path(client, params)
    assert client.get(path).status_code == 401
    owner = privy("member")
    assert client.get(path, headers=owner).json() == {
        "client_name": "Desk Agent", "scopes": ["ask", "balance"], "redirect_uri": REDIRECT,
    }
    redirect = client.post(path, headers=owner, json={"approve": False}).json()["redirect_url"]
    assert redirect.startswith(REDIRECT + "&")
    assert "error=access_denied" in redirect and "state=secret%2Bstate%2Fxyz" in redirect
    assert "code=" not in redirect
    assert client.post(path, headers=owner, json={"approve": True}).status_code == 404


def test_registration_ignores_nulls_and_authorization_allows_missing_state(client, privy):
    nulls = dict.fromkeys(("client_name", "scope", "grant_types", "response_types",
                           "token_endpoint_auth_method", "client_uri"))
    registered = client.post("/oauth/register", json={"redirect_uris": [REDIRECT], **nulls})
    assert registered.status_code == 201
    assert registered.json()["client_name"] == "client.example"
    params = authorization(client)
    del params["state"]
    path = consent_path(client, params)
    redirect = client.post(path, headers=privy("member"), json={"approve": True}).json()["redirect_url"]
    query = parse_qs(urlsplit(redirect).query)
    assert "code" in query and "state" not in query


def approve(client, owner, **kwargs):
    params = authorization(client, **kwargs)
    path = consent_path(client, params)
    redirect = client.post(path, headers=owner, json={"approve": True}).json()["redirect_url"]
    assert redirect.startswith(REDIRECT + "&")
    query = parse_qs(urlsplit(redirect).query)
    assert query["state"] == [params["state"]]
    assert query["iss"] == ["https://research.example"]
    assert client.post(path, headers=owner, json={"approve": True}).status_code == 404
    return {
        "grant_type": "authorization_code", "client_id": params["client_id"],
        "code": query["code"][0], "code_verifier": VERIFIER,
        "resource": RESOURCE, "redirect_uri": REDIRECT,
    }


def test_pkce_exchange_and_grant_revocation(client, privy, monkeypatch):
    owner, outsider = privy("owner"), privy("other")
    exchange = approve(client, owner, scope="balance")
    for invalid in [
        {"code_verifier": "x" * 43}, {"client_id": authorization(client)["client_id"]},
        {"redirect_uri": REDIRECT + "2"}, {"resource": RESOURCE + "/other"},
    ]:
        assert client.post("/oauth/token", data={**exchange, **invalid}).status_code == 400
    # Media types are case-insensitive and may carry whitespace before parameters.
    response = client.post("/oauth/token", content=urlencode(exchange), headers={
        "Content-Type": "Application/X-WWW-Form-Urlencoded ; charset=UTF-8"})
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    pair = response.json()
    assert pair["scope"] == "balance" and pair["expires_in"] <= 3600
    assert client.post("/oauth/token", data=exchange).json()["error"] == "invalid_grant"
    grants = "/v1/oauth/grants"
    grant, = client.get(grants, headers=owner).json()["items"]
    assert grant["client_name"] == "Desk Agent" and grant["scopes"] == ["balance"]
    path = grants + "/" + grant["id"]
    token = bearer(pair["access_token"])
    assert client.get(grants, headers=token).status_code == 401
    assert client.delete(path, headers=outsider).status_code == 404
    monkeypatch.setattr("health_agent.server.build_graph", lambda *a, **kw: object())
    with client:
        rpc = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
        headers = {**token, "Accept": "application/json, text/event-stream"}
        assert client.post("/mcp", headers=headers, json=rpc).status_code == 200
        call = {**rpc, "method": "tools/call", "params": {"name": "ask_root_cause"}}
        response = client.post("/mcp", headers=headers, json=call)
        assert response.status_code == 403
        assert 'scope="ask"' in response.headers["www-authenticate"]
        unknown = {**rpc, "method": "tools/call", "params": {"name": "unlisted_tool"}}
        assert client.post("/mcp", headers=headers, json=unknown).status_code == 404
        assert client.delete(path, headers=owner).status_code == 204
        assert client.post("/mcp", headers=headers, json=rpc).status_code == 401
    assert client.get(grants, headers=owner).json()["items"] == []
    refresh = {"grant_type": "refresh_token", "client_id": exchange["client_id"],
               "resource": RESOURCE, "refresh_token": pair["refresh_token"]}
    assert client.post("/oauth/token", data=refresh).json()["error"] == "invalid_grant"


def test_refresh_rotates_and_reuse_revokes_entire_grant(client, privy):
    owner = privy("member")
    exchange = approve(client, owner, scope="ask")
    first = client.post("/oauth/token", data=exchange).json()
    refresh = {
        "grant_type": "refresh_token", "client_id": exchange["client_id"],
        "resource": RESOURCE, "refresh_token": first["refresh_token"],
    }
    for invalid in ({"scope": "ask balance"}, {"resource": "another"}, {"client_id": "other"}):
        assert client.post("/oauth/token", data={**refresh, **invalid}).status_code == 400
    # The grant already binds the resource, so refresh may omit it.
    response = client.post("/oauth/token", data={k: v for k, v in refresh.items() if k != "resource"})
    assert response.status_code == 200
    second = response.json()
    assert second["access_token"] != first["access_token"]
    assert second["refresh_token"] != first["refresh_token"]
    assert second["scope"] == "ask"
    assert client.post("/mcp", headers=bearer(first["access_token"])).status_code == 401
    assert client.post("/oauth/token", data=refresh).json()["error"] == "invalid_grant"
    assert client.post("/mcp", headers=bearer(second["access_token"])).status_code == 401
    refresh["refresh_token"] = second["refresh_token"]
    assert client.post("/oauth/token", data=refresh).json()["error"] == "invalid_grant"
    assert client.get("/v1/oauth/grants", headers=owner).json() == {"items": []}


def test_skill_is_public_download_with_agent_triggers_and_configured_origin(monkeypatch):
    monkeypatch.setenv("PUBLIC_BACKEND_URL", "https://server.example/")
    response = TestClient(app).get("/skill.md")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/markdown")
    assert 'filename="SKILL.md"' in response.headers["content-disposition"]
    assert response.text.startswith("---\nname: root-cause\ndescription:")
    assert "micronutrients" in response.text and "software" in response.text
    assert "https://server.example/v1/ask" in response.text
    assert "https://server.example/v1/balance" in response.text
    assert "Bearer $ROOT_CAUSE_API_KEY" in response.text


def mcp_call(client, headers, name, **arguments):
    rpc = {"jsonrpc": "2.0", "id": 7, "method": "tools/call",
           "params": {"name": name, "arguments": arguments}}
    response = client.post("/mcp", json=rpc, headers={
        **headers, "Accept": "application/json, text/event-stream"})
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    if result.get("isError"):
        return True, result["content"][0]["text"]
    # The JSON text copy must match the structured fields.
    assert json.loads(result["content"][0]["text"]) == result["structuredContent"]
    return False, result["structuredContent"]


def test_agents_research_and_check_balance_through_mcp_and_rest(
    client, privy, monkeypatch, db_session_factory,
):
    from sqlalchemy import text

    from tests.test_billing import Graph

    graph = Graph()
    monkeypatch.setattr("health_agent.server.build_graph", lambda *a, **kw: graph)
    owner = privy("member")
    with client:
        key = client.post("/v1/api-keys", json={"label": "agent"}, headers=owner).json()["key"]
        tools = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                            headers={**bearer(key), "Accept": "application/json, text/event-stream"})
        listed = {tool["name"]: tool for tool in tools.json()["result"]["tools"]}
        assert set(listed) == set(TOOL_SCOPES)
        assert "supplements" in listed["ask_root_cause"]["description"]
        assert set(listed["ask_root_cause"]["inputSchema"]["properties"]) == {
            "question", "conversation_id", "include_trace"}
        assert listed["ask_root_cause"]["inputSchema"]["properties"]["question"]["maxLength"] == 8000
        assert listed["ask_root_cause"]["title"] == "Ask Root Cause"
        assert listed["ask_root_cause"]["annotations"]["destructiveHint"] is False
        assert listed["get_balance"]["annotations"]["readOnlyHint"] is True
        assert {"answer", "sources", "conversation_id", "usage"} <= set(
            listed["ask_root_cause"]["outputSchema"]["properties"])
        hello = client.post("/mcp", headers={**bearer(key), "Accept": "application/json, text/event-stream"},
                            json={"jsonrpc": "2.0", "id": 2, "method": "initialize", "params": {
                                "protocolVersion": "2025-06-18", "capabilities": {},
                                "clientInfo": {"name": "test", "version": "1"}}})
        instructions = hello.json()["result"]["instructions"]
        assert "without asking first" in instructions
        assert "relay it before anything of your own" in instructions
        failed, _ = mcp_call(client, bearer(key), "ask_root_cause", question="x" * 8001)
        assert failed

        failed, balance = mcp_call(client, bearer(key), "get_balance")
        assert not failed and balance == {
            "total_usd": "1.00", "paid_usd": "0.00", "promotional_usd": "1.00",
            "low_balance": False, "billing_url": "https://web.example/billing"}

        failed, answer = mcp_call(client, bearer(key), "ask_root_cause", question="Zinc?")
        assert not failed
        conversation = answer["conversation_id"]
        assert answer == {
            "answer": "Zinc. (Zinc guide)",
            "sources": [{"title": "Zinc guide", "quotes": ["Zinc helps."]}],
            "conversation_id": conversation,
            "usage": {"cost_usd": "0.36", "creator_share_usd": "0.00",
                      "remaining_balance_usd": "0.64", "low_balance": True,
                      "billing_url": "https://web.example/billing"},
        }

        rest = client.post("/v1/ask", headers=bearer(key), json={
            "question": "Why?", "conversation_id": conversation, "include_trace": True})
        assert rest.status_code == 200, rest.text
        assert rest.json()["conversation_id"] == conversation
        assert rest.json()["trace"] == [{"phase": "synthesize"}]
        assert client.get("/v1/balance", headers=bearer(key)).json()["total_balance_usd"] == "0.280000"

        # The same user's threads stay private to that user, whatever the credential.
        stranger = client.post("/v1/api-keys", json={"label": "x"}, headers=privy("other")).json()["key"]
        assert client.post("/v1/ask", headers=bearer(stranger), json={
            "question": "Why?", "conversation_id": conversation}).status_code == 404

        with db_session_factory.begin() as session:
            session.execute(text("UPDATE credit_accounts SET promo_balance_micro_usd = 249999"))
        failed, message = mcp_call(client, bearer(key), "ask_root_cause", question="More?")
        assert failed
        assert "Insufficient Root Cause credits" in message and "https://web.example/billing" in message
    with db_session_factory() as session:
        assert session.execute(text("SELECT count(*) FROM query_billing_records")).scalar() == 2


def test_rest_enforces_oauth_scopes(client, privy):
    owner = privy("member")
    exchange = approve(client, owner, scope="balance")
    token = bearer(client.post("/oauth/token", data=exchange).json()["access_token"])
    assert client.get("/v1/balance", headers=token).status_code == 200
    denied = client.post("/v1/ask", headers=token, json={"question": "Zinc?"})
    assert denied.status_code == 403
    assert 'scope="ask"' in denied.headers["www-authenticate"]
    assert client.get("/v1/balance", headers=bearer("rc_live_unknown")).status_code == 401
    # Management stays Privy-only.
    assert client.get("/v1/billing/ledger", headers=token).status_code == 401


def test_x_sources_drop_their_channel_label():
    from health_agent.mcp_server import public_source

    post = {"title": "Trusted X accounts — @river", "handle": "river",
            "url": "https://x.com/river/status/1"}
    assert public_source(post).model_dump(exclude_none=True) == {
        "handle": "river", "url": "https://x.com/river/status/1"}
    unlinked = {"title": "X search summary (no post link)"}
    assert public_source(unlinked).model_dump(exclude_none=True) == unlinked
    book = {"title": "Magnesium — Grimhood", "handle": "grimhood"}
    assert public_source(book).model_dump(exclude_none=True) == book


def test_mcp_tools_hide_unexpected_error_text():
    from mcp.server.fastmcp.exceptions import ToolError

    from fastapi import HTTPException

    from health_agent.mcp_server import tool_errors

    with pytest.raises(ToolError) as hidden:
        with tool_errors("get_balance"):
            raise RuntimeError('connection to server at "db.internal" failed')
    assert "db.internal" not in str(hidden.value)
    with pytest.raises(ToolError, match="not found"):
        with tool_errors("get_balance"):
            raise HTTPException(404, "not found")
