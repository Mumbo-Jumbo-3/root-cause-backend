"""Stateless Streamable HTTP endpoint. Authorize each request before SDK dispatch."""

from urllib.parse import urlsplit

from fastapi import Request
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import RequestBodyLimitMiddleware, TransportSecuritySettings
from starlette.concurrency import run_in_threadpool

from health_agent.agent_auth import authenticate_agent, challenge
from health_agent.config import Settings


def create_mcp(settings: Settings) -> FastMCP:
    backend = settings.public_backend_url.rstrip("/")
    mcp = FastMCP(
        "Root Cause",
        stateless_http=True,
        json_response=True,
        transport_security=TransportSecuritySettings(
            allowed_hosts=[urlsplit(backend).netloc],
            allowed_origins=[backend, settings.frontend_url.rstrip("/")],
        ),
    )
    mcp.streamable_http_app()
    return mcp


class AgentTransport:
    async def __call__(self, scope, receive, send):
        request = Request(scope, receive)
        request.state.agent = await run_in_threadpool(
            authenticate_agent, request.headers.get("authorization", "")
        )
        await RequestBodyLimitMiddleware(self.dispatch, 65536)(scope, receive, send)

    async def dispatch(self, scope, receive, send):
        # Return the HTTP scope challenge before the SDK wraps tool errors in JSON-RPC.
        request = Request(scope, receive)
        _, scopes = request.state.agent
        manager = request.app.state.mcp.session_manager
        if request.method != "POST":
            return await manager.handle_request(scope, receive, send)
        try:
            rpc = await request.json()
        except (ValueError, RecursionError):
            rpc = None
        if isinstance(rpc, dict) and rpc.get("method") == "tools/call":
            params = rpc.get("params")
            if isinstance(params, dict) and isinstance(params.get("name"), str):
                needed = {"ask_root_cause": "ask", "get_balance": "balance"}.get(params["name"])
                if needed and needed not in scopes:
                    raise challenge(needed)

        body = await request.body()
        sent = False

        async def replay():
            nonlocal sent
            if sent:
                return await receive()
            sent = True
            return {"type": "http.request", "body": body}

        await manager.handle_request(scope, replay, send)
