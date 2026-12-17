"""Stateless Streamable HTTP endpoint. Authorize each request before SDK dispatch."""

import json
import logging
from contextlib import contextmanager
from urllib.parse import urlsplit
from uuid import UUID

from fastapi import HTTPException, Request
from mcp.server.fastmcp import Context, FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.server.transport_security import RequestBodyLimitMiddleware, TransportSecuritySettings
from starlette.concurrency import run_in_threadpool

from health_agent import billing, runs
from health_agent.agent_auth import RESEARCH_DESCRIPTION, authenticate_agent, challenge
from health_agent.config import Settings

ASK_DESCRIPTION = RESEARCH_DESCRIPTION + (
    " Pass the user's health question as `question`, with only the context it needs and no "
    "personal identifiers. Omit `conversation_id` for a new question; pass the returned ID "
    "for follow-ups. Set `include_trace` only when the user asks how the answer was researched. "
    "Keep source links and @handles when you relay the answer."
)

# Every tool needs exactly one scope; a tool missing here is refused to every caller.
TOOL_SCOPES = {"ask_root_cause": "ask", "get_balance": "balance"}

logger = logging.getLogger(__name__)


def _caller(ctx: Context) -> tuple[Request, UUID]:
    request = ctx.request_context.request
    user_id, _ = request.state.agent
    return request, user_id


def _tool_error(exc: HTTPException) -> ToolError:
    detail = exc.detail
    if exc.status_code == 402 and isinstance(detail, dict):
        return ToolError(
            f"Insufficient Root Cause credits: balance ${detail['total_balance_usd']}, "
            f"minimum ${detail['minimum_balance_usd']}. Ask the user to add credits at "
            f"{detail['billing_url']} and try again."
        )
    return ToolError(str(detail))


@contextmanager
def tool_errors(name: str):
    """Give agents our HTTP refusals, never the text of an unexpected exception."""
    try:
        yield
    except HTTPException as exc:
        raise _tool_error(exc) from None
    except Exception:
        logger.exception("MCP tool %s failed", name)
        raise ToolError("Root Cause had an internal error. Try again later.") from None


def render_answer(result: dict) -> str:
    lines = [result["answer"].strip()]
    if result["citations"]:
        lines += ["", "Sources:"]
        for n, source in enumerate(result["citations"], 1):
            title = source.get("title") or source.get("url") or "Source"
            line = f"[{title}]({source['url']})" if source.get("url") else title
            if source.get("handle"):
                line += f" by @{source['handle']}"
            lines.append(f"{n}. {line}")
    usage = result["usage"]
    lines += [
        "",
        f"conversation_id: {result['conversation_id']}",
        f"Usage: cost ${usage['cost_usd']}, creator share ${usage['creator_share_usd']}, "
        f"remaining balance ${usage['remaining_balance_usd']}",
    ]
    if result.get("trace") is not None:
        lines += ["", "Research trace:", "```json", json.dumps(result["trace"], indent=1), "```"]
    return "\n".join(lines)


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

    @mcp.tool(description=ASK_DESCRIPTION)
    async def ask_root_cause(
        question: runs.QuestionText, ctx: Context, conversation_id: str | None = None,
        include_trace: bool = False,
    ) -> str:
        request, user_id = _caller(ctx)
        with tool_errors("ask_root_cause"):
            result = await runs.ask(request.app.state.graph, user_id, question,
                                    conversation_id, include_trace)
        return render_answer(result)

    @mcp.tool(description="Show the user's Root Cause credit balance and where to add credits.")
    async def get_balance(ctx: Context) -> str:
        _, user_id = _caller(ctx)
        with tool_errors("get_balance"):
            balance = await run_in_threadpool(billing.get_balance, user_id)
        return (
            f"Total ${balance['total_balance_usd']} (paid ${balance['paid_balance_usd']}, "
            f"promotional ${balance['promo_balance_usd']}). Add credits: {balance['billing_url']}"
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
        try:
            rpc = await request.json()
        except (ValueError, RecursionError):
            rpc = None
        if isinstance(rpc, dict) and rpc.get("method") == "tools/call":
            params = rpc.get("params")
            if isinstance(params, dict) and isinstance(params.get("name"), str):
                needed = TOOL_SCOPES.get(params["name"])
                if needed is None:
                    raise HTTPException(404, "Unknown tool")
                if needed not in scopes:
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
