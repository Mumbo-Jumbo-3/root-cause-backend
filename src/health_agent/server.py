"""FastAPI application that embeds the LangGraph agent as a library.

Replaces `langgraph dev` / the Agent Server API surface with our own narrow set of
endpoints, backed by AsyncPostgresSaver for durable thread persistence.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg_pool import AsyncConnectionPool
from sqlalchemy import desc, select

from health_agent import billing, creators, runs, solana
from health_agent.agent_auth import router as agent_router
from health_agent.auth import Principal, require_privy
from health_agent.config import get_settings
from health_agent.content import (
    get_featured,
    get_nutrient,
    list_featured,
    list_nutrients,
)
from health_agent.db.core import get_session_factory
from health_agent.db.models import SharedConversation, Thread
from health_agent.graph import build_graph
from health_agent.mcp_server import AgentTransport, create_mcp
from health_agent.oauth import router as oauth_router
from health_agent.pricing import unpriced_models


logger = logging.getLogger(__name__)

SHARE_TITLE_LIMIT = 120
SHARE_FIRST_MESSAGE_LIMIT = 500
THREAD_TITLE_LIMIT = 120
# SIGTERM ends every SSE stream, so in-flight web chats finish detached. Render waits
# maxShutdownDelaySeconds (120 in render.yaml) before SIGKILL; leave room to cancel and close.
STREAM_DRAIN_SECONDS = 100


def _psycopg_dsn(database_url: str) -> str:
    """AsyncPostgresSaver wants a plain libpq DSN, not SQLAlchemy's `+psycopg` variant."""
    if database_url.startswith("postgresql+psycopg://"):
        return database_url.replace("postgresql+psycopg://", "postgresql://", 1)
    if database_url.startswith("postgres://"):
        return database_url.replace("postgres://", "postgresql://", 1)
    return database_url


def _truncate(text: str, limit: int) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    # Answers are settled after they are delivered, so an unpriced model would make them free.
    if missing := unpriced_models(settings):
        raise RuntimeError(f"No list price in pricing.py for configured models: {', '.join(missing)}")
    dsn = _psycopg_dsn(settings.database_url)
    if not dsn:
        raise RuntimeError("DATABASE_URL must be set")

    pool = AsyncConnectionPool(
        conninfo=dsn,
        max_size=20,
        kwargs={"autocommit": True, "prepare_threshold": 0},
        check=AsyncConnectionPool.check_connection,
        open=False,
    )
    await pool.open()
    try:
        checkpointer = AsyncPostgresSaver(pool)
        await checkpointer.setup()
        app.state.graph = build_graph(settings, checkpointer=checkpointer)
        app.state.pool = pool
        logger.info("LangGraph checkpointer ready (pool size=%s)", pool.max_size)
        app.state.mcp = create_mcp(settings)
        watcher = (
            asyncio.create_task(_watch_payouts(settings)) if solana.configured(settings) else None
        )
        try:
            async with app.state.mcp.session_manager.run():
                yield
        finally:
            # Runs whose client left are detached: let them settle before the pool closes.
            if runs._streams:
                await asyncio.wait(runs._streams, timeout=STREAM_DRAIN_SECONDS)
            # Cancel what is left, so each straggler releases its run lock before exit.
            leftover = [*runs._streams, *([watcher] if watcher else [])]
            for task in leftover:
                task.cancel()
            await asyncio.gather(*leftover, return_exceptions=True)
    finally:
        await pool.close()


async def _watch_payouts(settings) -> None:
    """Settle uncertain USDC payouts and check treasury reserves in the background."""
    since_check = settings.treasury_check_seconds
    while True:
        try:
            outcomes = await asyncio.to_thread(creators.reconcile_open)
            if outcomes:
                logger.info("Payout reconciliation: %s", outcomes)
            if since_check >= settings.treasury_check_seconds:
                since_check = 0
                await asyncio.to_thread(creators.check_reserves_safely)
        except Exception:
            logger.exception("Payout watcher iteration failed")
        await asyncio.sleep(settings.payout_reconcile_seconds)
        since_check += settings.payout_reconcile_seconds


app = FastAPI(lifespan=lifespan, title="health-agent")
app.include_router(runs.router)
app.include_router(billing.router)
app.include_router(agent_router)
app.include_router(oauth_router)
app.include_router(creators.router)
# Stateless MCP has no server-initiated messages, so refuse the GET stream (405) rather
# than hold an empty SSE connection open.
app.add_route("/mcp", AgentTransport(), methods=["POST"])


def _user_id(principal: Principal = Depends(require_privy)) -> uuid.UUID:
    return principal.user_id


@app.get("/info")
async def info() -> dict[str, Any]:
    return {"ok": True, "graph_id": "agent"}


@app.get("/ok")
async def healthcheck() -> dict[str, bool]:
    return {"ok": True}


@app.post("/threads")
async def create_thread(request: Request, user_id: uuid.UUID = Depends(_user_id)) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        body = {}
    metadata = body.get("metadata") if isinstance(body, dict) else None
    title = ""
    if isinstance(metadata, dict):
        title = _truncate(str(metadata.get("title") or ""), THREAD_TITLE_LIMIT)

    thread_id = str(uuid.uuid4())
    session_factory = get_session_factory(get_settings())
    with session_factory() as session:
        row = Thread(thread_id=thread_id, user_id=user_id, title=title)
        session.add(row)
        session.commit()

    return JSONResponse(
        {
            "thread_id": thread_id,
            "metadata": {"user_id": str(user_id), "title": title},
            "created_at": None,
            "updated_at": None,
        }
    )


@app.post("/threads/search")
async def search_threads(request: Request, user_id: uuid.UUID = Depends(_user_id)) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        body = {}

    limit = 50
    if isinstance(body, dict):
        raw_limit = body.get("limit")
        if isinstance(raw_limit, int) and 0 < raw_limit <= 200:
            limit = raw_limit

    session_factory = get_session_factory(get_settings())
    with session_factory() as session:
        rows = (
            session.execute(
                select(Thread)
                .where(Thread.user_id == user_id)
                .order_by(desc(Thread.updated_at))
                .limit(limit)
            )
            .scalars()
            .all()
        )
        payload = [
            {
                "thread_id": row.thread_id,
                "metadata": {"user_id": str(row.user_id), "title": row.title},
                "created_at": row.created_at.isoformat(),
                "updated_at": row.updated_at.isoformat(),
            }
            for row in rows
        ]

    return JSONResponse(payload)


async def _load_thread(thread_id: str, user_id: uuid.UUID) -> Thread:
    session_factory = get_session_factory(get_settings())
    with session_factory() as session:
        row = session.get(Thread, thread_id)
        if row is None or row.user_id != user_id:
            raise HTTPException(status_code=404, detail="not found")
        return row


@app.get("/threads/{thread_id}")
async def get_thread(thread_id: str, user_id: uuid.UUID = Depends(_user_id)) -> JSONResponse:
    row = await _load_thread(thread_id, user_id)
    return JSONResponse(
        {
            "thread_id": row.thread_id,
            "metadata": {"user_id": str(row.user_id), "title": row.title},
            "created_at": row.created_at.isoformat(),
            "updated_at": row.updated_at.isoformat(),
        }
    )


def _owns_thread(thread_id: str, user_id: uuid.UUID) -> bool:
    session_factory = get_session_factory(get_settings())
    with session_factory() as session:
        row = session.get(Thread, thread_id)
        return row is not None and row.user_id == user_id


@app.get("/threads/{thread_id}/state")
async def get_thread_state(
    request: Request,
    thread_id: str,
    user_id: uuid.UUID = Depends(_user_id),
) -> JSONResponse:
    if not _owns_thread(thread_id, user_id):
        raise HTTPException(status_code=404, detail="not found")

    graph = request.app.state.graph
    snapshot = await graph.aget_state({"configurable": {"thread_id": thread_id}})
    values = snapshot.values or {}
    messages = await asyncio.to_thread(runs.private_messages, values, user_id, thread_id)

    return JSONResponse(
        {
            "values": {"messages": messages},
            "next": list(snapshot.next or []),
            "checkpoint_id": (
                snapshot.config.get("configurable", {}).get("checkpoint_id")
                if snapshot.config
                else None
            ),
        }
    )


# ---- Ported from http_app.py -------------------------------------------------


@app.post("/share")
async def create_share(request: Request, user_id: uuid.UUID = Depends(_user_id)) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="invalid json")

    thread_id = (body.get("thread_id") or "").strip()
    if not thread_id:
        raise HTTPException(status_code=400, detail="thread_id required")
    if not _owns_thread(thread_id, user_id):
        raise HTTPException(status_code=404, detail="not found")

    title = _truncate(body.get("title") or "", SHARE_TITLE_LIMIT)
    first_message = _truncate(body.get("first_message") or "", SHARE_FIRST_MESSAGE_LIMIT)

    session_factory = get_session_factory(get_settings())
    with session_factory() as session:
        row = SharedConversation(
            thread_id=thread_id,
            user_id=user_id,
            title=title,
            first_message=first_message,
        )
        session.add(row)
        session.commit()
        share_id = str(row.share_id)

    return JSONResponse({"share_id": share_id})


@app.get("/share/{share_id}")
async def get_share(share_id: str) -> JSONResponse:
    try:
        parsed = uuid.UUID(share_id)
    except (ValueError, TypeError):
        raise HTTPException(status_code=404, detail="not found")

    session_factory = get_session_factory(get_settings())
    with session_factory() as session:
        row = session.get(SharedConversation, parsed)
        if row is None:
            raise HTTPException(status_code=404, detail="not found")
        return JSONResponse(
            {
                "share_id": str(row.share_id),
                "thread_id": row.thread_id,
                "title": row.title,
                "first_message": row.first_message,
                "created_at": row.created_at.isoformat(),
            }
        )


@app.get("/share/{share_id}/state")
async def get_share_state(request: Request, share_id: str) -> JSONResponse:
    try:
        parsed = uuid.UUID(share_id)
    except (ValueError, TypeError):
        raise HTTPException(status_code=404, detail="not found")

    session_factory = get_session_factory(get_settings())
    with session_factory() as session:
        row = session.get(SharedConversation, parsed)
        if row is None:
            raise HTTPException(status_code=404, detail="not found")
        thread_id = row.thread_id

    graph = request.app.state.graph
    snapshot = await graph.aget_state({"configurable": {"thread_id": thread_id}})
    values = snapshot.values or {}
    messages = runs.serialize_messages(values.get("messages", []))
    return JSONResponse({"values": {"messages": messages}})


@app.get("/featured")
async def list_featured_endpoint() -> JSONResponse:
    return JSONResponse(list_featured())


@app.get("/featured/{slug}")
async def get_featured_endpoint(slug: str) -> JSONResponse:
    item = get_featured(slug)
    if item is None:
        raise HTTPException(status_code=404, detail="not found")
    return JSONResponse(item)


@app.get("/nutrients")
async def list_nutrients_endpoint() -> JSONResponse:
    return JSONResponse(list_nutrients())


@app.get("/nutrients/{slug}")
async def get_nutrient_endpoint(slug: str) -> JSONResponse:
    item = get_nutrient(slug)
    if item is None:
        raise HTTPException(status_code=404, detail="not found")
    return JSONResponse(item)
