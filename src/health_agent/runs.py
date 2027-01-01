"""One graph execution and settlement path for all research clients."""

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from typing import Annotated, Any
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Request
from langchain_core.messages import AIMessageChunk, BaseMessage, HumanMessage
from pydantic import BaseModel, ConfigDict, Field

from sqlalchemy import select
from sse_starlette.sse import EventSourceResponse

from health_agent.auth import Principal, require_ask, require_privy
from health_agent.billing import acquire_run, check_funds, release_run, settle, unbilled, usage
from health_agent.config import get_settings
from health_agent.db import get_session_factory
from health_agent.db.billing import QueryBillingRecord
from health_agent.db.models import Thread, utc_now
from health_agent.locked import StreamRedactor, redact_answer, redact_trace
from health_agent.metering import RunTelemetry, capture_run_telemetry
from health_agent.pricing import price_usage

router = APIRouter()
logger = logging.getLogger(__name__)

# The only node whose model output streams to clients; every other model call is internal.
ANSWER_NODE = "claude_synthesize"


def serialize_messages(messages: list[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, BaseMessage):
            base: dict[str, Any] = {
                "id": msg.id,
                "type": msg.type,
                "content": msg.content,
            }
            if msg.type == "ai":
                tool_calls = getattr(msg, "tool_calls", None)
                if tool_calls:
                    base["tool_calls"] = tool_calls
                for key in ("research_trace", "citations"):
                    if msg.additional_kwargs.get(key):
                        base[key] = msg.additional_kwargs[key]
                base = redact_answer(base)
            elif msg.type == "tool":
                base["tool_call_id"] = getattr(msg, "tool_call_id", None)
                base["name"] = getattr(msg, "name", None)
            out.append(base)
        elif isinstance(msg, dict):
            out.append({k: v for k, v in msg.items() if k != "usage"})
    return out


def _token_payloads(content: Any) -> list[dict[str, Any]]:
    """Split a streamed message chunk into token events.

    With cited documents Claude streams indexed text blocks; `block` lets the
    client anchor each block's `citations` at the end of that block's text.
    """
    if not isinstance(content, list):
        text = str(content or "")
        return [{"content": text}] if text else []
    payloads: list[dict[str, Any]] = []
    for block in content:
        if not isinstance(block, dict) or block.get("type") != "text":
            continue
        payload: dict[str, Any] = {"content": block.get("text") or ""}
        if isinstance(block.get("index"), int):
            payload["block"] = block["index"]
        citations = [
            {"document_index": c.get("document_index"), "cited_text": c.get("cited_text", "")}
            for c in block.get("citations") or []
            if isinstance(c, dict) and isinstance(c.get("document_index"), int)
        ]
        if citations:
            payload["citations"] = citations
        if payload["content"] or citations:
            payloads.append(payload)
    return payloads


# Shared by REST and MCP so agents see the same limit in each schema.
QuestionText = Annotated[str, Field(min_length=1, max_length=8000)]


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: QuestionText
    conversation_id: str | None = None
    include_trace: bool = False


@router.post("/v1/ask")
async def research(request: Request, body: Question, principal: Principal = Depends(require_ask)):
    return await ask(request.app.state.graph, principal.user_id, **body.model_dump())


def private_messages(values: dict, user_id: UUID, thread_id: str) -> list[dict]:
    messages = serialize_messages(values.get("messages", []))
    with get_session_factory(get_settings())() as session:
        rows = session.scalars(select(QueryBillingRecord).filter_by(user_id=user_id, thread_id=thread_id))
        by_message = {row.message_id: usage(row) for row in rows}
    for msg in messages:
        if msg.get("type") == "ai" and msg.get("id") in by_message:
            msg["usage"] = by_message[msg["id"]]
    return messages


@dataclass
class Run:
    id: UUID
    user_id: UUID
    thread_id: str
    question: str

    @classmethod
    def prepare(cls, user_id: UUID, question: str, thread_id: str | None, create: bool = False):
        """Validate, gate funds and claim the user's run slot before any graph work.

        A new thread is written in the same transaction, so a refused run leaves
        none behind. `create` lets the web client name a thread that does not exist yet.
        The run slot is claimed before funds are read: a previous run releases its slot
        only after settling, so holding the slot guarantees a settled balance, and a
        duplicate request for the same new thread gets 409 instead of a key conflict.
        """
        if not question.strip():
            raise HTTPException(422, "Question required")
        run_id = uuid4()
        with get_session_factory(get_settings()).begin() as session:
            thread = session.get(Thread, thread_id) if thread_id else None
            usable = thread.user_id == user_id if thread else thread_id is None or create
            if not usable:
                raise HTTPException(404, "not found")
            acquire_run(session, user_id, run_id)
            check_funds(session, user_id)
            if thread is None:
                thread_id = thread_id or str(uuid4())
                thread = Thread(thread_id=thread_id, user_id=user_id)
                session.add(thread)
            thread.updated_at = utc_now()
            if not thread.title:
                thread.title = question.strip()[:120]
        return cls(run_id, user_id, thread_id, question)

    async def execute(self, graph, events=None, research_only=False) -> tuple[dict, dict]:
        """Run the graph, then settle once. Errors and fallback answers cost nothing."""
        config = {"configurable": {"thread_id": self.thread_id}, "run_id": self.id,
                  "metadata": {"user_id": str(self.user_id)}}
        payload = {"messages": [HumanMessage(content=self.question, id=str(self.id))],
                   "research_only": research_only}
        started = time.perf_counter()
        ttft_ms = None
        values: dict = {}
        error = None
        redact = StreamRedactor()
        with capture_run_telemetry() as telemetry:
            try:
                async for mode, chunk in graph.astream(
                    payload, config=config, stream_mode=["messages", "updates", "custom"],
                ):
                    if ttft_ms is None and mode == "messages" and _is_answer_text(*chunk):
                        ttft_ms = _ms_since(started)
                    if events is not None:
                        for name, data in stream_events(mode, chunk):
                            events.put_nowait((name, redact(name, data)))
                values = (await graph.aget_state(config)).values
                if not values.get("synthesis_ok"):
                    return values, await asyncio.to_thread(unbilled, self.user_id)
                answer = values["messages"][-1]
                return values, await asyncio.to_thread(
                    settle, self.user_id, self.id, self.thread_id, answer.id, values)
            except BaseException as exc:
                error = type(exc).__name__
                raise
            finally:
                _log_run_summary(self.id, values, telemetry, _ms_since(started), ttft_ms, error)
                await asyncio.shield(asyncio.to_thread(release_run, self.user_id, self.id))


def _ms_since(started: float) -> int:
    return int(round((time.perf_counter() - started) * 1000))


def _is_answer_text(message, metadata: dict) -> bool:
    """A streamed chunk of answer text, as opposed to a whole message or internal output."""
    return (
        isinstance(message, AIMessageChunk)
        and metadata.get("langgraph_node") == ANSWER_NODE
        and any(token["content"] for token in _token_payloads(message.content))
    )


def _log_run_summary(run_id: UUID, values: dict, telemetry: RunTelemetry, total_ms: int,
                     ttft_ms: int | None, error: str | None) -> None:
    """One structured line per run for latency and cost dashboards. Never the user's text."""
    try:
        stages = telemetry.node_telemetry
        try:
            cost = price_usage(telemetry.usage_records)["upstream_cost_micro_usd"] / 1e6
        except Exception:
            cost = None
        summary = {
            "run_id": str(run_id),
            "route": values.get("route"),
            "synthesis_ok": bool(values.get("synthesis_ok")),
            "total_ms": total_ms,
            "ttft_ms": ttft_ms,
            "gate_path": next(
                (s["meta"]["gate_path"] for s in stages if "gate_path" in s.get("meta", {})), None
            ),
            "upstream_cost_usd": cost,
            "stages": stages,
        }
        if error:
            summary["error"] = error
        logger.info("run_summary %s", json.dumps(summary, default=str))
    except Exception:
        logger.warning("Could not log run summary", exc_info=True)


async def ask(graph: Any, user_id: UUID, question: str, conversation_id: str | None = None,
              include_trace: bool = False) -> dict:
    """REST and MCP entry point. Returns the REST shape or raises HTTPException."""
    run = await asyncio.to_thread(Run.prepare, user_id, question, conversation_id)
    try:
        # Agents call this for research, so every call they pay for is researched.
        values, charge = await run.execute(graph, research_only=True)
    except Exception:
        logger.exception("Research failed")
        raise HTTPException(502, "Research failed. You were not charged.") from None
    if not values.get("synthesis_ok"):
        raise HTTPException(502, "Research produced no answer. You were not charged.")
    answer = values["messages"][-1]
    result = {
        "answer": values["cited_answer"], "citations": values.get("answer_sources", []),
        "conversation_id": run.thread_id, "usage": charge,
    }
    if include_trace:
        result["trace"], _ = redact_trace(answer.additional_kwargs.get("research_trace"))
    return result


def stream_events(mode: str, chunk):
    if mode == "messages":
        message, metadata = chunk
        # Only the answer streams: other nodes' output (structured JSON, Grok search) is internal.
        if (
            isinstance(message, BaseMessage)
            and metadata.get("langgraph_node") == ANSWER_NODE
            and "nostream" not in (metadata.get("tags") or [])
        ):
            for token in _token_payloads(message.content):
                yield "token", {**token, "node": ANSWER_NODE}
    elif mode == "updates" and isinstance(chunk, dict):
        yield "update", {"nodes": list(chunk)}
    elif mode == "custom" and isinstance(chunk, dict) and chunk.get("kind") == "phase":
        yield "phase", {k: chunk[k] for k in ("phase", "status", "meta", "detail") if k in chunk}


class WebMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str
    content: str = Field(max_length=8000)
    id: str | None = None


class WebInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    messages: tuple[WebMessage]


class WebRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    thread_id: UUID  # chosen by the client; created by its first run
    input: WebInput


async def produce(graph, run: Run, events: asyncio.Queue):
    try:
        values, _ = await run.execute(graph, events)
        messages = await asyncio.to_thread(private_messages, values, run.user_id, run.thread_id)
        events.put_nowait(("values", {"messages": messages}))
        events.put_nowait(("done", {}))
    except Exception:
        logger.exception("Research stream failed")
        events.put_nowait(("error", {"error": "Research failed"}))
    finally:
        events.put_nowait(None)


async def consume(events: asyncio.Queue):
    while (item := await events.get()) is not None:
        name, payload = item
        yield {"event": name, "data": json.dumps(payload)}


# Keep a strong reference through settlement even if the socket closes.
_streams: set[asyncio.Task] = set()


@router.post("/runs/stream")
async def stream(request: Request, body: WebRequest, principal: Principal = Depends(require_privy)):
    message, = body.input.messages
    if message.type != "human":
        raise HTTPException(422, "Expected a human message")
    run = await asyncio.to_thread(
        Run.prepare, principal.user_id, message.content, str(body.thread_id), create=True)
    events = asyncio.Queue()
    task = asyncio.create_task(produce(request.app.state.graph, run, events))
    _streams.add(task)
    task.add_done_callback(_streams.discard)
    return EventSourceResponse(consume(events))
