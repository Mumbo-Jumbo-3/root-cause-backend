import json
import logging
import re
import time
from typing import Literal

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Overwrite
from pydantic import BaseModel, Field, field_validator

from health_agent.attribution import citation_weights, cited_sources, inline_citations
from health_agent.config import Settings
from health_agent.data_hub import format_posts_for_judge, search_trusted_posts
from health_agent.metering import ensure_search_usage, metered, record_usage
from health_agent.models import (
    get_claude_classifier_model,
    get_claude_conversational_model,
    get_claude_judge_model,
    get_claude_synthesis_model,
    get_unrestricted_grok_model,
)
from health_agent.rag.retriever import (
    embed_queries_cached,
    reciprocal_rank_fusion,
    rerank_documents,
    retrieve_documents,
)
from health_agent.state import AgentState
from health_agent.trace import (
    TRACE_VERSION,
    cited_text_and_citations,
    doc_id,
    docs_detail,
    filter_uncited_urls,
    findings_detail,
    grok_cited_urls,
    phase_event,
    post_urls,
    synthesis_documents,
)


logger = logging.getLogger(__name__)

STATUS_SUCCESS = "success"
STATUS_EMPTY = "empty"
STATUS_ERROR = "error"
STATUS_SKIPPED = "skipped"

ROUTE_CONVERSATIONAL = "conversational"
ROUTE_RESEARCH = "research"

NO_RAG_RESULTS = "No relevant documents found."

# How much of the conversation the classifier and synthesis steps see.
HISTORY_MESSAGES = 6
HISTORY_MESSAGE_CHARS = 1500
SYNTHESIS_HISTORY_MESSAGES = 8

# Cross-encoder rerank thresholds for zero-cost sufficiency fast-pass.
FAST_GATE_MIN_DOCS = 6
FAST_GATE_MIN_STRONG_DOCS = 3
FAST_GATE_STRONG_SCORE = 0.65
FAST_GATE_MIN_FINDINGS = 2
FAST_GATE_STRONG_POST_SCORE = 0.50

SYNTHESIS_FALLBACK_TEXT = (
    "I wasn't able to assemble a complete answer from the evidence I gathered. "
    "Try rephrasing your question or adding specifics."
)


def _elapsed_ms(started: float) -> int:
    return int(round((time.perf_counter() - started) * 1000))


def _emit_phase(
    phase: str,
    status: str,
    meta: dict | None = None,
    detail: dict | None = None,
    *,
    duration_ms: int | None = None,
) -> None:
    """Emit a phase lifecycle event to the LangGraph custom stream writer.

    Consumed by server._stream_events and forwarded as SSE `event: phase` to the
    frontend's stage timeline. Silently no-ops outside a streaming context
    (e.g. in unit tests), so node functions can call this unconditionally.
    """
    try:
        writer = get_stream_writer()
    except Exception:
        return
    if writer is None:
        return
    try:
        writer(
            {"kind": "phase", **phase_event(phase, status, meta, detail, duration_ms=duration_ms)}
        )
    except Exception:
        logger.debug("stream writer dropped phase event", exc_info=True)


def _complete_phase(
    phase: str,
    meta: dict,
    detail: dict | None = None,
    *,
    started: float | None = None,
) -> dict:
    """Emit a phase's completed event and return it as an `AgentState.trace` update."""
    duration_ms = _elapsed_ms(started) if started is not None else None
    event = phase_event(phase, "completed", meta, detail, duration_ms=duration_ms)
    _emit_phase(phase, "completed", meta, detail, duration_ms=duration_ms)
    return {"trace": [event]}


class SearchFinding(BaseModel):
    claim: str = ""
    source_urls: list[str] = Field(default_factory=list)
    relevance: str = ""

    @field_validator("source_urls", mode="before")
    @classmethod
    def _coerce_source_urls(cls, value):
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        if isinstance(value, list):
            return [url for url in value if isinstance(url, str)]
        return value


class UnrestrictedSearchAnalysis(BaseModel):
    findings: list[SearchFinding] = Field(default_factory=list)


class QuestionAnalysis(BaseModel):
    standalone_question: str
    is_womens_health: bool
    route: Literal["conversational", "research"]
    search_queries: list[str]
    target_handles: list[str]

    @field_validator("route", mode="before")
    @classmethod
    def _coerce_route(cls, value):
        if isinstance(value, str) and value.strip().lower() == ROUTE_CONVERSATIONAL:
            return ROUTE_CONVERSATIONAL
        return ROUTE_RESEARCH

    @field_validator("search_queries", "target_handles", mode="before")
    @classmethod
    def _coerce_string_list(cls, value):
        if value is None:
            return []
        if isinstance(value, str):
            return [value] if value.strip() else []
        if isinstance(value, list):
            return [str(v) for v in value if isinstance(v, str) and v.strip()]
        return []


class SufficiencyVerdict(BaseModel):
    sufficient: bool
    reason: str


def _invoke_structured(model, messages: list, model_name: str):
    response = model.invoke(messages)
    raw = response.get("raw")
    if raw is not None:
        record_usage("anthropic", model_name, raw.usage_metadata)
    if response.get("parsing_error") is not None or response.get("parsed") is None:
        raise response.get("parsing_error") or ValueError("Structured output returned no parsed model")
    return response["parsed"]


def _bounded_history(messages: list) -> list:
    """Keep recent prior turns and ensure history starts on a human message."""
    recent = list(messages[-SYNTHESIS_HISTORY_MESSAGES:])
    while recent and getattr(recent[0], "type", None) != "human":
        recent.pop(0)
    return recent


def _has_strong_evidence(state: AgentState) -> bool:
    """Skip the LLM judge when every consulted evidence channel is strong."""
    if state.get("trusted_search_status") != STATUS_SUCCESS:
        return False
    if (
        state.get("base_rag_status") == STATUS_ERROR
        or state.get("enrich_rag_status") == STATUS_ERROR
    ):
        return False
    if state.get("is_womens_health"):
        if state.get("womens_health_search_status") != STATUS_SUCCESS:
            return False
        if not (state.get("womens_health_search_findings") or []):
            return False
    findings = state.get("trusted_search_findings") or []
    if len(findings) < FAST_GATE_MIN_FINDINGS:
        return False
    scored_findings = [
        float(f["score"]) for f in findings if isinstance(f.get("score"), (int, float))
    ]
    if scored_findings:
        strong_posts = sum(1 for score in scored_findings if score >= FAST_GATE_STRONG_POST_SCORE)
        if strong_posts < FAST_GATE_MIN_FINDINGS:
            return False
    merged_docs = state.get("merged_rag_docs") or []
    if len(merged_docs) < FAST_GATE_MIN_DOCS:
        return False
    strong_docs = sum(
        1
        for doc in merged_docs
        if isinstance(doc.metadata.get("relevance_score"), (int, float))
        and float(doc.metadata["relevance_score"]) >= FAST_GATE_STRONG_SCORE
    )
    return strong_docs >= FAST_GATE_MIN_STRONG_DOCS


def _message_text(message) -> str:
    content = message.content
    if isinstance(content, list):
        content = "\n".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content).strip()


def _conversation_transcript(messages: list) -> str:
    """The last few turns as plain text, with long answers cut to their opening."""
    turns: list[str] = []
    for message in messages[-HISTORY_MESSAGES:]:
        text = _message_text(message)
        if not text:
            continue
        if len(text) > HISTORY_MESSAGE_CHARS:
            text = text[:HISTORY_MESSAGE_CHARS].rstrip() + " …"
        role = "User" if message.type == "human" else "Assistant"
        turns.append(f"{role}: {text}")
    return "\n\n".join(turns)


def _strip_grok_render_tags(content: str) -> str:
    return re.sub(r"<grok:render[^>]*>.*?</grok:render>", "", content, flags=re.DOTALL)


def _extract_raw_content(raw: AIMessage) -> str:
    if isinstance(raw.content, list):
        content = "\n".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in raw.content
            if not (isinstance(block, dict) and block.get("type") == "tool_use")
        ).strip()
    else:
        content = str(raw.content).strip()

    if content.startswith("```"):
        content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()

    return _strip_grok_render_tags(content).strip()


def _parse_json_content(content: str) -> dict:
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", content)
        if match:
            return json.loads(match.group())
        raise


def _normalize_queries(queries: list[str], original_query: str) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for query in queries:
        cleaned = query.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        normalized.append(cleaned)

    if not normalized:
        return [original_query]
    return normalized


def _coerce_findings_payload(parsed: dict, fallback_relevance: str) -> dict:
    if "findings" not in parsed and parsed.get("initial_response"):
        parsed = {
            **parsed,
            "findings": [
                {
                    "claim": str(parsed["initial_response"]),
                    "source_urls": [],
                    "relevance": fallback_relevance,
                }
            ],
        }
    return parsed


def _fallback_findings(content: str, relevance: str) -> list[SearchFinding]:
    cleaned = _strip_grok_render_tags(content).strip()
    if not cleaned:
        return []
    return [SearchFinding(claim=cleaned, source_urls=[], relevance=relevance)]


def _normalize_findings(findings: list[SearchFinding]) -> list[dict[str, object]]:
    normalized: list[dict[str, object]] = []
    for finding in findings[:10]:
        claim = _strip_grok_render_tags(finding.claim).strip()
        relevance = _strip_grok_render_tags(finding.relevance).strip()
        source_urls: list[str] = []
        for url in finding.source_urls:
            cleaned_url = url.strip()
            if not cleaned_url.startswith(("http://", "https://")):
                continue
            if cleaned_url in source_urls:
                continue
            source_urls.append(cleaned_url)
            if len(source_urls) == 3:
                break

        if claim and relevance:
            normalized.append(
                {
                    "claim": claim,
                    "source_urls": source_urls,
                    "relevance": relevance,
                }
            )
    return normalized


def _findings_status(findings: list[dict[str, object]]) -> str:
    return STATUS_SUCCESS if findings else STATUS_EMPTY


def _format_findings(findings: list[dict[str, object]]) -> str:
    return json.dumps(findings, indent=2)


def _run_search_retrieval(
    queries: list[str],
    settings: Settings,
) -> list[Document]:
    return retrieve_documents(queries, settings)


def _docs_status(docs: list[Document]) -> str:
    return STATUS_SUCCESS if docs else STATUS_EMPTY


def _format_rag_context(docs: list[Document]) -> str:
    if not docs:
        return NO_RAG_RESULTS
    return "\n---\n".join(doc.page_content for doc in docs)


def build_judge_input(state: AgentState) -> str:
    """Assemble the exact user message sent to the sufficiency judge."""
    judge_sections = [
        f"## User Question\n{state['question']}",
        f"## Trusted X Findings\n{state['trusted_search_response']}",
    ]
    if state.get("womens_health_search_status") == STATUS_SUCCESS:
        judge_sections.append(
            f"## Women's-Health X Findings\n{state['womens_health_search_response']}"
        )
    judge_sections.append(f"## Retrieved Documents\n{state['rag_context']}")
    return "\n\n".join(judge_sections)


def build_graph(settings: Settings, checkpointer=None):
    unrestricted_grok = get_unrestricted_grok_model(settings)
    claude = get_claude_synthesis_model(settings)
    conversational_claude = get_claude_conversational_model(settings)
    judge = get_claude_judge_model(settings).with_structured_output(
        SufficiencyVerdict, method="json_schema", include_raw=True
    )
    classifier = get_claude_classifier_model(settings).with_structured_output(
        QuestionAnalysis, method="json_schema", include_raw=True
    )
    accounts = ", ".join(f"@{a}" for a in settings.trusted_x_accounts)
    womens_health_accounts = ", ".join(
        f"@{a}" for a in settings.womens_health_x_accounts
    )
    tracked_handles = {
        h.strip().lstrip("@").lower(): h.strip().lstrip("@")
        for h in (*settings.trusted_x_accounts, *settings.womens_health_x_accounts)
        if h.strip()
    }

    unrestricted_search_system = """You are a knowledgeable health and wellness assistant.
Use unrestricted X Search results to answer the user's question. Always run at least one
X Search tool call before answering.

Return ONLY a JSON object with:
- "findings": 3-10 objects grounded in relevant posts from X Search. Prefer
  3-5 findings unless the question has multiple distinct clinical or practical facets.
  Each finding must include:
  - "claim": a specific, non-duplicative, evidence-grounded point
  - "source_urls": an array of exact X post URLs supporting the claim
  - "relevance": why this finding matters for the user's question

Use [] for "source_urls" if exact post URLs are unavailable. Never infer,
reconstruct, or fabricate URLs. Include at most 3 URLs per finding.

Do not include any text outside the JSON object."""

    classifier_system = f"""You prepare the user's latest question for research. The
conversation so far may come before it.

Tracked trusted accounts: {accounts}
Tracked women's-health accounts: {womens_health_accounts}

1. "standalone_question": rewrite the latest question so it can be researched with no
   access to the conversation. Resolve references ("it", "that dose", "what about for
   kids?") to what they point to, and keep the user's intent, scope and specifics. If it
   already stands alone, or is not a question at all (thanks, small talk), return it
   unchanged. Do not answer it.
2. "is_womens_health": whether the standalone question is specifically related to
   female physiology, pregnancy, postpartum, breastfeeding, fertility, menstrual or
   hormonal cycles, PCOS, menopause, or motherhood. General health questions that apply to
   both sexes are NOT women's-health-specific.
3. "route": choose one of:
   - "conversational": ONLY pure greetings, thanks, small talk, OR explicit requests to
     reformat, shorten, translate, or summarize the previous answer (e.g. "turn that into
     a checklist", "give me a 3-bullet TL;DR", "simplify the language") that introduce ZERO
     new health questions, claims, dosages, forms, safety checks, or "why/how" follow-ups.
     When in doubt, ALWAYS choose "research".
   - "research": any health, nutrition, supplement, symptom, mechanism, dosage, safety,
     comparison, or clarification question that could benefit from cited evidence.
4. "search_queries": for "research" questions, 3 short, distinct search queries (2-6 words
   each) covering different facets, mechanisms, or key terms of the question (suitable for
   both vector and keyword search across the archive and creator posts). Empty array [] for
   "conversational".
5. "target_handles": array of handles from the tracked lists ONLY IF the user explicitly
   asks about a specific creator (e.g. "What does Grimhood recommend..."). Empty array []
   otherwise."""

    conversational_system = """You are a knowledgeable health and wellness assistant.
Respond concisely and helpfully to the user's message using only the conversation context.
Do not invent new citations or claim new research was performed.
Disclaimers are provided elsewhere. Do not mention internal implementation details."""

    synthesis_system = """You are a knowledgeable health and wellness assistant.
Evidence is attached as documents from up to four channels:
1. A curated research archive (titles name the source work and author)
2. Trusted X accounts (individual posts, threads, or replies with parent context)
3. Trusted women's-health X accounts (only present for women's-health questions)
4. Broader X search (may be absent)

Each X document holds one source post (or, for broader X search if posts were unavailable,
a search summary). Ground claims directly in what the posts say rather than any summary,
and use posts as evidence rather than repeating them verbatim.

Reading trusted posts:
- A post may open with [Agreeing with @someone: "..."]. The creator backed that claim, so
  treat it as the creator's view, not @someone's.
- A post's context may say what the creator was responding to. Use that to understand their
  point, never as a source. If it is a claim they reject, mention it only as what they dispute.
- The creator's own earlier posts are attached as separate documents when relevant. Take the
  claim from that document, so the citation shows the words that support it. If it isn't
  attached, leave the claim out.

Weighing trusted posts:
- A point that several creators make independently is stronger evidence than one creator's
  view. Say when creators agree, and cite each of them.
- A point only one creator makes is weaker evidence. Show that with "may" or "limited
  evidence", and leave it out if it wouldn't change what the reader does.
- Each post's context gives its date. If one creator's posts directly contradict each other,
  prefer the newer one and say that their view changed. If a creator corrects their own post,
  use only the corrected version.

Write for a smart non-expert who wants to know what to do.
- Open with the direct answer in 1-3 sentences, or up to 5 bullets for a protocol.
  No preamble or notes about sources.
- Then give only what helps the reader act or decide: amounts, timing and why it works.
  Stop when the question is answered.
- Never cut what could change the decision: safety risks, interactions, who should avoid it
  or check with a doctor first, and the strongest evidence against the advice.
- If creators or archive authors give different advice on what the user asked, add a short
  "Where they disagree" section. Name who is on each side, with their current position and
  reason, and say if someone changed their mind. Then say which you'd follow and why. The
  opening answer must not present one side as settled. Only creators and archive authors
  count as sides, never the people they reply to.
- Everywhere else, state the advice, not who said it, unless the user asked about a creator.
  Citations already show the source.
- When you do mention who holds a view, including to say that only one creator does, use
  their name or @handle, never "one creator", "another" or "some sources".
- Merge sources that agree into one statement and cite them all.
- One idea per bullet, in plain words. Explain a technical term the first time you use it.

Ground specific claims, including the opening answer, in the attached documents so they
carry citations. Do not write your own reference numbers, footnotes, or sources list.
Cite only a passage that itself states the claim. Add nothing from your own knowledge, safety
warnings included, and don't point out safety questions the documents leave open. Build the
core advice from the archive wherever it covers the question, then add trusted accounts, then
broader X. Mention gaps in the evidence only when they limit the answer.

Disclaimers are provided elsewhere. Do not mention filenames or internal implementation details."""

    judge_system = """You are evaluating whether the provided evidence adequately answers
the user's health question.

Given:
- The user's question
- Retrieved RAG documents from the curated research archive
- Relevant posts from trusted X accounts (and women's-health accounts when applicable).
  A post's context is marked as not evidence: judge only what the creators themselves say.

Decide:
- "sufficient": boolean — true if the evidence is specific, on-topic, and comprehensive
  enough to form a practical answer; false if key aspects of the question are uncovered,
  evidence is thin, or sources conflict in ways that need external corroboration.
- "reason": one short sentence shown to the user explaining the verdict: what the
  evidence covers well, or which aspect of the question it leaves thin. Plain language;
  don't name internal channels or systems."""

    def classify_womens_health(state: AgentState):
        started = time.perf_counter()
        _emit_phase("classify_womens_health", "started")
        turn_start = {
            "run_started_at": time.time(),
            "synthesis_ok": False, "creator_weights": [], "answer_sources": [],
            "cited_answer": "",
        }
        *history, last_message = state["messages"]
        latest = _message_text(last_message)
        transcript = _conversation_transcript(history)
        classifier_user = (
            f"## Conversation so far\n{transcript}\n\n## Latest question\n{latest}"
            if transcript
            else latest
        )
        try:
            result: QuestionAnalysis = _invoke_structured(
                classifier,
                [
                    SystemMessage(content=classifier_system),
                    HumanMessage(content=classifier_user),
                ],
                settings.anthropic_classifier_model,
            )
            # A first message is researched verbatim; only follow-ups are rewritten.
            question = (transcript and result.standalone_question.strip()) or latest
            route = ROUTE_RESEARCH if state.get("research_only") else result.route
            search_queries = (
                _normalize_queries(result.search_queries[:4], question)
                if route == ROUTE_RESEARCH
                else []
            )
            target_handles = [
                tracked_handles[key]
                for raw_handle in result.target_handles
                if (key := raw_handle.strip().lstrip("@").lower()) in tracked_handles
            ]
            # Deduplicate preserving order.
            target_handles = list(dict.fromkeys(target_handles))
            if question != latest:
                logger.info("Researching follow-up %r as %r", latest, question)

            # Pre-warm the shared embedding cache once for both archive RAG and Data Hub
            # when both Voyage and at least one vector backend are configured.
            if (
                route == ROUTE_RESEARCH
                and settings.voyage_api_key.strip()
                and (settings.database_url.strip() or settings.data_hub_url.strip())
            ):
                try:
                    embed_queries_cached(_normalize_queries([question, *search_queries], question)[:8], settings)
                except Exception:
                    logger.debug("Pre-warming query embeddings failed; retrieval nodes will retry", exc_info=True)

            classify_meta = {
                "status": STATUS_SUCCESS,
                "is_womens_health": result.is_womens_health,
                "route": route,
            }
            duration_ms = _elapsed_ms(started)
            _emit_phase(
                "classify_womens_health", "completed", classify_meta, duration_ms=duration_ms
            )
            update: dict = {
                **turn_start,
                "trace": Overwrite(
                    [
                        phase_event(
                            "classify_womens_health",
                            "completed",
                            classify_meta,
                            duration_ms=duration_ms,
                        )
                    ]
                ),
                "is_womens_health": result.is_womens_health,
                "question": question,
                "route": route,
                "trusted_refined_queries": search_queries,
                "target_handles": target_handles,
            }
            if route == ROUTE_CONVERSATIONAL:
                update.update(
                    {
                        "trusted_search_findings": [],
                        "trusted_search_response": "",
                        "trusted_refined_queries": [],
                        "target_handles": [],
                        "trusted_search_status": STATUS_SKIPPED,
                        "womens_health_search_findings": [],
                        "womens_health_search_response": "",
                        "womens_health_search_status": STATUS_SKIPPED,
                        "unrestricted_search_findings": [],
                        "unrestricted_search_response": "",
                        "unrestricted_search_status": STATUS_SKIPPED,
                        "base_rag_docs": [],
                        "base_rag_status": STATUS_SKIPPED,
                        "enrich_rag_docs": [],
                        "enrich_rag_status": STATUS_SKIPPED,
                        "merged_rag_docs": [],
                        "rag_status": STATUS_SKIPPED,
                        "rag_context": NO_RAG_RESULTS,
                        "sufficient": True,
                        "gate_reason": "",
                    }
                )
            return update
        except Exception:
            logger.exception("Question classifier failed; researching the message as written")
            classify_meta = {
                "status": STATUS_ERROR,
                "is_womens_health": False,
                "route": ROUTE_RESEARCH,
            }
            duration_ms = _elapsed_ms(started)
            _emit_phase(
                "classify_womens_health", "completed", classify_meta, duration_ms=duration_ms
            )
            return {
                **turn_start,
                "trace": Overwrite(
                    [
                        phase_event(
                            "classify_womens_health",
                            "completed",
                            classify_meta,
                            duration_ms=duration_ms,
                        )
                    ]
                ),
                "is_womens_health": False,
                "question": latest,
                "route": ROUTE_RESEARCH,
                "trusted_refined_queries": [latest],
                "target_handles": [],
            }

    def womens_health_search(state: AgentState):
        started = time.perf_counter()
        if not state.get("is_womens_health"):
            return {
                **_complete_phase(
                    "womens_health_search", {"status": STATUS_SKIPPED}, started=started
                ),
                "womens_health_search_findings": [],
                "womens_health_search_response": "",
                "womens_health_search_status": STATUS_SKIPPED,
            }

        _emit_phase("womens_health_search", "started")
        question = state["question"]
        search_queries = state.get("trusted_refined_queries") or [question]
        target_handles = state.get("target_handles") or []
        dh_stats: dict[str, object] = {}

        try:
            findings = search_trusted_posts(
                question,
                allowed_handles=settings.womens_health_x_accounts,
                search_queries=search_queries,
                target_handles=target_handles,
                settings=settings,
                max_posts=settings.data_hub_womens_health_max_posts,
                stats=dh_stats,
            )
            cleaned_response = format_posts_for_judge(findings)
            status = _findings_status(findings)
            meta: dict[str, object] = {"status": status, "posts": len(findings)}
            if "data_hub_took_ms" in dh_stats:
                meta["data_hub_took_ms"] = dh_stats["data_hub_took_ms"]
            return {
                **_complete_phase(
                    "womens_health_search",
                    meta,
                    findings_detail(findings, "x-womens"),
                    started=started,
                ),
                "womens_health_search_findings": findings,
                "womens_health_search_response": cleaned_response,
                "womens_health_search_status": status,
            }
        except Exception:
            logger.exception("Women's-health Data Hub search failed")
            meta = {"status": STATUS_ERROR}
            if "data_hub_took_ms" in dh_stats:
                meta["data_hub_took_ms"] = dh_stats["data_hub_took_ms"]
            return {
                **_complete_phase("womens_health_search", meta, started=started),
                "womens_health_search_findings": [],
                "womens_health_search_response": "[]",
                "womens_health_search_status": STATUS_ERROR,
            }

    def trusted_search(state: AgentState):
        started = time.perf_counter()
        _emit_phase("trusted_search", "started")
        question = state["question"]
        search_queries = state.get("trusted_refined_queries") or [question]
        target_handles = state.get("target_handles") or []
        dh_stats: dict[str, object] = {}

        try:
            findings = search_trusted_posts(
                question,
                allowed_handles=settings.trusted_x_accounts,
                search_queries=search_queries,
                target_handles=target_handles,
                settings=settings,
                max_posts=settings.data_hub_trusted_max_posts,
                stats=dh_stats,
            )
            cleaned_response = format_posts_for_judge(findings)
            status = _findings_status(findings)
            meta: dict[str, object] = {"status": status, "posts": len(findings)}
            if "data_hub_took_ms" in dh_stats:
                meta["data_hub_took_ms"] = dh_stats["data_hub_took_ms"]
            return {
                **_complete_phase(
                    "trusted_search",
                    meta,
                    findings_detail(findings, "x-trusted", queries=search_queries),
                    started=started,
                ),
                "trusted_search_findings": findings,
                "trusted_search_response": cleaned_response,
                "trusted_search_status": status,
            }
        except Exception:
            logger.exception("Trusted Data Hub search failed")
            meta = {"status": STATUS_ERROR}
            if "data_hub_took_ms" in dh_stats:
                meta["data_hub_took_ms"] = dh_stats["data_hub_took_ms"]
            return {
                **_complete_phase("trusted_search", meta, started=started),
                "trusted_search_findings": [],
                "trusted_search_response": "[]",
                "trusted_search_status": STATUS_ERROR,
            }

    def unrestricted_grok_search(state: AgentState):
        started = time.perf_counter()
        _emit_phase("unrestricted_search", "started")
        question = state["question"]
        search_llm = unrestricted_grok.with_config({"tags": ["nostream"]}).bind(
            tools=[{"type": "x_search"}]
        )

        try:
            raw = search_llm.invoke(
                [
                    SystemMessage(content=unrestricted_search_system),
                    HumanMessage(content=question),
                ]
            )
            ensure_search_usage(settings.unrestricted_xai_model, raw)
            content = _extract_raw_content(raw)
            try:
                parsed = _parse_json_content(content)
            except json.JSONDecodeError:
                logger.warning("Unrestricted Grok returned malformed JSON; using content fallback")
                parsed = {
                    "findings": _fallback_findings(
                        content,
                        "Malformed JSON fallback from unrestricted X Search.",
                    )
                }

            parsed = _coerce_findings_payload(
                parsed,
                "Legacy response fallback from unrestricted X Search.",
            )
            result = UnrestrictedSearchAnalysis(**parsed)
            findings = _normalize_findings(result.findings)
            cited_urls = grok_cited_urls(raw)
            findings = filter_uncited_urls(findings, cited_urls)
            posts = post_urls(cited_urls)
            cleaned_response = _format_findings(findings)
            status = _findings_status(findings)
            return {
                **_complete_phase(
                    "unrestricted_search",
                    {"status": status, "findings": len(findings), "posts": len(posts)},
                    findings_detail(findings, "x-broad", posts=posts),
                    started=started,
                ),
                "unrestricted_search_findings": findings,
                "unrestricted_search_response": cleaned_response,
                "unrestricted_search_status": status,
            }
        except Exception:
            logger.exception("Unrestricted Grok search failed")
            return {
                **_complete_phase("unrestricted_search", {"status": STATUS_ERROR}, started=started),
                "unrestricted_search_findings": [],
                "unrestricted_search_response": "[]",
                "unrestricted_search_status": STATUS_ERROR,
            }

    def rag_retrieve_base(state: AgentState):
        started = time.perf_counter()
        _emit_phase("rag_base", "started")
        question = state["question"]
        try:
            docs = _run_search_retrieval([question], settings)
            status = _docs_status(docs)
            return {
                **_complete_phase(
                    "rag_base",
                    {"status": status, "docs": len(docs)},
                    docs_detail(docs),
                    started=started,
                ),
                "base_rag_docs": docs,
                "base_rag_status": status,
            }
        except Exception:
            logger.exception("Base RAG retrieval failed")
            return {
                **_complete_phase("rag_base", {"status": STATUS_ERROR, "docs": 0}, started=started),
                "base_rag_docs": [],
                "base_rag_status": STATUS_ERROR,
            }

    def rag_retrieve_enrich(state: AgentState):
        started = time.perf_counter()
        _emit_phase("rag_enrich", "started")
        question = state["question"]
        candidate_queries = [
            query
            for query in state["trusted_refined_queries"]
            if query.strip().lower() != question.strip().lower()
        ]

        if not candidate_queries:
            return {
                **_complete_phase(
                    "rag_enrich", {"status": STATUS_SKIPPED, "docs": 0}, started=started
                ),
                "enrich_rag_docs": [],
                "enrich_rag_status": STATUS_EMPTY,
            }

        try:
            docs = _run_search_retrieval(candidate_queries, settings)
            status = _docs_status(docs)
            return {
                **_complete_phase(
                    "rag_enrich",
                    {"status": status, "docs": len(docs), "queries": len(candidate_queries)},
                    # rag_base runs in this same superstep, so its docs aren't known yet:
                    # carry every doc's text and leave dedup to rag_merge.
                    docs_detail(docs, queries=candidate_queries),
                    started=started,
                ),
                "enrich_rag_docs": docs,
                "enrich_rag_status": status,
            }
        except Exception:
            logger.exception("Enriched RAG retrieval failed")
            return {
                **_complete_phase(
                    "rag_enrich", {"status": STATUS_ERROR, "docs": 0}, started=started
                ),
                "enrich_rag_docs": [],
                "enrich_rag_status": STATUS_ERROR,
            }

    def rag_merge(state: AgentState):
        started = time.perf_counter()
        _emit_phase("rag_merge", "started")
        question = state["question"]
        try:
            merged_docs = reciprocal_rank_fusion(
                [state["base_rag_docs"], state["enrich_rag_docs"]],
                [1.0, 1.0],
                k=settings.rrf_k,
            )
            reranked_docs = rerank_documents(question, merged_docs, settings)
            rag_status = _docs_status(reranked_docs)
            base_ids = {doc_id(doc) for doc in state["base_rag_docs"]}
            enrich_ids = {doc_id(doc) for doc in state["enrich_rag_docs"]}
            if rag_status == STATUS_EMPTY and (
                state["base_rag_status"] == STATUS_ERROR
                and state["enrich_rag_status"] == STATUS_ERROR
            ):
                rag_status = STATUS_ERROR

            return {
                **_complete_phase(
                    "rag_merge",
                    {"status": rag_status, "docs": len(reranked_docs)},
                    docs_detail(
                        reranked_docs,
                        base_ids=base_ids,
                        enrich_ids=enrich_ids,
                        # Every merged doc came from base or enrich, whose events carry its text.
                        sent_ids=base_ids | enrich_ids,
                    ),
                    started=started,
                ),
                "merged_rag_docs": reranked_docs,
                "rag_status": rag_status,
                "rag_context": _format_rag_context(reranked_docs),
            }
        except Exception:
            logger.exception("RAG merge failed")
            return {
                **_complete_phase(
                    "rag_merge", {"status": STATUS_ERROR, "docs": 0}, started=started
                ),
                "merged_rag_docs": [],
                "rag_status": STATUS_ERROR,
                "rag_context": NO_RAG_RESULTS,
            }

    def sufficiency_gate(state: AgentState):
        started = time.perf_counter()
        _emit_phase("gate", "started")
        rag_errored = (
            state["base_rag_status"] == STATUS_ERROR
            and state["enrich_rag_status"] == STATUS_ERROR
        )
        if state["trusted_search_status"] == STATUS_ERROR or rag_errored:
            logger.info("Sufficiency gate: upstream ERROR, routing to unrestricted Grok")
            reason = "A search step failed, so the search was broadened to cover the gap."
            return {
                **_complete_phase(
                    "gate",
                    {"sufficient": False, "path": "error"},
                    {"sufficient": False, "path": "error", "reason": reason},
                    started=started,
                ),
                "sufficient": False,
                "gate_reason": reason,
            }

        if _has_strong_evidence(state):
            reason = "Strong evidence from the curated archive and trusted accounts covers this question."
            logger.info("Sufficiency gate: strong rerank fast-pass, skipping LLM judge")
            return {
                **_complete_phase(
                    "gate",
                    {"sufficient": True, "path": "fast_pass"},
                    {"sufficient": True, "path": "fast_pass", "reason": reason},
                    started=started,
                ),
                "sufficient": True,
                "gate_reason": reason,
                "unrestricted_search_findings": [],
                "unrestricted_search_response": "",
                "unrestricted_search_status": STATUS_SKIPPED,
            }

        judge_user = build_judge_input(state)
        try:
            verdict: SufficiencyVerdict = _invoke_structured(
                judge,
                [SystemMessage(content=judge_system), HumanMessage(content=judge_user)],
                settings.anthropic_judge_model,
            )
            sufficient = verdict.sufficient
            reason = verdict.reason.strip()
            logger.info(
                "Sufficiency judge decided sufficient=%s reason=%s",
                sufficient,
                reason,
            )
        except Exception:
            logger.exception("Sufficiency judge failed; defaulting to insufficient")
            sufficient = False
            reason = ""

        gate_update = {
            **_complete_phase(
                "gate",
                {"sufficient": sufficient, "path": "judge"},
                {"sufficient": sufficient, "path": "judge", "reason": reason},
                started=started,
            ),
            "gate_reason": reason,
        }

        if sufficient:
            return {
                **gate_update,
                "sufficient": True,
                "unrestricted_search_findings": [],
                "unrestricted_search_response": "",
                "unrestricted_search_status": STATUS_SKIPPED,
            }
        return {**gate_update, "sufficient": False}

    def route_from_classifier(state: AgentState):
        if state.get("route") == ROUTE_CONVERSATIONAL:
            return "claude_synthesize"
        return ["trusted_search", "womens_health_search", "rag_retrieve_base", "rag_retrieve_enrich"]

    def route_from_gate(state: AgentState) -> str:
        return "unrestricted_grok_search" if not state["sufficient"] else "claude_synthesize"

    def claude_synthesize(state: AgentState):
        started = time.perf_counter()
        research_elapsed_ms = int(
            (time.time() - state.get("run_started_at", time.time())) * 1000
        )
        original_question = str(state["messages"][-1].content)
        is_conversational = state.get("route") == ROUTE_CONVERSATIONAL
        prior_messages = _bounded_history(state["messages"][:-1])

        if is_conversational:
            evidence_ids: list[str] = []
            sources: list[dict] = []
            synth_model = conversational_claude
            synth_model_name = settings.anthropic_conversational_model
            messages = [
                SystemMessage(content=conversational_system),
                *prior_messages,
                HumanMessage(content=original_question),
            ]
            logger.info(
                "claude_synthesize invoke (conversational): model=%s prior_msgs=%d",
                synth_model_name,
                len(prior_messages),
            )
        else:
            synth_model = claude
            synth_model_name = settings.anthropic_synthesis_model
            unrestricted_status = state["unrestricted_search_status"]
            unrestricted_skipped = unrestricted_status == STATUS_SKIPPED
            womens_health_status = state.get("womens_health_search_status", STATUS_SKIPPED)
            womens_health_present = womens_health_status != STATUS_SKIPPED

            # Evidence goes to Claude as citable documents; evidence_ids[i] names
            # document i so citations resolve back to items in the research trace.
            archive_count = len(state["merged_rag_docs"])
            x_channels = [
                ("Trusted X accounts", "x-trusted", state.get("trusted_search_findings", []))
            ]
            if womens_health_present:
                x_channels.append(
                    (
                        "Trusted women's-health X accounts",
                        "x-womens",
                        state.get("womens_health_search_findings", []),
                    )
                )
            if not unrestricted_skipped:
                x_channels.append(
                    ("Broader X search", "x-broad", state.get("unrestricted_search_findings", []))
                )
            evidence = synthesis_documents(state["merged_rag_docs"], x_channels)
            documents = [item.document for item in evidence]
            evidence_ids = [item.evidence_id for item in evidence]
            sources = [item.source for item in evidence]

            _emit_phase("synthesize", "started", detail={"evidence": evidence_ids})

            priority_lines = [
                "1. Curated research archive",
                "2. Trusted X accounts",
            ]
            next_idx = 3
            if womens_health_present:
                priority_lines.append(f"{next_idx}. Trusted women's-health X accounts")
                next_idx += 1
            if not unrestricted_skipped:
                priority_lines.append(f"{next_idx}. Broader X search")

            sections = [
                f"## User Question\n{original_question}",
                "## Evidence Priority\n" + "\n".join(priority_lines),
            ]

            status_lines = [
                f"- Trusted X Search: {state['trusted_search_status']}",
                f"- Base RAG: {state['base_rag_status']}",
                f"- Enriched RAG: {state['enrich_rag_status']}",
                f"- RAG Aggregate: {state['rag_status']}",
            ]
            if womens_health_present:
                status_lines.insert(
                    1, f"- Women's-Health X Search: {womens_health_status}"
                )
            if not unrestricted_skipped:
                status_lines.insert(1, f"- Unrestricted X Search: {unrestricted_status}")
            sections.append("## Branch Status\n" + "\n".join(status_lines))

            if documents:
                sections.append(
                    f"## Evidence\n{archive_count} curated research archive excerpts and "
                    f"{len(documents) - archive_count} X findings are attached as documents."
                )
            else:
                sections.append("## Evidence\nNo evidence documents were retrieved.")

            user_content = "\n\n".join(sections)
            human_content = (
                [*documents, {"type": "text", "text": user_content}] if documents else user_content
            )

            messages = [
                SystemMessage(content=synthesis_system),
                *prior_messages,
                HumanMessage(content=human_content),
            ]

            logger.info(
                "claude_synthesize invoke: model=%s trusted=%s womens_health=%s base_rag=%s enrich_rag=%s rag=%s unrestricted=%s documents=%d user_chars=%d",
                synth_model_name,
                state["trusted_search_status"],
                womens_health_status,
                state["base_rag_status"],
                state["enrich_rag_status"],
                state["rag_status"],
                unrestricted_status,
                len(documents),
                len(user_content),
            )

        response = synth_model.invoke(messages)
        record_usage("anthropic", synth_model_name, response.usage_metadata)
        text, citations = cited_text_and_citations(response.content, evidence_ids)
        content_blocks = (
            len(response.content) if isinstance(response.content, list) else None
        )
        logger.info(
            "claude_synthesize response: type=%s content_type=%s blocks=%s chars=%d citations=%d raw_preview=%s",
            type(response).__name__,
            type(response.content).__name__,
            content_blocks,
            len(text),
            len(citations),
            repr(response.content)[:500],
        )

        synthesis_ok = bool(text.strip()) and text.strip() != SYNTHESIS_FALLBACK_TEXT
        if not synthesis_ok:
            logger.warning(
                "claude_synthesize returned empty content; emitting fallback. raw=%s",
                repr(response.content)[:2000],
            )
            text, citations = SYNTHESIS_FALLBACK_TEXT, []

        if is_conversational:
            # Skip emitting a research trace or stage events so the UI shows no timeline card.
            answer = AIMessage(
                content=text,
                id=response.id,
                additional_kwargs={"citations": []},
                response_metadata=response.response_metadata,
                usage_metadata=response.usage_metadata,
            )
            return {
                "messages": [answer],
                "synthesis_ok": synthesis_ok,
                "creator_weights": [],
                "answer_sources": [],
            }

        completed = _complete_phase(
            "synthesize",
            {"status": STATUS_SUCCESS if synthesis_ok else STATUS_ERROR},
            {"evidence": evidence_ids},
            started=started,
        )
        research_trace = {
            "version": TRACE_VERSION,
            "elapsed_ms": research_elapsed_ms,
            "events": [*state.get("trace", []), *completed["trace"]],
        }
        # Keep the streamed message's id so LangGraph doesn't re-emit it as new.
        answer = AIMessage(
            content=text,
            id=response.id,
            additional_kwargs={"research_trace": research_trace, "citations": citations},
            response_metadata=response.response_metadata,
            usage_metadata=response.usage_metadata,
        )
        return {
            "messages": [answer],
            **completed,
            "synthesis_ok": synthesis_ok,
            "creator_weights": citation_weights(response.content, sources) if synthesis_ok else [],
            "answer_sources": cited_sources(response.content, sources) if synthesis_ok else [],
            "cited_answer": inline_citations(response.content, sources) if synthesis_ok else "",
        }

    graph = StateGraph(AgentState)
    graph.add_node("classify_womens_health", metered(classify_womens_health, reset=True))
    graph.add_node("trusted_search", metered(trusted_search))
    graph.add_node("womens_health_search", metered(womens_health_search))
    graph.add_node("unrestricted_grok_search", metered(unrestricted_grok_search))
    graph.add_node("rag_retrieve_base", metered(rag_retrieve_base))
    graph.add_node("rag_retrieve_enrich", metered(rag_retrieve_enrich))
    graph.add_node("rag_merge", metered(rag_merge))
    graph.add_node("sufficiency_gate", metered(sufficiency_gate))
    graph.add_node("claude_synthesize", metered(claude_synthesize))

    graph.add_edge(START, "classify_womens_health")
    graph.add_conditional_edges(
        "classify_womens_health",
        route_from_classifier,
        [
            "claude_synthesize",
            "trusted_search",
            "womens_health_search",
            "rag_retrieve_base",
            "rag_retrieve_enrich",
        ],
    )

    graph.add_edge(["rag_retrieve_base", "rag_retrieve_enrich"], "rag_merge")

    graph.add_edge(
        ["trusted_search", "womens_health_search", "rag_merge"],
        "sufficiency_gate",
    )

    graph.add_conditional_edges(
        "sufficiency_gate",
        route_from_gate,
        {
            "unrestricted_grok_search": "unrestricted_grok_search",
            "claude_synthesize": "claude_synthesize",
        },
    )
    graph.add_edge("unrestricted_grok_search", "claude_synthesize")
    graph.add_edge("claude_synthesize", END)

    return graph.compile(checkpointer=checkpointer)
