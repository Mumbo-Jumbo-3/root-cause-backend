import operator
from typing import Annotated

from langchain_core.documents import Document
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from health_agent.trace import merge_trace


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    # The latest message, rewritten to stand alone when it is a follow-up; what research uses.
    question: str
    is_womens_health: bool
    # Tracked creator handles explicitly named by the user (e.g. "What does Grimhood say...").
    target_handles: list[str]
    # Set on every run's input: agent runs always research, so the classifier can't route
    # them to an uncited conversational reply.
    research_only: bool
    route: str
    trusted_search_findings: list[dict[str, object]]
    trusted_search_response: str
    trusted_refined_queries: list[str]
    trusted_search_status: str
    womens_health_search_findings: list[dict[str, object]]
    womens_health_search_response: str
    womens_health_search_status: str
    unrestricted_search_findings: list[dict[str, object]]
    unrestricted_search_response: str
    unrestricted_search_status: str
    base_rag_docs: list[Document]
    base_rag_status: str
    enrich_rag_docs: list[Document]
    enrich_rag_status: str
    merged_rag_docs: list[Document]
    rag_status: str
    rag_context: str
    sufficient: bool
    gate_reason: str
    run_started_at: float
    trace: Annotated[list[dict], merge_trace]
    synthesis_ok: bool
    creator_weights: list[dict]
    answer_sources: list[dict]
    cited_answer: str
    usage_records: Annotated[list[dict], operator.add]
    # Internal per-node timings and status (metering.metered); never part of the public trace.
    node_telemetry: Annotated[list[dict], operator.add]
