from uuid import uuid4

import httpx
import psycopg
import pytest
import pytest_asyncio
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import START, MessagesState, StateGraph

from alembic import command
from health_agent.auth import Principal, require_privy
from health_agent.config import get_settings
from health_agent.db.models import User
from health_agent.server import app


def chat_graph(checkpointer):
    """A graph that answers every question, saving checkpoints like the real agent."""
    graph = StateGraph(MessagesState)
    graph.add_node("answer", lambda state: {"messages": [AIMessage(f"Re: {state['messages'][-1].content}")]})
    graph.add_edge(START, "answer")
    return graph.compile(checkpointer=checkpointer)


def ask(graph, thread_id: str, question: str):
    return graph.ainvoke({"messages": [HumanMessage(question)]}, {"configurable": {"thread_id": thread_id}})


def test_migration_pins_each_link_where_it_was_shared(isolated_database):
    command.upgrade(isolated_database, "20261224_01")
    dsn = get_settings().database_url
    with PostgresSaver.from_conn_string(dsn) as saver:
        saver.setup()
        graph = chat_graph(saver)
        config = {"configurable": {"thread_id": "history"}}
        graph.invoke({"messages": [HumanMessage("Shared question")]}, config)
        with psycopg.connect(dsn) as db:
            db.execute("INSERT INTO users (id, privy_did) VALUES ('6760aae9-3acb-49b9-be11-0e8375a81400', 'did:privy:x')")
            db.execute("INSERT INTO threads (thread_id, user_id) VALUES ('history', '6760aae9-3acb-49b9-be11-0e8375a81400')")
            db.execute("""
                INSERT INTO shared_conversations (share_id, user_id, thread_id, title, created_at) VALUES
                ('6760aae9-3acb-49b9-be11-0e8375a81464', '6760aae9-3acb-49b9-be11-0e8375a81400', 'history', 'Shared', now()),
                ('6760aae9-3acb-49b9-be11-0e8375a81465', '6760aae9-3acb-49b9-be11-0e8375a81400', 'history', 'Before', now() - interval '1 day')
            """)
        shared_at = graph.get_state(config).config["configurable"]["checkpoint_id"]
        graph.invoke({"messages": [HumanMessage("Private follow-up")]}, config)

    command.upgrade(isolated_database, "head")
    with psycopg.connect(dsn) as db:
        rows = db.execute("SELECT share_id::text, checkpoint_id FROM shared_conversations").fetchall()
    # The link made before the thread had anything in it never showed a conversation.
    assert rows == [("6760aae9-3acb-49b9-be11-0e8375a81464", shared_at)]


@pytest_asyncio.fixture
async def owner(db_session_factory, monkeypatch):
    user_id = uuid4()
    with db_session_factory.begin() as session:
        session.add(User(id=user_id, privy_did=f"did:privy:{user_id}"))
    monkeypatch.setitem(app.dependency_overrides, require_privy, lambda: Principal(user_id))
    monkeypatch.setattr(app.state, "graph", chat_graph(InMemorySaver()), raising=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://api.example") as http:
        http.user_id = user_id
        yield http


async def public_questions(http, share_id):
    """The questions anyone with the link sees, or None once it is revoked."""
    response = await http.get(f"/share/{share_id}/state")
    if response.status_code == 404:
        return None
    return [m["content"] for m in response.json()["values"]["messages"] if m["type"] == "human"]


@pytest.mark.asyncio
async def test_link_is_frozen_until_updated_and_dies_when_unshared(owner, db_session_factory, monkeypatch):
    graph = app.state.graph
    thread = (await owner.post("/threads", json={})).json()["thread_id"]
    assert (await owner.get(f"/threads/{thread}/share")).status_code == 404
    assert (await owner.post(f"/threads/{thread}/share")).status_code == 409  # nothing asked yet

    await ask(graph, thread, "Is zinc safe?")
    created = await owner.post(f"/threads/{thread}/share")
    share_id = created.json()["share_id"]
    assert created.json() == {"share_id": share_id, "new_questions": 0}
    assert (await owner.get(f"/share/{share_id}")).json()["title"] == "Is zinc safe?"

    await ask(graph, thread, "My own labs say...")
    assert await public_questions(owner, share_id) == ["Is zinc safe?"]
    assert (await owner.get(f"/threads/{thread}/share")).json() == {"share_id": share_id, "new_questions": 1}

    # Update moves the same link up to now.
    assert (await owner.post(f"/threads/{thread}/share")).json()["share_id"] == share_id
    assert await public_questions(owner, share_id) == ["Is zinc safe?", "My own labs say..."]

    # Another user can neither read nor change the owner's link.
    stranger = uuid4()
    with db_session_factory.begin() as session:
        session.add(User(id=stranger, privy_did=f"did:privy:{stranger}"))
    monkeypatch.setitem(app.dependency_overrides, require_privy, lambda: Principal(stranger))
    for method in ("GET", "POST", "DELETE"):
        assert (await owner.request(method, f"/threads/{thread}/share")).status_code == 404
    assert await public_questions(owner, share_id) is not None
    monkeypatch.setitem(app.dependency_overrides, require_privy, lambda: Principal(owner.user_id))

    assert (await owner.delete(f"/threads/{thread}/share")).status_code == 204
    assert await public_questions(owner, share_id) is None
    assert (await owner.get(f"/share/{share_id}")).status_code == 404
    assert (await owner.get(f"/threads/{thread}/share")).status_code == 404
    # Sharing again makes a new link; the revoked one stays dead.
    assert (await owner.post(f"/threads/{thread}/share")).json()["share_id"] != share_id
