import json
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
import pytest_asyncio
from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy import text

from health_agent.auth import Principal, require_ask, require_balance, require_privy
from health_agent.db.models import CreditAccount, User
from health_agent.server import app

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
def customer(db_session_factory, monkeypatch):
    user_id = uuid4()
    with db_session_factory.begin() as session:
        session.add(User(id=user_id, privy_did=f"did:privy:{user_id}"))
        session.flush()
        session.add(CreditAccount(user_id=user_id, promo_balance_micro_usd=100_000,
                                  paid_balance_micro_usd=150_001))
    for dependency in (require_privy, require_balance, require_ask):
        monkeypatch.setitem(app.dependency_overrides, dependency, lambda: Principal(user_id))
    monkeypatch.setenv("FRONTEND_URL", "https://app.example/")
    return user_id


class Graph:
    """LangGraph stream and durable checkpoint boundary."""
    def __init__(self):
        self.threads = {}
        self.input_tokens = 120_000  # $0.12 Haiku input, $0.36 retail
        self.research_only = []

    async def astream(self, payload, config, stream_mode):
        self.research_only.append(payload["research_only"])
        key = config["configurable"]["thread_id"]
        history = self.threads.get(key, {}).get("messages", [])
        question, = payload["messages"]
        answer = AIMessage(content="Zinc.", id=str(uuid4()), additional_kwargs={
            "research_trace": [{"phase": "synthesize"}],
            "citations": [{"document_index": 0}],
        })
        self.threads[key] = {
            "messages": [*history, question, answer],
            "usage_records": [{"provider": "anthropic", "model": "claude-haiku-4-5-20251001",
                               "usage": {"input_tokens": self.input_tokens, "output_tokens": 0}}],
            "answer_sources": [{"title": "Zinc guide", "quotes": ["Zinc helps."]}],
            "cited_answer": "Zinc. (Zinc guide)",
            "creator_weights": [{"x_user_id": "17", "handle": "writer", "weight_chars": "5/2"}],
            "synthesis_ok": True,
        }
        yield "messages", (answer, {"langgraph_node": "claude_synthesize"})

    async def aget_state(self, config):
        # One checkpoint per thread: a share pins it, and reading it back gives the same state.
        configurable = {"checkpoint_id": "latest", **config["configurable"]}
        return SimpleNamespace(values=self.threads[configurable["thread_id"]],
                               config={"configurable": configurable}, next=())


@pytest_asyncio.fixture

async def client(customer, monkeypatch):
    monkeypatch.setattr(app.state, "graph", Graph(), raising=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="https://api.example") as http:
        yield http


async def test_settle_partial_funding_and_cap_debt(client, db_session_factory, customer):
    response = await client.post("/v1/ask", json={"question": "Zinc?"})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result == {
        "answer": "Zinc. (Zinc guide)", "conversation_id": result["conversation_id"],
        "citations": [{"title": "Zinc guide", "quotes": ["Zinc helps."]}],
        "usage": {"cost_usd": "0.300001", "creator_share_usd": "0.075000",
                  "remaining_balance_usd": "-0.050000"},
    }
    with db_session_factory() as session:
        assert session.execute(text("""
            SELECT promo_debit_micro_usd, paid_debit_micro_usd, funded_paid_micro_usd,
                   absorbed_micro_usd, upstream_cost_micro_usd, user_charge_micro_usd,
                   usage_records->0->'usage'->>'input_tokens', weight_chars, share_bps,
                   amount_micro_usd, claimable_balance_micro_usd, lifetime_earned_micro_usd,
                   promo_delta_micro_usd, paid_delta_micro_usd
              FROM query_billing_records b
              JOIN query_creator_attributions a ON b.id = a.billing_record_id
              JOIN creator_accounts USING (x_user_id)
              JOIN credit_ledger_entries l ON l.idempotency_key = 'query:' || b.id
             WHERE b.user_id = :user_id
        """), {"user_id": customer}).one() == (
            100_000, 200_001, 150_001, 59_999, 120_000, 300_001, "120000",
            "5/2", 10_000, 75_000, 75_000, 75_000, -100_000, -200_001,
        )


async def test_promo_only_run_pays_and_creates_no_creators(client, db_session_factory, customer):
    with db_session_factory.begin() as session:
        account = session.get(CreditAccount, customer)
        account.promo_balance_micro_usd, account.paid_balance_micro_usd = 1_000_000, 0
    response = await client.post("/v1/ask", json={"question": "Zinc?"})
    assert response.status_code == 200, response.text
    assert response.json()["usage"]["creator_share_usd"] == "0.000000"
    with db_session_factory() as session:
        assert session.execute(text(
            "SELECT (SELECT count(*) FROM creator_accounts),"
            " (SELECT count(*) FROM query_creator_attributions)")).one() == (0, 0)
    assert (await client.get("/v1/creators/writer")).status_code == 404


async def test_gate_before_any_research_or_stream_and_protect_other_threads(client, customer, db_session_factory):
    with db_session_factory.begin() as session:
        session.get(CreditAccount, customer).paid_balance_micro_usd = 149_999
    balance = await client.get("/v1/balance")
    assert balance.json() == {
        "promo_balance_usd": "0.100000", "paid_balance_usd": "0.149999",
        "total_balance_usd": "0.249999", "billing_url": "https://app.example/billing",
    }
    thread = (await client.post("/threads", json={})).json()["thread_id"]
    for path, payload in [
        ("/v1/ask", {"question": "Zinc?"}),
        ("/runs/stream", {"thread_id": thread, "input": {
            "messages": [{"type": "human", "content": "Zinc?"}]}}),
        # A refused first message leaves no empty thread behind.
        ("/runs/stream", {"thread_id": str(uuid4()), "input": {
            "messages": [{"type": "human", "content": "Zinc?"}]}}),
    ]:
        response = await client.post(path, json=payload)
        assert response.status_code == 402
        assert response.json() == {"detail": {
            "code": "insufficient_credits", "minimum_balance_usd": "0.250000",
            "total_balance_usd": "0.249999", "billing_url": "https://app.example/billing",
        }}
    assert app.state.graph.threads == {}
    assert len((await client.post("/threads/search")).json()) == 1


async def test_stream_creates_the_thread_it_names_but_never_takes_anothers(
    client, customer, db_session_factory, monkeypatch,
):
    thread = str(uuid4())
    body = {"thread_id": thread, "input": {"messages": [{"type": "human", "content": "Zinc?"}]}}
    assert (await client.post("/runs/stream", json=body)).status_code == 200
    listed = (await client.post("/threads/search")).json()
    assert [(t["thread_id"], t["metadata"]["title"]) for t in listed] == [(thread, "Zinc?")]

    stranger = uuid4()
    with db_session_factory.begin() as session:
        session.add(User(id=stranger, privy_did=f"did:privy:{stranger}"))
        session.flush()
        session.add(CreditAccount(user_id=stranger, promo_balance_micro_usd=1_000_000,
                                  paid_balance_micro_usd=0))
    monkeypatch.setitem(app.dependency_overrides, require_privy, lambda: Principal(stranger))
    assert (await client.post("/runs/stream", json=body)).status_code == 404
    # REST and MCP never invent a conversation from an unknown id.
    monkeypatch.setitem(app.dependency_overrides, require_ask, lambda: Principal(stranger))
    response = await client.post("/v1/ask", json={"question": "Zinc?", "conversation_id": str(uuid4())})
    assert response.status_code == 404


async def test_stream_and_rest_resume_share_one_charge_per_answer_and_keep_usage_private(
    client, customer, db_session_factory,
):
    with db_session_factory.begin() as session:
        session.get(CreditAccount, customer).promo_balance_micro_usd = 500_000
    thread = (await client.post("/threads", json={})).json()["thread_id"]
    response = await client.post("/runs/stream", json={
        "thread_id": thread,
        "input": {"messages": [{"type": "human", "content": "Zinc?", "id": "untrusted"}]},
    })
    assert response.status_code == 200, response.text
    events = [e.splitlines() for e in response.text.strip().split("\r\n\r\n")]
    assert [e[0] for e in events] == ["event: token", "event: values", "event: done"]
    first = json.loads(events[1][1].removeprefix("data: "))["messages"]
    assert first[0]["id"] != "untrusted"
    assert first[1]["usage"] == {"cost_usd": "0.360000", "creator_share_usd": "0.000000",
                                 "remaining_balance_usd": "0.290001"}
    assert first[1]["citations"] == [{"document_index": 0}]
    response = await client.post("/v1/ask", json={
        "question": "Why?", "conversation_id": thread, "include_trace": True,
    })
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["trace"] == first[1]["research_trace"]
    assert result["usage"]["creator_share_usd"] == "0.075000"
    private = (await client.get(f"/threads/{thread}/state")).json()["values"]["messages"]
    assert private[:2] == first
    assert private[3]["usage"] == result["usage"]
    share = (await client.post(f"/threads/{thread}/share")).json()["share_id"]
    public = (await client.get(f"/share/{share}/state")).json()["values"]["messages"]
    assert public == [{k: v for k, v in msg.items() if k != "usage"} for msg in private]
    # Web chat may route small talk to a quick reply; agent calls are always researched.
    assert app.state.graph.research_only == [False, True]


class FailingGraph(Graph):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    async def astream(self, payload, config, stream_mode):
        async for item in super().astream(payload, config, stream_mode):
            yield item
        if self.mode == "raise":
            raise RuntimeError("provider outage")
        state = self.threads[config["configurable"]["thread_id"]]
        state.update(synthesis_ok=False, creator_weights=[], answer_sources=[])


def balances(db_session_factory, user_id):
    with db_session_factory() as session:
        account = session.get(CreditAccount, user_id)
        ledger = session.execute(text(
            "SELECT count(*) FROM credit_ledger_entries WHERE user_id = :u"), {"u": user_id}).scalar()
        records = session.execute(text("SELECT count(*) FROM query_billing_records")).scalar()
        return account.promo_balance_micro_usd, account.paid_balance_micro_usd, ledger, records


@pytest.mark.parametrize("mode", ["raise", "fallback"])
async def test_failed_or_fallback_runs_cost_nothing_and_release_the_run(
    client, customer, db_session_factory, monkeypatch, mode,
):
    monkeypatch.setattr(app.state, "graph", FailingGraph(mode))
    before = balances(db_session_factory, customer)
    response = await client.post("/v1/ask", json={"question": "Zinc?"})
    assert response.status_code == 502
    assert "not charged" in response.json()["detail"]
    thread = (await client.post("/threads", json={})).json()["thread_id"]
    stream = await client.post("/runs/stream", json={
        "thread_id": thread, "input": {"messages": [{"type": "human", "content": "Zinc?"}]}})
    names = [e.splitlines()[0] for e in stream.text.strip().split("\r\n\r\n")]
    assert names[-1] == ("event: error" if mode == "raise" else "event: done")
    if mode == "fallback":
        messages = json.loads(stream.text.strip().split("\r\n\r\n")[-2].splitlines()[1][6:])["messages"]
        assert "usage" not in messages[-1]
    assert balances(db_session_factory, customer) == before
    monkeypatch.setattr(app.state, "graph", Graph())
    assert (await client.post("/v1/ask", json={"question": "Again?"})).status_code == 200


async def test_one_live_run_per_user_and_stale_slots_expire(client, customer, db_session_factory, monkeypatch):
    import asyncio

    release = asyncio.Event()

    class SlowGraph(Graph):
        async def astream(self, payload, config, stream_mode):
            await release.wait()
            async for item in super().astream(payload, config, stream_mode):
                yield item

    with db_session_factory.begin() as session:
        session.get(CreditAccount, customer).promo_balance_micro_usd = 5_000_000
    monkeypatch.setattr(app.state, "graph", SlowGraph())
    first = asyncio.create_task(client.post("/v1/ask", json={"question": "Zinc?"}))
    for _ in range(100):
        with db_session_factory() as session:
            if session.execute(text("SELECT count(*) FROM active_runs")).scalar():
                break
        await asyncio.sleep(0.01)
    second = await client.post("/v1/ask", json={"question": "Copper?"})
    assert second.status_code == 409
    release.set()
    assert (await first).status_code == 200
    with db_session_factory.begin() as session:
        assert session.execute(text("SELECT count(*) FROM active_runs")).scalar() == 0
        # A crashed process leaves its slot behind; it expires after the TTL.
        session.execute(text("INSERT INTO active_runs (user_id, run_id, started_at) "
                             "VALUES (:u, gen_random_uuid(), now() - interval '1 hour')"), {"u": customer})
    assert (await client.post("/v1/ask", json={"question": "Copper?"})).status_code == 200


async def test_funds_are_read_after_the_previous_run_settles(customer, db_session_factory):
    import asyncio

    from fastapi import HTTPException

    from health_agent.runs import Run

    with db_session_factory.begin() as session:
        account = session.get(CreditAccount, customer)
        account.promo_balance_micro_usd, account.paid_balance_micro_usd = 300_000, 0
        session.execute(text("INSERT INTO active_runs (user_id, run_id) VALUES (:u, gen_random_uuid())"),
                        {"u": customer})
    # The previous run is settling its debit and releasing its slot, neither committed yet.
    settling, releasing = db_session_factory(), db_session_factory()
    settling.begin()
    settling.get(CreditAccount, customer, with_for_update=True).promo_balance_micro_usd = 100_000
    settling.flush()
    releasing.begin()
    releasing.execute(text("DELETE FROM active_runs WHERE user_id = :u"), {"u": customer})
    next_run = asyncio.create_task(asyncio.to_thread(Run.prepare, customer, "Zinc?", None))
    await asyncio.sleep(0.2)  # the next question now waits on the slot
    settling.commit()
    releasing.commit()
    settling.close()
    releasing.close()
    with pytest.raises(HTTPException) as refused:
        await next_run
    assert refused.value.status_code == 402


async def test_settlement_is_atomic(client, customer, db_session_factory, monkeypatch):
    from health_agent import billing

    before = balances(db_session_factory, customer)
    monkeypatch.setattr(billing, "allocate_shares", lambda weights, funded: [
        {"x_user_id": "17", "handle": "writer", "weight_chars": 1, "share_bps": 20_000,
         "amount_micro_usd": 1}])
    response = await client.post("/v1/ask", json={"question": "Zinc?"})
    assert response.status_code == 502
    assert balances(db_session_factory, customer) == before
    with db_session_factory() as session:
        assert session.execute(text("SELECT count(*) FROM creator_accounts")).scalar() == 0


async def test_ledger_pages_newest_first(client, customer, db_session_factory):
    from health_agent.db.models import CreditLedgerEntry

    with db_session_factory.begin() as session:
        for n in range(3):
            session.add(CreditLedgerEntry(user_id=customer, kind="stripe_topup",
                                          idempotency_key=f"stripe:cs_{n}",
                                          promo_delta_micro_usd=0, paid_delta_micro_usd=n))
    await client.post("/v1/ask", json={"question": "Zinc?"})
    page = (await client.get("/v1/billing/ledger?limit=2")).json()
    assert [row["kind"] for row in page["items"]] == ["query", "stripe_topup"]
    assert page["items"][0]["paid_delta_usd"] == "-0.200001"
    rest = (await client.get(f"/v1/billing/ledger?limit=2&cursor={page['next_cursor']}")).json()
    assert len(rest["items"]) == 2 and rest["next_cursor"] is None
    ids = {row["id"] for row in page["items"] + rest["items"]}
    assert len(ids) == 4
    assert (await client.get("/v1/billing/ledger?cursor=garbage")).status_code == 422


async def test_checkout_creates_a_priced_session(client, customer, monkeypatch):
    from health_agent import billing

    calls = []
    monkeypatch.setenv("STRIPE_SECRET_KEY", "sk_test_x")
    monkeypatch.setattr(billing, "stripe_request", lambda path, form: (
        calls.append((path, form)) or {"url": "https://checkout.stripe.test/c/1"}))
    response = await client.post("/v1/billing/checkout", json={"pack_usd": 25})
    assert response.json() == {"url": "https://checkout.stripe.test/c/1"}
    path, form = calls[0]
    assert path == "/v1/checkout/sessions"
    assert form["line_items[0][price_data][unit_amount]"] == "2500"
    assert form["client_reference_id"] == form["metadata[user_id]"] == str(customer)
    assert form["success_url"] == "https://app.example/billing?checkout=success"
    assert form["cancel_url"] == "https://app.example/billing?checkout=cancel"
    assert (await client.post("/v1/billing/checkout", json={"pack_usd": 20})).status_code == 422


def signed(event, secret="whsec_test", at=None):
    import hashlib
    import hmac
    import time

    payload = json.dumps(event).encode()
    at = int(time.time()) if at is None else at
    sig = hmac.new(secret.encode(), f"{at}.".encode() + payload, hashlib.sha256).hexdigest()
    return payload, {"stripe-signature": f"t={at},v1={sig}", "content-type": "application/json"}


def paid_session(event_id, user_id, session_id="cs_1", pack=10, amount=None, kind="checkout.session.completed"):
    return {"id": event_id, "type": kind, "data": {"object": {
        "id": session_id, "mode": "payment", "payment_status": "paid", "currency": "usd",
        "amount_total": pack * 100 if amount is None else amount,
        "client_reference_id": str(user_id),
        "metadata": {"user_id": str(user_id), "pack_usd": str(pack)},
    }}}


async def test_stripe_webhook_credits_each_paid_session_once_and_nets_debt(
    client, customer, db_session_factory, monkeypatch,
):
    monkeypatch.setenv("STRIPE_WEBHOOK_SECRET", "whsec_test")
    with db_session_factory.begin() as session:
        session.get(CreditAccount, customer).paid_balance_micro_usd = -50_000

    async def post(event, **kw):
        payload, headers = signed(event, **kw)
        return await client.post("/webhooks/stripe", content=payload, headers=headers)

    assert (await post(paid_session("evt_1", customer), secret="wrong")).status_code == 400
    assert (await post(paid_session("evt_1", customer), at=1)).status_code == 400
    results = [(await post(event)).json()["result"] for event in (
        paid_session("evt_1", customer),
        paid_session("evt_1", customer),
        paid_session("evt_2", customer, kind="checkout.session.async_payment_succeeded"),
        paid_session("evt_3", customer, session_id="cs_2", amount=100),
        paid_session("evt_4", uuid4(), session_id="cs_3"),
        {"id": "evt_5", "type": "invoice.paid", "data": {"object": {}}},
    )]
    assert results == ["credited", "duplicate_event", "duplicate_session", "rejected", "rejected", "ignored"]
    with db_session_factory() as session:
        assert session.get(CreditAccount, customer).paid_balance_micro_usd == 9_950_000
        rows = session.execute(text(
            "SELECT kind, paid_delta_micro_usd FROM credit_ledger_entries "
            "WHERE idempotency_key LIKE 'stripe:%'")).all()
    assert rows == [("stripe_topup", 10_000_000)]
