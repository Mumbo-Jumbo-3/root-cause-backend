import asyncio
import base64
import os
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from solders.keypair import Keypair
from solders.pubkey import Pubkey
from solders.transaction import Transaction
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from health_agent import creators, solana
from health_agent.config import get_settings
from health_agent.server import app
from tests.test_identity import privy  # noqa: F401

X = {"type": "twitter_oauth", "subject": "1200", "username": "Writer", "verified_at": 1700000000}
WALLET = str(Keypair().pubkey())


@pytest.fixture
def client(db_session_factory, monkeypatch):
    monkeypatch.setenv("FRONTEND_URL", "https://web.example")
    return TestClient(app)


def seed(db_session_factory, x_user_id="1200", handle="Writer", claimable=0, earned=None, paid_queries=0,
         share=1):
    with db_session_factory.begin() as session:
        session.execute(text("""
            INSERT INTO creator_accounts (x_user_id, latest_handle, claimable_balance_micro_usd,
                                          lifetime_earned_micro_usd)
            VALUES (:x, :h, :c, :e)
        """), {"x": x_user_id, "h": handle, "c": claimable, "e": claimable if earned is None else earned})
        if not paid_queries:
            return
        user = session.execute(text(
            "INSERT INTO users (id) VALUES (gen_random_uuid()) RETURNING id")).scalar()
        session.execute(text("INSERT INTO credit_accounts (user_id) VALUES (:u)"), {"u": user})
        session.execute(text("INSERT INTO threads (thread_id, user_id, title) VALUES (:t, :u, 'q')"),
                        {"t": str(user), "u": user})
        for n in range(paid_queries + 1):
            record = uuid4()
            session.execute(text("""
                INSERT INTO query_billing_records
                    (id, user_id, thread_id, message_id, pricing_version, multiplier, usage_records,
                     upstream_cost_micro_usd, user_charge_micro_usd, promo_debit_micro_usd,
                     paid_debit_micro_usd, funded_paid_micro_usd, absorbed_micro_usd,
                     creator_share_micro_usd, remaining_balance_micro_usd)
                VALUES (:id, :u, :t, :m, 'v1', '3', '[]', 1, 2, 0, 2, 2, 0, 1, 0)
            """), {"id": record, "u": user, "t": str(user), "m": str(record)})
            # The last attribution is a promo-only citation that earned nothing.
            amount = 0 if n == paid_queries else share
            session.execute(text("""
                INSERT INTO query_creator_attributions VALUES (:id, :x, '5', 10000, :amount)
            """), {"id": record, "x": x_user_id, "amount": amount})


def test_public_pages_rank_and_find_creators_without_private_data(client, db_session_factory):
    seed(db_session_factory, claimable=2_500_000, earned=3_000_000, paid_queries=2)
    seed(db_session_factory, "1300", "second", 1_000_000)
    seed(db_session_factory, "1400", "tied", 1_000_000)
    seed(db_session_factory, "1500", "promo_only", 0)
    first = client.get("/v1/creators?limit=2").json()
    assert first["items"] == [
        {"handle": "Writer", "lifetime_earned_usd": "3.000000",
         "claimable_balance_usd": "2.500000", "citation_count": 2},
        {"handle": "second", "lifetime_earned_usd": "1.000000",
         "claimable_balance_usd": "1.000000", "citation_count": 0},
    ]
    rest = client.get(f"/v1/creators?limit=2&cursor={first['next_cursor']}").json()
    assert [row["handle"] for row in rest["items"]] == ["tied"] and rest["next_cursor"] is None
    assert client.get("/v1/creators/@writer").json()["handle"] == "Writer"
    assert client.get("/v1/creators/promo_only").json()["lifetime_earned_usd"] == "0.000000"
    assert client.get("/v1/creators/nobody").status_code == 404
    assert "1200" not in client.get("/v1/creators").text


def test_dashboard_needs_a_fresh_verified_x_link(client, privy, db_session_factory):
    assert client.get("/v1/creator/me", headers=privy("reader")).status_code == 403
    me = client.get("/v1/creator/me", headers=privy("creator", [X])).json()
    assert me == {"handle": "Writer", "lifetime_earned_usd": "0.000000", "claimable_balance_usd": "0.000000",
                  "withdrawable_balance_usd": "0.000000", "citation_count": 0, "x_user_id": "1200",
                  "lifetime_withdrawn_usd": "0.000000", "lifetime_converted_usd": "0.000000",
                  "earnings_hold_days": 60}
    seed(db_session_factory, claimable=5)
    assert client.get("/v1/creator/me", headers=privy("creator", [X])).json()["claimable_balance_usd"] == "0.000005"
    # Unlinking X in Privy ends claim authority on the next request.
    stale = privy("creator", [X])
    unlinked = privy("creator")
    assert client.get("/v1/creator/me", headers=unlinked).status_code == 403
    key = {"Idempotency-Key": str(uuid4())}
    assert client.post("/v1/creator/convert", headers={**unlinked, **key},
                       json={"amount_micro_usd": 1}).status_code == 403
    # An identity token issued before the unlink still shows the dashboard until it
    # expires, but moving money re-reads Privy and refuses it.
    assert client.get("/v1/creator/me", headers=stale).status_code == 200
    assert client.post("/v1/creator/convert", headers={**stale, **key},
                       json={"amount_micro_usd": 1}).status_code == 403


def test_conversion_moves_earnings_to_paid_credit_once_per_intent(client, privy, db_session_factory):
    seed(db_session_factory, claimable=3)
    headers = privy("creator", [X])
    key = str(uuid4())
    convert = lambda amount, k=key: client.post(  # noqa: E731
        "/v1/creator/convert", headers={**headers, "Idempotency-Key": k}, json={"amount_micro_usd": amount})
    assert client.post("/v1/creator/convert", headers=headers, json={"amount_micro_usd": 1}).status_code == 422
    assert convert(0).status_code == 422
    first = convert(1).json()
    assert first["kind"] == "credit_conversion" and first["status"] == "confirmed"
    assert first["amount_usd"] == "0.000001" and first["destination_address"] is None
    assert convert(1).json() == first
    assert convert(2).status_code == 409
    assert convert(5, str(uuid4())).status_code == 409
    balance = client.get("/v1/balance", headers=headers).json()
    assert balance["paid_balance_usd"] == "0.000001" and balance["promo_balance_usd"] == "1.000000"
    me = client.get("/v1/creator/me", headers=headers).json()
    assert me["claimable_balance_usd"] == "0.000002" and me["lifetime_converted_usd"] == "0.000001"
    ledger = client.get("/v1/billing/ledger", headers=headers).json()["items"][0]
    assert ledger["kind"] == "credit_conversion" and ledger["paid_delta_usd"] == "0.000001"
    with db_session_factory() as session:
        assert session.execute(text("SELECT idempotency_key FROM credit_ledger_entries "
                                    "WHERE kind = 'credit_conversion'")).scalar() == f"conversion:{first['id']}"
    history = client.get("/v1/creator/payouts", headers=headers).json()
    assert history == {"items": [first], "next_cursor": None}


class FakeRpc:
    """Solana RPC boundary with a controllable chain."""

    def __init__(self, db_session_factory):
        self.db = db_session_factory
        self.sent: list[str] = []
        self.statuses: dict[str, dict] = {}
        self.height = 100
        self.blockhash_error = None
        self.send_error = None
        self.usdc = 100_000_000
        self.sol = 1_000_000_000
        self.accounts: dict[str, dict] = {}
        self.account_error = None

    def latest_blockhash(self):
        if self.blockhash_error:
            raise self.blockhash_error
        return "11111111111111111111111111111111", 150

    def send(self, transaction_b64):
        signature = str(Transaction.from_bytes(base64.b64decode(transaction_b64)).signatures[0])
        with self.db() as session:  # signed bytes are durable before any broadcast
            assert session.execute(text("SELECT signed_transaction FROM creator_payouts "
                                        "WHERE tx_signature = :s"), {"s": signature}).scalar() == transaction_b64
        self.sent.append(transaction_b64)
        if self.send_error:
            raise self.send_error
        return signature

    def status(self, signature):
        return self.statuses.get(signature)

    def block_height(self):
        return self.height

    def account(self, address):
        if self.account_error:
            raise self.account_error
        return self.accounts.get(str(address))

    def token_balance(self, account):
        return self.usdc

    def lamports(self, account):
        return self.sol


@pytest.fixture
def chain(db_session_factory, monkeypatch):
    rpc = FakeRpc(db_session_factory)
    monkeypatch.setattr(solana, "rpc", lambda: rpc)
    monkeypatch.setenv("SOLANA_TREASURY_SECRET", str(Keypair()))
    alerts = []
    monkeypatch.setattr(solana, "alert", lambda message, **detail: alerts.append(message))
    rpc.alerts = alerts
    return rpc


def withdraw(client, headers, amount=10_000_000, destination=WALLET, key=None):
    return client.post("/v1/creator/withdraw", json={"amount_micro_usd": amount, "destination_address": destination},
                       headers={**headers, "Idempotency-Key": key or str(uuid4())})


def creator_state(db_session_factory):
    with db_session_factory() as session:
        return tuple(session.execute(text(
            "SELECT claimable_balance_micro_usd, lifetime_withdrawn_micro_usd FROM creator_accounts")).one())


def test_withdrawal_signs_usdc_with_rent_paid_and_confirms_on_finality(client, privy, db_session_factory, chain):
    seed(db_session_factory, claimable=25_000_000)
    headers = privy("creator", [X])
    assert withdraw(client, headers, amount=9_999_999).status_code == 422
    assert withdraw(client, headers, destination="not-base58!").status_code == 422
    token_account = solana.associated_token_address(Pubkey.from_string(WALLET), Pubkey.from_string(
        "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"))
    assert withdraw(client, headers, destination=str(token_account)).status_code == 422  # off curve
    key = str(uuid4())
    payout = withdraw(client, headers, amount=25_000_000, key=key).json()
    assert payout["status"] == "submitted" and payout["amount_usd"] == "25.000000"
    assert payout["destination_address"] == WALLET and payout["tx_signature"]
    transaction = Transaction.from_bytes(base64.b64decode(chain.sent[0]))
    programs = [str(transaction.message.account_keys[ix.program_id_index])
                for ix in transaction.message.instructions]
    assert programs == [str(solana.ATA_PROGRAM), str(solana.TOKEN_PROGRAM), str(solana.MEMO_PROGRAM)]
    assert transaction.message.instructions[2].data == f"Root Cause creator payout {payout['id']}".encode()
    transfer = transaction.message.instructions[1].data
    assert transfer[0] == 12 and int.from_bytes(transfer[1:9], "little") == 25_000_000 and transfer[9] == 6
    assert creator_state(db_session_factory) == (0, 25_000_000)
    # A retry of the same intent returns the same payout and sends nothing new.
    assert withdraw(client, headers, amount=25_000_000, key=key).json() == payout
    assert len(chain.sent) == 1
    assert withdraw(client, headers).status_code == 409  # nothing left to claim

    chain.statuses[payout["tx_signature"]] = {"confirmationStatus": "confirmed", "err": None}
    assert creators.reconcile_open() == {"submitted": 1}
    chain.statuses[payout["tx_signature"]] = {"confirmationStatus": "finalized", "err": None, "slot": 9}
    assert creators.reconcile_open() == {"confirmed": 1}
    assert creators.reconcile_open() == {}
    row, = client.get("/v1/creator/payouts", headers=headers).json()["items"]
    assert row["status"] == "confirmed" and row["tx_signature"] == payout["tx_signature"]
    assert creator_state(db_session_factory) == (0, 25_000_000)
    with db_session_factory() as session:
        events = session.execute(text("SELECT status FROM creator_payout_events ORDER BY id")).scalars().all()
        assert events == ["pending", "submitted", "confirmed"]
        with pytest.raises(DBAPIError):
            session.execute(text("DELETE FROM creator_payout_events"))


def test_ambiguous_broadcast_is_rebroadcast_then_refunded_only_after_expiry(
    client, privy, db_session_factory, chain,
):
    seed(db_session_factory, claimable=10_000_000)
    headers = privy("creator", [X])
    chain.send_error = httpx.ReadTimeout("no response")
    payout = withdraw(client, headers).json()
    assert payout["status"] == "submitted"
    assert creator_state(db_session_factory) == (0, 10_000_000)
    chain.send_error = None
    assert creators.reconcile_open() == {"submitted": 1}
    assert chain.sent[1] == chain.sent[0]  # the same signed bytes, never a new transfer
    chain.height = 151
    assert creators.reconcile_open() == {"failed": 1}
    assert creator_state(db_session_factory) == (10_000_000, 0)
    assert creators.reconcile_open() == {}
    assert creators.refund(payout["id"], "again") is False  # refunds happen once
    assert creator_state(db_session_factory) == (10_000_000, 0)
    row, = client.get("/v1/creator/payouts", headers=headers).json()["items"]
    assert row["status"] == "failed"


def test_late_landing_after_uncertain_send_is_confirmed_not_refunded(client, privy, db_session_factory, chain):
    seed(db_session_factory, claimable=10_000_000)
    headers = privy("creator", [X])
    chain.send_error = httpx.ConnectError("reset")
    payout = withdraw(client, headers).json()
    chain.height = 500
    chain.statuses[payout["tx_signature"]] = {"confirmationStatus": "finalized", "err": None}
    assert creators.reconcile_open() == {"confirmed": 1}
    assert creator_state(db_session_factory) == (0, 10_000_000)


def test_failure_before_finality_waits_for_the_canonical_outcome(client, privy, db_session_factory, chain):
    seed(db_session_factory, claimable=10_000_000)
    payout = withdraw(client, privy("creator", [X])).json()
    chain.height = 500  # even past expiry, a landed transaction is never refunded early
    chain.statuses[payout["tx_signature"]] = {"confirmationStatus": "confirmed",
                                              "err": {"InstructionError": [1, "Custom"]}}
    assert creators.reconcile_open() == {"submitted": 1}
    assert creator_state(db_session_factory) == (0, 10_000_000)
    chain.statuses[payout["tx_signature"]] = {"confirmationStatus": "finalized", "err": None}
    assert creators.reconcile_open() == {"confirmed": 1}
    assert creator_state(db_session_factory) == (0, 10_000_000)


def test_withdrawals_refuse_destinations_nobody_can_spend_from(
    client, privy, db_session_factory, chain,
):
    seed(db_session_factory, claimable=10_000_000)
    headers = privy("creator", [X])
    treasury = str(Keypair.from_base58_string(os.environ["SOLANA_TREASURY_SECRET"]).pubkey())
    mint = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
    chain.accounts = {
        mint: {"owner": str(solana.TOKEN_PROGRAM), "executable": False},
        str(solana.TOKEN_PROGRAM): {"owner": "BPFLoader2111111111111111111111111111111111", "executable": True},
        str(solana.SYSTEM_PROGRAM): {"owner": "NativeLoader1111111111111111111111111111111", "executable": True},
        WALLET: {"owner": str(solana.SYSTEM_PROGRAM), "executable": False},
    }
    for destination in (treasury, mint, str(solana.TOKEN_PROGRAM), str(solana.SYSTEM_PROGRAM)):
        assert withdraw(client, headers, destination=destination).status_code == 422, destination
    chain.account_error = httpx.ConnectError("rpc down")
    assert withdraw(client, headers).status_code == 503
    assert creator_state(db_session_factory) == (10_000_000, 0) and chain.sent == []
    chain.account_error = None
    assert withdraw(client, headers).json()["status"] == "submitted"  # an existing wallet is fine


def test_chain_failure_and_unprepared_transfers_refund_deterministically(client, privy, db_session_factory, chain):
    seed(db_session_factory, claimable=20_000_000)
    headers = privy("creator", [X])
    payout = withdraw(client, headers).json()
    chain.statuses[payout["tx_signature"]] = {"confirmationStatus": "finalized",
                                              "err": {"InstructionError": [1, "Custom"]}}
    assert creators.reconcile_open() == {"failed": 1}
    assert creator_state(db_session_factory) == (20_000_000, 0)

    chain.blockhash_error = httpx.ConnectError("rpc down")
    key = str(uuid4())
    failed = withdraw(client, headers, key=key).json()
    assert failed["status"] == "failed" and failed["tx_signature"] is None
    assert withdraw(client, headers, key=key).json() == failed  # same intent, same outcome
    assert creator_state(db_session_factory) == (20_000_000, 0)
    chain.blockhash_error = None
    assert withdraw(client, headers).json()["status"] == "submitted"


def test_recent_earnings_wait_out_the_hold_before_usdc(client, privy, db_session_factory, chain, monkeypatch):
    seed(db_session_factory, claimable=25_000_000, paid_queries=1, share=20_000_000)
    headers = privy("creator", [X])
    me = client.get("/v1/creator/me", headers=headers).json()
    assert (me["claimable_balance_usd"], me["withdrawable_balance_usd"]) == ("25.000000", "5.000000")
    refused = withdraw(client, headers)
    assert refused.status_code == 409 and "60 days" in refused.json()["detail"]
    assert creator_state(db_session_factory) == (25_000_000, 0) and chain.sent == []

    monkeypatch.setenv("CREATOR_EARNINGS_HOLD_DAYS", "0")  # as if the hold has passed
    assert client.get("/v1/creator/me", headers=headers).json()["withdrawable_balance_usd"] == "25.000000"
    assert withdraw(client, headers, amount=25_000_000).json()["status"] == "submitted"
    assert creator_state(db_session_factory) == (0, 25_000_000)


def held_conversion(client, privy, db_session_factory):
    """$10 matured and $5 held, then $5 converted to credit."""
    seed(db_session_factory, claimable=15_000_000, paid_queries=1, share=5_000_000)
    headers = privy("creator", [X])
    assert client.post("/v1/creator/convert", json={"amount_micro_usd": 5_000_000},
                       headers={**headers, "Idempotency-Key": str(uuid4())}).status_code == 200
    return headers


def test_conversion_spends_held_earnings_before_matured_ones(client, privy, db_session_factory, chain):
    headers = held_conversion(client, privy, db_session_factory)
    assert client.get("/v1/creator/me", headers=headers).json()["withdrawable_balance_usd"] == "10.000000"
    assert withdraw(client, headers, amount=10_000_000).json()["status"] == "submitted"
    assert creator_state(db_session_factory) == (0, 10_000_000)


def test_conversion_before_an_earning_does_not_release_it(client, privy, db_session_factory, chain):
    headers = held_conversion(client, privy, db_session_factory)
    with db_session_factory.begin() as session:  # as if the conversion came before the earning
        session.execute(text("UPDATE creator_payouts SET created_at = now() - interval '1 day'"))
    assert client.get("/v1/creator/me", headers=headers).json()["withdrawable_balance_usd"] == "5.000000"
    assert withdraw(client, headers, amount=10_000_000).status_code == 409
    assert creator_state(db_session_factory) == (10_000_000, 0) and chain.sent == []


def test_withdrawals_wait_for_a_treasury(client, privy, db_session_factory, monkeypatch):
    seed(db_session_factory, claimable=10_000_000)
    monkeypatch.delenv("SOLANA_TREASURY_SECRET", raising=False)
    assert withdraw(client, privy("creator", [X])).status_code == 503
    assert creator_state(db_session_factory) == (10_000_000, 0)


@pytest.mark.asyncio
async def test_concurrent_claims_never_overdraw(privy, db_session_factory, chain, monkeypatch):
    monkeypatch.setenv("FRONTEND_URL", "https://web.example")
    seed(db_session_factory, claimable=15_000_000)
    headers = privy("creator", [X])
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as http:
        responses = await asyncio.gather(*[
            http.post("/v1/creator/withdraw" if n % 2 else "/v1/creator/convert",
                      json={"amount_micro_usd": 10_000_000, "destination_address": WALLET}
                      if n % 2 else {"amount_micro_usd": 10_000_000},
                      headers={**headers, "Idempotency-Key": str(uuid4())})
            for n in range(6)
        ])
    assert sorted(r.status_code for r in responses) == [200, 409, 409, 409, 409, 409]
    assert sum(creator_state(db_session_factory)) + sum(
        int(r.json()["amount_usd"].replace(".", "")) for r in responses
        if r.status_code == 200 and r.json()["kind"] == "credit_conversion") == 15_000_000
    with db_session_factory() as session:
        assert session.execute(text("SELECT claimable_balance_micro_usd FROM creator_accounts")).scalar() == 5_000_000


def test_reserve_checks_alert_on_thin_usdc_or_sol(client, privy, db_session_factory, chain):
    seed(db_session_factory, claimable=30_000_000)
    chain.usdc = 36_000_000
    report = creators.check_reserves()
    assert report["usdc_ok"] and report["sol_ok"] and chain.alerts == []
    payout = withdraw(client, privy("creator", [X])).json()  # in flight counts as liability
    assert payout["status"] == "submitted"
    chain.usdc, chain.sol = 35_999_999, 499_999_999
    report = creators.check_reserves()
    assert report["liability_micro_usd"] == 30_000_000 and report["usdc_top_up_micro_usd"] == 1
    owner = solana.treasury(get_settings()).pubkey()
    assert chain.alerts[-2:] == [f"USDC reserve below buffer. Send at least $0.01 USDC on Solana to {owner}",
                                 "SOL for fees and rent is low"]
    chain.usdc = 0  # the amount restores the buffer, rounded up to the cent
    assert creators.check_reserves()["usdc_top_up_micro_usd"] == 36_000_000
    assert chain.alerts[-2].startswith("USDC reserve below buffer. Send at least $36.00 USDC")


def test_treasury_balance_is_zero_only_when_its_token_account_is_missing(monkeypatch):
    client = solana.SolanaRpc("https://rpc.example")
    errors = iter([{"code": solana.INVALID_PARAMS, "message": "could not find account"},
                   {"code": -32005, "message": "Node is behind"}])

    def call(method, params):
        raise solana.RpcError(next(errors))

    monkeypatch.setattr(client, "call", call)
    assert client.token_balance(Pubkey.default()) == 0
    with pytest.raises(solana.RpcError):
        client.token_balance(Pubkey.default())  # never reported as an empty treasury


def test_treasury_alert_logs_a_webhook_that_rejects_it(monkeypatch, caplog):
    monkeypatch.setenv("TREASURY_ALERT_WEBHOOK_URL", "https://hooks.example/alert")
    request = httpx.Request("POST", "https://hooks.example/alert")
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: httpx.Response(404, request=request))
    solana.alert("USDC reserve below buffer")
    assert "Treasury alert webhook failed" in caplog.text
