import json
import time
from uuid import UUID, uuid4

import httpx
import jwt
import psycopg
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from fastapi.testclient import TestClient

from alembic import command
from health_agent.config import get_settings
from health_agent.db.models import Thread, User
from health_agent.server import app


def test_migration_preserves_thread_and_public_share_ownership(isolated_database):
    command.upgrade(isolated_database, "20261023_01")
    dsn = get_settings().database_url
    with psycopg.connect(dsn) as db:
        db.execute("INSERT INTO users (clerk_user_id, email) VALUES ('legacy', ' A@Example.com ')")
        db.execute("INSERT INTO threads (thread_id, user_id) VALUES ('history', 'legacy')")
        db.execute("""
            INSERT INTO shared_conversations (share_id, user_id, thread_id, title)
            VALUES ('6760aae9-3acb-49b9-be11-0e8375a81464', 'legacy', 'history', 'Original')
        """)
    command.upgrade(isolated_database, "head")
    with psycopg.connect(dsn) as db:
        user, email, thread, share = db.execute("""
            SELECT users.id, users.email, threads.user_id, shared_conversations.user_id
            FROM users, threads, shared_conversations WHERE legacy_clerk_user_id = 'legacy'
        """).fetchone()
        assert isinstance(user, UUID)
        assert user == thread == share
        assert email == "a@example.com"
    shared = TestClient(app).get("/share/6760aae9-3acb-49b9-be11-0e8375a81464").json()
    assert shared["thread_id"] == "history"
    assert shared["title"] == "Original"
    assert "user_id" not in shared
    for missing in ("not-a-uuid", "00000000-0000-0000-0000-000000000000"):
        assert TestClient(app).get(f"/share/{missing}").status_code == 404
        assert TestClient(app).get(f"/share/{missing}/state").status_code == 404


VERIFIED_AT = ("verified_at", "first_verified_at", "latest_verified_at")


def identity_claim(accounts) -> str:
    """Linked accounts in an identity token: the API's fields, with `lv` for latest verification."""
    lightweight = []
    for account in accounts:
        stamp = account["latest_verified_at"] if "latest_verified_at" in account else account.get("verified_at")
        lightweight.append({**{k: v for k, v in account.items() if k not in VERIFIED_AT}, "lv": stamp})
    return json.dumps(lightweight)


@pytest.fixture
def privy(monkeypatch):
    app_id = uuid4().hex
    key = ec.generate_private_key(ec.SECP256R1())
    pem = key.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo).decode()
    monkeypatch.setenv("PRIVY_APP_ID", app_id)
    monkeypatch.setenv("PRIVY_APP_SECRET", "test")
    # Env vars usually hold the dashboard's PEM on one line with escaped newlines.
    monkeypatch.setenv("PRIVY_VERIFICATION_KEY", pem.replace("\n", "\\n"))
    profiles, lookups = {}, []

    def lookup(url, **kwargs):
        did = url.split("/")[-1]
        lookups.append(did)
        return httpx.Response(200, json=profiles[did], request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", lookup)

    def sign(claims):
        now = int(time.time())
        claims = {"iss": "privy.io", "aud": app_id, "iat": now, "exp": now + 60, "sid": "session", **claims}
        return jwt.encode(claims, key, algorithm="ES256")

    def authenticate(subject, accounts=(), identity=True, **claims):
        did = "did:privy:" + subject
        profiles[did] = {"id": did, "linked_accounts": list(accounts)}
        headers = {"Authorization": "Bearer " + sign({"sub": did, **claims})}
        if identity:
            headers["privy-id-token"] = sign({"sub": did, "linked_accounts": identity_claim(accounts)})
        return headers

    authenticate.sign = sign
    authenticate.lookups = lookups
    return authenticate


def test_verified_email_recovers_history_only_for_its_owner(db_session_factory, privy):
    with db_session_factory.begin() as session:
        owner = User(legacy_clerk_user_id="old", email="person@example.com")
        session.add(owner)
        session.flush()
        session.add(Thread(user_id=owner.id, thread_id="original"))
    client = TestClient(app)
    headers = privy(
        "person", [{"type": "email", "address": "Person@Example.com", "verified_at": 1700000000}]
    )
    response = client.post("/threads/search", headers=headers)
    assert response.status_code == 200
    assert response.json()[0]["thread_id"] == "original"
    assert response.json()[0]["metadata"]["user_id"] == str(owner.id)
    outsider = privy("someoneElse")
    assert client.get("/threads/original", headers=outsider).status_code == 404
    assert client.get("/threads/original/state", headers=outsider).status_code == 404
    assert (
        client.post("/share", headers=outsider, json={"thread_id": "original"}).status_code == 404
    )
    assert client.get("/threads/original", headers=headers).status_code == 200
    assert client.get("/threads/original").status_code == 401
    assert client.get("/featured").status_code == 200
    assert client.post("/internal/users/sync").status_code == 404


def test_concurrent_first_login_grants_exactly_one_starter_credit(db_session_factory, privy):
    from concurrent.futures import ThreadPoolExecutor

    headers = privy("member")

    def login(_):
        return TestClient(app).post("/threads", headers=headers, json={})

    with ThreadPoolExecutor(6) as pool:
        replies = list(pool.map(login, range(6)))
    assert all(reply.status_code == 200 for reply in replies)
    owner = replies[0].json()["metadata"]["user_id"]
    assert {reply.json()["metadata"]["user_id"] for reply in replies} == {owner}
    with psycopg.connect(get_settings().database_url) as db:
        assert db.execute("""
            SELECT user_id, promo_balance_micro_usd, paid_balance_micro_usd FROM credit_accounts
        """).fetchall() == [(UUID(owner), 1_000_000, 0)]
        assert db.execute("""
            SELECT user_id, kind, promo_delta_micro_usd, paid_delta_micro_usd, idempotency_key
            FROM credit_ledger_entries
        """).fetchall() == [(UUID(owner), "starter_grant", 1_000_000, 0, f"starter:{owner}")]
        with pytest.raises(psycopg.errors.RaiseException):
            db.execute("UPDATE credit_ledger_entries SET promo_delta_micro_usd = 0")


def test_x_and_email_moving_between_accounts_never_locks_anyone_out(db_session_factory, privy):
    client = TestClient(app)
    x = {"type": "twitter_oauth", "subject": "98960045670892", "username": "current",
         "latest_verified_at": 1700000000}
    me = lambda headers: client.get("/v1/creator/me", headers=headers)  # noqa: E731
    assert me(privy("first", [x])).json()["handle"] == "current"
    assert me(privy("first", [{**x, "username": "renamed"}])).json()["handle"] == "renamed"
    # Someone else takes the old handle, and the X account later moves to another Privy user.
    assert me(privy("taker", [{**x, "subject": "1300", "username": "current"}])).status_code == 200
    unlinked = privy("first", [{**x, "latest_verified_at": None}])
    assert client.post("/threads/search", headers=unlinked).status_code == 200
    assert me(unlinked).status_code == 403
    assert me(privy("other", [x])).json()["x_user_id"] == "98960045670892"
    # An email stored by no legacy account never blocks a new Privy user either.
    email = {"type": "email", "address": "shared@example.com", "verified_at": 1700000000}
    assert client.post("/threads", headers=privy("a", [email])).status_code == 200
    assert client.post("/threads", headers=privy("b", [email])).status_code == 200


def test_ambiguous_or_already_bound_email_never_merges_accounts(isolated_database, privy):
    command.upgrade(isolated_database, "20261023_01")
    dsn = get_settings().database_url
    with psycopg.connect(dsn) as db:
        db.execute("""
            INSERT INTO users (clerk_user_id, email) VALUES
            ('A', 'same@example.com'), ('B', 'SAME@example.com'), ('C', 'only@example.com')
        """)
        db.execute("INSERT INTO threads (thread_id, user_id) VALUES ('personal', 'C')")
    command.upgrade(isolated_database, "head")
    client = TestClient(app)
    google = {"type": "google_oauth", "email": "only@example.com", "verified_at": 1700000000}
    assert (
        client.post(
            "/threads/search",
            headers=privy("guess", [{**google, "verified_at": None}]),
            json={"email": "only@example.com"},
        ).json()
        == []
    )
    ambiguous = privy("unknown", [{**google, "email": "same@example.com"}])
    assert client.post("/threads/search", headers=ambiguous).status_code == 409
    assert client.get("/threads/personal", headers=privy("right", [google])).status_code == 200
    # A second Privy user with the recovered address gets a fresh account, not 409.
    assert client.get("/threads/personal", headers=privy("late", [google])).status_code == 404
    with psycopg.connect(dsn) as db:
        assert db.execute("SELECT count(*) FROM credit_ledger_entries").fetchone() == (3,)
        with pytest.raises(psycopg.errors.UniqueViolation):
            db.execute("INSERT INTO users (email) VALUES ('only@example.com')")


def test_private_routes_require_valid_privy_access_tokens(db_session_factory, privy):
    client = TestClient(app)
    for claims in (
        {"aud": "another-app"},
        {"exp": 1700000000},
        {"iss": "other"},
        {"sid": None},
        {"linked_accounts": "[]"},
    ):
        assert client.post("/threads", headers=privy("member", **claims)).status_code == 401
    valid = privy("member")["Authorization"]
    prefix, signature = valid.rsplit(".", 1)
    altered = ("A" if signature[0] != "A" else "B") + signature[1:]
    forged = {"Authorization": f"{prefix}.{altered}"}
    assert client.post("/threads", headers=forged).status_code == 401
    with psycopg.connect(get_settings().database_url) as db:
        assert db.execute("SELECT count(*) FROM users").fetchone() == (0,)


def test_identity_token_is_needed_once_and_privy_is_never_called(db_session_factory, privy):
    client = TestClient(app)
    email = [{"type": "email", "address": "new@example.com", "verified_at": 1700000000}]
    bare = privy("member", email, identity=False)
    assert client.post("/threads", headers=bare).status_code == 401
    other = privy("intruder", email)
    assert client.post("/threads", headers={**bare, "privy-id-token": other["privy-id-token"]}).status_code == 401
    as_access = {"Authorization": "Bearer " + privy("member", email)["privy-id-token"]}
    assert client.post("/threads", headers=as_access).status_code == 401
    assert client.post("/threads", headers=privy("member", email)).status_code == 200
    # Once bound, the access token alone is enough.
    assert client.post("/threads/search", headers=bare).status_code == 200
    assert privy.lookups == []


def test_a_non_ec_verification_key_is_a_server_error_not_a_sign_in_failure():
    from types import SimpleNamespace

    from cryptography.hazmat.primitives.asymmetric import rsa
    from fastapi import HTTPException

    from health_agent.auth import _verify

    pem = rsa.generate_private_key(public_exponent=65537, key_size=2048).public_key()
    pem = pem.public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo).decode()
    settings = SimpleNamespace(privy_app_id="app", privy_verification_key=pem)
    with pytest.raises(HTTPException) as error:
        _verify("token", settings, (), "access token")
    assert error.value.status_code == 503
