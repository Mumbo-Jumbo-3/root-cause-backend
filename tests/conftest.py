import os
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest
from alembic.config import Config
from psycopg import sql
from sqlalchemy.engine import make_url

from alembic import command
from health_agent.config import Settings
from health_agent.db import get_engine, get_session_factory
from health_agent.rag.retriever import clear_embedding_cache


@pytest.fixture(autouse=True)
def _reset_embedding_cache():
    clear_embedding_cache()
    yield
    clear_embedding_cache()


@pytest.fixture
def tmp_resources(tmp_path: Path) -> Path:
    resources = tmp_path / "resources"
    resources.mkdir()

    (resources / "nutrition.md").write_text(
        "# Nutrition Guide\n\n"
        "Eating a balanced diet rich in fruits, vegetables, whole grains, "
        "and lean proteins is essential for good health. Aim for at least "
        "5 servings of fruits and vegetables per day.\n\n"
        "## Hydration\n\n"
        "Drink at least 8 glasses of water daily to stay properly hydrated.\n\n"
        "### Electrolytes\n\n"
        "Sodium, potassium, and magnesium are essential electrolytes that "
        "regulate fluid balance and muscle function."
    )

    (resources / "exercise.txt").write_text(
        "Regular physical activity is one of the most important things you can do "
        "for your health. Adults should aim for at least 150 minutes of moderate "
        "aerobic activity per week, along with muscle-strengthening activities "
        "on 2 or more days per week."
    )

    (resources / "peat_thyroid.md").write_text(
        "# Thyroid and Metabolism\n\n"
        "#### Author: Dr. Ray Peat\n\n"
        "The thyroid gland produces hormones that regulate metabolic rate.\n\n"
        "## Effects on BMR\n\n"
        "Thyroid hormones increase basal metabolic rate by stimulating "
        "oxygen consumption in most tissues."
    )

    return resources


@pytest.fixture
def test_settings(tmp_path: Path, tmp_resources: Path) -> Settings:
    return Settings(
        resources_dir=tmp_resources,
        database_url="postgresql://postgres:postgres@localhost:5432/test_health_agent",
        voyage_api_key="test-key",
        chunk_size=200,
        chunk_overlap=50,
    )


DEFAULT_TEST_DATABASE_URL = "postgresql://postgres:postgres@127.0.0.1:5433/postgres"
_START_TEST_DB_CMD = (
    "docker run -d --name pgvector-test-db --restart unless-stopped "
    "-e POSTGRES_PASSWORD=postgres -p 127.0.0.1:5433:5432 "
    "--tmpfs /var/lib/postgresql/data:rw pgvector/pgvector:pg17 "
    "-c fsync=off -c synchronous_commit=off -c full_page_writes=off"
)


@pytest.fixture(scope="session")
def _test_database_admin_url() -> str:
    """Resolve a disposable Postgres admin URL once per session; never uses DATABASE_URL."""
    if url := os.getenv("TEST_DATABASE_URL", "").strip():
        return url
    try:
        with psycopg.connect(DEFAULT_TEST_DATABASE_URL, connect_timeout=1):
            return DEFAULT_TEST_DATABASE_URL
    except psycopg.OperationalError:
        pass
    if os.getenv("REQUIRE_TEST_DB", "").strip().lower() in {"1", "true", "yes"}:
        pytest.fail(
            f"REQUIRE_TEST_DB is set, TEST_DATABASE_URL is unset, and no local test Postgres "
            f"is reachable at {DEFAULT_TEST_DATABASE_URL}."
        )
    pytest.skip(
        f"No local test Postgres at {DEFAULT_TEST_DATABASE_URL} "
        f"(set TEST_DATABASE_URL or start one: {_START_TEST_DB_CMD})"
    )


@pytest.fixture
def isolated_database(_test_database_admin_url: str, monkeypatch):
    """One disposable database per test, including tests with concurrent commits."""
    base = make_url(_test_database_admin_url).set(drivername="postgresql")
    name = "health_test_" + uuid4().hex
    database = sql.Identifier(name)
    with psycopg.connect(base.render_as_string(hide_password=False), autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(database))
        try:
            dsn = base.set(database=name).render_as_string(hide_password=False)
            monkeypatch.setenv("DATABASE_URL", dsn)
            monkeypatch.setenv("DATABASE_URL_UNPOOLED", dsn)
            yield Config("alembic.ini")
        finally:
            get_engine(Settings()).dispose()
            admin.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(database))


@pytest.fixture
def db_session_factory(isolated_database):
    command.upgrade(isolated_database, "head")
    return get_session_factory(Settings())
