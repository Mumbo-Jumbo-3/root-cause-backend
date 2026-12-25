"""index archive authors in the resource chunk search vector

Most archive text never names its author, so a keyword query naming one matched almost
none of their work. The column is generated, so re-adding it recomputes every row:
no re-ingest is needed.

Revision ID: 20261224_01
Revises: 20261217_01
Create Date: 2026-12-24 00:00:00
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "20261224_01"
down_revision = "20261217_01"
branch_labels = None
depends_on = None


TITLE_AND_AUTHOR_SQL = (
    "setweight(to_tsvector('english', coalesce(title, '') || ' ' || coalesce(author, '')), 'A') || "
    "setweight(to_tsvector('english', coalesce(header_path, '')), 'B') || "
    "setweight(to_tsvector('english', coalesce(content, '')), 'C')"
)
TITLE_ONLY_SQL = (
    "setweight(to_tsvector('english', coalesce(title, '')), 'A') || "
    "setweight(to_tsvector('english', coalesce(header_path, '')), 'B') || "
    "setweight(to_tsvector('english', coalesce(content, '')), 'C')"
)


def _replace_search_vector(expression: str) -> None:
    # Re-adding rather than SET EXPRESSION, which needs Postgres 17.
    op.drop_index("ix_agent_resource_chunks_search_vector", table_name="agent_resource_chunks")
    op.drop_column("agent_resource_chunks", "search_vector")
    op.add_column(
        "agent_resource_chunks",
        sa.Column(
            "search_vector",
            postgresql.TSVECTOR(),
            sa.Computed(expression, persisted=True),
            nullable=False,
        ),
    )
    op.create_index(
        "ix_agent_resource_chunks_search_vector",
        "agent_resource_chunks",
        ["search_vector"],
        postgresql_using="gin",
    )


def upgrade() -> None:
    _replace_search_vector(TITLE_AND_AUTHOR_SQL)


def downgrade() -> None:
    _replace_search_vector(TITLE_ONLY_SQL)
