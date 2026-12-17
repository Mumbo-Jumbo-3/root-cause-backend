"""add HNSW vector index on resource chunk embeddings

Revision ID: 20261217_01
Revises: 20261216_01
Create Date: 2026-12-17 10:15:00
"""

from alembic import op


revision = "20261217_01"
down_revision = "20261216_01"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_agent_resource_chunks_embedding_hnsw "
        "ON agent_resource_chunks "
        "USING hnsw (embedding vector_cosine_ops) "
        "WITH (m = 16, ef_construction = 64)"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_agent_resource_chunks_embedding_hnsw")
