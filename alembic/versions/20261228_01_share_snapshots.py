"""pin each share link to the checkpoint it was shared at

A share used to read the thread's latest state, so every later turn became public.
Each existing link is pinned to the last checkpoint at or before its created_at, so it
shows what its owner shared and nothing asked since.

Revision ID: 20261228_01
Revises: 20261224_01
Create Date: 2026-12-28 12:00:00
"""

import sqlalchemy as sa

from alembic import op


revision = "20261228_01"
down_revision = "20261224_01"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("shared_conversations", sa.Column("checkpoint_id", sa.Text(), nullable=True))
    # The LangGraph checkpointer creates its tables at startup, so a fresh database has none.
    op.execute("""
        DO $$
        BEGIN
            IF to_regclass('checkpoints') IS NOT NULL THEN
                UPDATE shared_conversations s
                   SET checkpoint_id = (
                       SELECT c.checkpoint_id FROM checkpoints c
                        WHERE c.thread_id = s.thread_id AND c.checkpoint_ns = ''
                          AND (c.checkpoint->>'ts')::timestamptz <= s.created_at
                        ORDER BY (c.checkpoint->>'ts')::timestamptz DESC
                        LIMIT 1);
            END IF;
        END $$
    """)
    # A link with nothing before it showed no conversation when it was made.
    op.execute("DELETE FROM shared_conversations WHERE checkpoint_id IS NULL")
    op.alter_column("shared_conversations", "checkpoint_id", nullable=False)


def downgrade() -> None:
    op.drop_column("shared_conversations", "checkpoint_id")
