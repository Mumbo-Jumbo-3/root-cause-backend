"""Stop storing X identity on users: Privy's identity token is the source of truth.

The unique copies only ever blocked a user whose X id or handle had moved from
another account, so a stale row locked them out of every private route.
"""

from alembic import op

revision = "20261216_01"
down_revision = "20261215_04"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE users DROP COLUMN x_user_id, DROP COLUMN x_handle")


def downgrade() -> None:
    op.execute("ALTER TABLE users ADD COLUMN x_user_id text UNIQUE, ADD COLUMN x_handle text UNIQUE")
