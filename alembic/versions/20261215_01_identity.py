"""Stable internal ownership for threads and shares."""

from alembic import op

revision = "20261215_01"
down_revision = "20261023_01"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        ALTER TABLE users RENAME COLUMN clerk_user_id TO legacy_clerk_user_id;
        ALTER TABLE users ADD COLUMN id uuid NOT NULL DEFAULT gen_random_uuid(),
            ADD COLUMN privy_did text UNIQUE,
            ADD COLUMN x_user_id text UNIQUE,
            ADD COLUMN x_handle text UNIQUE;
        ALTER TABLE threads DROP CONSTRAINT threads_user_id_fkey;
        ALTER TABLE shared_conversations DROP CONSTRAINT fk_shared_conversations_user_id;
        ALTER TABLE users DROP CONSTRAINT users_pkey;
        ALTER TABLE users ALTER COLUMN legacy_clerk_user_id DROP NOT NULL,
            ADD UNIQUE (legacy_clerk_user_id), ADD PRIMARY KEY (id);

        UPDATE users SET email = NULLIF(lower(btrim(email)), '');
        -- Preserve ambiguous legacy addresses for review without picking an owner.
        ALTER TABLE users ADD COLUMN ambiguous_legacy_email text;
        UPDATE users SET ambiguous_legacy_email = email, email = NULL
            WHERE email IN (SELECT email FROM users GROUP BY email HAVING count(*) > 1);
        ALTER TABLE users ADD UNIQUE (email);
        CREATE INDEX ix_users_ambiguous_legacy_email ON users (ambiguous_legacy_email)
            WHERE ambiguous_legacy_email IS NOT NULL;
    """)
    for table in ("threads", "shared_conversations"):
        op.execute(f"""
            ALTER TABLE {table} ADD COLUMN owner uuid;
            UPDATE {table} SET owner = users.id FROM users
                WHERE {table}.user_id = users.legacy_clerk_user_id;
            ALTER TABLE {table} ALTER COLUMN owner SET NOT NULL, DROP COLUMN user_id;
            ALTER TABLE {table} RENAME COLUMN owner TO user_id;
            ALTER TABLE {table} ADD FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE;
        """)
    op.create_index("ix_threads_user_id_updated_at", "threads", ["user_id", "updated_at"])
    op.create_index("ix_shared_conversations_user_id", "shared_conversations", ["user_id"])

    op.execute("""
        CREATE TABLE credit_accounts (
            user_id uuid PRIMARY KEY REFERENCES users(id),
            promo_balance_micro_usd bigint NOT NULL DEFAULT 0 CHECK (promo_balance_micro_usd >= 0),
            paid_balance_micro_usd bigint NOT NULL DEFAULT 0 CHECK (paid_balance_micro_usd >= -50000)
        );
        CREATE TABLE credit_ledger_entries (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            user_id uuid NOT NULL REFERENCES credit_accounts(user_id),
            kind text NOT NULL,
            promo_delta_micro_usd bigint NOT NULL DEFAULT 0,
            paid_delta_micro_usd bigint NOT NULL DEFAULT 0,
            idempotency_key text NOT NULL UNIQUE,
            created_at timestamptz NOT NULL DEFAULT now()
        );
        CREATE INDEX ix_credit_ledger_entries_user_created ON credit_ledger_entries
            (user_id, created_at, id);

        CREATE FUNCTION credit_ledger_immutable() RETURNS trigger AS $$
        BEGIN
            RAISE EXCEPTION 'Credit ledger is append only';
        END;
        $$ LANGUAGE plpgsql;
        CREATE TRIGGER credit_ledger_immutable
            BEFORE UPDATE OR DELETE OR TRUNCATE ON credit_ledger_entries
            FOR EACH STATEMENT EXECUTE FUNCTION credit_ledger_immutable();
    """)


def downgrade() -> None:
    raise RuntimeError("Privy-only accounts have no Clerk ID. Restore the pre-migration backup.")
