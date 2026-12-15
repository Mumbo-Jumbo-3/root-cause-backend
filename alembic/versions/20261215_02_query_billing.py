"""Track query costs and accrue earnings only on funded paid usage."""

from alembic import op

revision = "20261215_02"
down_revision = "20261215_01"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE creator_accounts (
            x_user_id text PRIMARY KEY,
            latest_handle text NOT NULL,
            claimable_balance_micro_usd bigint NOT NULL DEFAULT 0 CHECK (claimable_balance_micro_usd >= 0),
            lifetime_earned_micro_usd bigint NOT NULL DEFAULT 0 CHECK (lifetime_earned_micro_usd >= 0),
            lifetime_withdrawn_micro_usd bigint NOT NULL DEFAULT 0 CHECK (lifetime_withdrawn_micro_usd >= 0),
            lifetime_converted_micro_usd bigint NOT NULL DEFAULT 0 CHECK (lifetime_converted_micro_usd >= 0)
        );
        CREATE TABLE query_billing_records (
            id uuid PRIMARY KEY,
            user_id uuid NOT NULL REFERENCES credit_accounts(user_id),
            thread_id text NOT NULL REFERENCES threads(thread_id),
            message_id text NOT NULL,
            pricing_version text NOT NULL,
            multiplier text NOT NULL,
            usage_records jsonb NOT NULL,
            upstream_cost_micro_usd bigint NOT NULL CHECK (upstream_cost_micro_usd >= 0),
            user_charge_micro_usd bigint NOT NULL,
            promo_debit_micro_usd bigint NOT NULL CHECK (promo_debit_micro_usd >= 0),
            paid_debit_micro_usd bigint NOT NULL CHECK (paid_debit_micro_usd >= 0),
            funded_paid_micro_usd bigint NOT NULL CHECK (funded_paid_micro_usd BETWEEN 0 AND paid_debit_micro_usd),
            absorbed_micro_usd bigint NOT NULL CHECK (absorbed_micro_usd >= 0),
            creator_share_micro_usd bigint NOT NULL CHECK (creator_share_micro_usd BETWEEN 0 AND funded_paid_micro_usd / 2),
            remaining_balance_micro_usd bigint NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE(thread_id, message_id),
            CHECK (promo_debit_micro_usd + paid_debit_micro_usd = user_charge_micro_usd)
        );
        CREATE TABLE query_creator_attributions (
            billing_record_id uuid NOT NULL REFERENCES query_billing_records(id),
            x_user_id text NOT NULL REFERENCES creator_accounts(x_user_id),
            weight_chars text NOT NULL,
            share_bps integer NOT NULL CHECK (share_bps BETWEEN 0 AND 10000),
            amount_micro_usd bigint NOT NULL CHECK (amount_micro_usd >= 0),
            PRIMARY KEY (billing_record_id, x_user_id)
        );
        CREATE INDEX ix_attributions_creator ON query_creator_attributions (x_user_id);
        -- One research run per user at a time, across processes. Stale rows expire.
        CREATE TABLE active_runs (
            user_id uuid PRIMARY KEY REFERENCES users(id),
            run_id uuid NOT NULL,
            started_at timestamptz NOT NULL DEFAULT now()
        );
        -- Stripe retries and replays: deduplicate the event and the session independently.
        CREATE TABLE stripe_events (
            event_id text PRIMARY KEY,
            type text NOT NULL,
            received_at timestamptz NOT NULL DEFAULT now()
        );
    """)
    for table in ("query_billing_records", "query_creator_attributions"):
        op.execute(f"""
            CREATE TRIGGER {table}_immutable
                BEFORE UPDATE OR DELETE OR TRUNCATE ON {table}
                FOR EACH STATEMENT EXECUTE FUNCTION credit_ledger_immutable();
        """)


def downgrade() -> None:
    op.drop_table("stripe_events")
    op.drop_table("active_runs")
    op.drop_table("query_creator_attributions")
    op.drop_table("query_billing_records")
    op.drop_table("creator_accounts")
