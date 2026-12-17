"""Creator withdrawals and credit conversions, with an append-only event trail."""

from alembic import op

revision = "20261215_04"
down_revision = "20261215_03"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE creator_payouts (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            x_user_id text NOT NULL REFERENCES creator_accounts(x_user_id),
            user_id uuid NOT NULL REFERENCES users(id),
            kind text NOT NULL CHECK (kind IN ('credit_conversion', 'usdc_solana')),
            amount_micro_usd bigint NOT NULL CHECK (amount_micro_usd > 0),
            destination_address text,
            status text NOT NULL CHECK (status IN ('pending', 'submitted', 'confirmed', 'failed')),
            idempotency_key uuid NOT NULL,
            -- Persisted before broadcast so an uncertain send can be reconciled, never re-signed.
            tx_signature text UNIQUE,
            signed_transaction text,
            last_valid_block_height bigint,
            failure_reason text,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE (x_user_id, idempotency_key),
            CHECK ((kind = 'usdc_solana') = (destination_address IS NOT NULL)),
            CHECK (kind <> 'usdc_solana' OR amount_micro_usd >= 10000000),
            CHECK (kind <> 'credit_conversion' OR status = 'confirmed'),
            CHECK ((tx_signature IS NULL) = (signed_transaction IS NULL))
        );
        CREATE INDEX ix_creator_payouts_history ON creator_payouts (x_user_id, created_at DESC, id DESC);
        CREATE INDEX ix_creator_payouts_open ON creator_payouts (status)
            WHERE status IN ('pending', 'submitted');

        CREATE TABLE creator_payout_events (
            id bigserial PRIMARY KEY,
            payout_id uuid NOT NULL REFERENCES creator_payouts(id),
            status text NOT NULL,
            detail jsonb NOT NULL DEFAULT '{}',
            created_at timestamptz NOT NULL DEFAULT now()
        );
        CREATE INDEX ix_creator_payout_events_payout ON creator_payout_events (payout_id, id);
        CREATE TRIGGER creator_payout_events_immutable
            BEFORE UPDATE OR DELETE OR TRUNCATE ON creator_payout_events
            FOR EACH STATEMENT EXECUTE FUNCTION credit_ledger_immutable();
    """)


def downgrade() -> None:
    op.drop_table("creator_payout_events")
    op.drop_table("creator_payouts")
