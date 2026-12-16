"""Personal API keys and OAuth grants for remote agents."""

from alembic import op

revision = "20261215_03"
down_revision = "20261215_02"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE api_keys (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            user_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            label text NOT NULL,
            prefix text NOT NULL,
            key_hash bytea NOT NULL UNIQUE,
            created_at timestamptz NOT NULL DEFAULT now(),
            last_used_at timestamptz,
            revoked_at timestamptz
        );
        CREATE INDEX ix_api_keys_owner ON api_keys(user_id, created_at);

        CREATE TABLE oauth_clients (
            client_id text PRIMARY KEY,
            client_name text NOT NULL,
            redirect_uris text[] NOT NULL,
            scopes text[] NOT NULL,
            allow_refresh boolean NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now()
        );
        CREATE TABLE oauth_requests (
            request_hash bytea PRIMARY KEY,
            client_id text NOT NULL REFERENCES oauth_clients,
            redirect_uri text NOT NULL,
            state text,
            challenge text NOT NULL,
            scopes text[] NOT NULL,
            resource text NOT NULL,
            expires_at timestamptz NOT NULL DEFAULT (now() + interval '10 minutes')
        );
        CREATE INDEX ix_oauth_requests_expiry ON oauth_requests(expires_at);

        CREATE TABLE oauth_grants (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            user_id uuid NOT NULL REFERENCES users ON DELETE CASCADE,
            client_id text NOT NULL REFERENCES oauth_clients,
            scopes text[] NOT NULL,
            resource text NOT NULL,
            redirect_uri text NOT NULL,
            challenge text NOT NULL,
            code_hash bytea UNIQUE,
            created_at timestamptz NOT NULL DEFAULT now(),
            revoked_at timestamptz
        );
        CREATE INDEX ix_oauth_grants_owner ON oauth_grants(user_id, created_at);
        CREATE TABLE oauth_tokens (
            grant_id uuid NOT NULL REFERENCES oauth_grants ON DELETE CASCADE,
            access_hash bytea PRIMARY KEY,
            access_expires timestamptz NOT NULL,
            refresh_hash bytea UNIQUE,
            refresh_expires timestamptz,
            rotated_at timestamptz
        );
        CREATE INDEX ix_oauth_tokens_grant ON oauth_tokens(grant_id);
    """)


def downgrade() -> None:
    op.drop_table("oauth_tokens")
    op.drop_table("oauth_grants")
    op.drop_table("oauth_requests")
    op.drop_table("oauth_clients")
    op.drop_table("api_keys")
