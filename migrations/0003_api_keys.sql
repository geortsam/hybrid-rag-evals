-- API keys. Only a SHA-256 of each key is stored; the 8-hex-digit prefix is the lookup
-- handle. Revocation is a timestamp, so revoked keys stay listed for audit.

CREATE TABLE IF NOT EXISTS api_keys (
    key_id                text        PRIMARY KEY,
    name                  text        NOT NULL,
    prefix                text        NOT NULL UNIQUE CHECK (prefix ~ '^[0-9a-f]{8}$'),
    key_sha256            text        NOT NULL CHECK (key_sha256 ~ '^[0-9a-f]{64}$'),
    scopes                text[]      NOT NULL
        CHECK (cardinality(scopes) > 0 AND scopes <@ ARRAY['query', 'ingest', 'admin']),
    rate_limit_per_minute integer     CHECK (rate_limit_per_minute IS NULL OR rate_limit_per_minute > 0),
    created_at            timestamptz NOT NULL DEFAULT now(),
    last_used_at          timestamptz,
    revoked_at            timestamptz
);
