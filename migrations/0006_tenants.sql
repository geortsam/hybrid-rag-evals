-- Tenants. Every document, chunk, API key and ingest job belongs to one tenant, and every
-- read filters on it. Documents and chunks are keyed by storage ids that include the tenant
-- ('acme/pricing', 'acme/pricing:c0000'), so two tenants can use the same document id. The
-- default tenant keeps bare ids, so everything written before this migration stays put:
-- it all belongs to 'default', and nothing is rewritten or re-embedded.
--
-- The columns get no default once filled: a writer that forgets the tenant fails instead
-- of putting a row into someone else's tenant.

ALTER TABLE documents ADD COLUMN tenant text NOT NULL DEFAULT 'default';
ALTER TABLE documents ALTER COLUMN tenant DROP DEFAULT;
ALTER TABLE documents ADD CONSTRAINT documents_tenant_id CHECK (
    tenant ~ '^[a-z0-9][a-z0-9_-]{0,62}$' AND CASE
        WHEN tenant = 'default' THEN strpos(doc_id, '/') = 0
        ELSE starts_with(doc_id, tenant || '/') END);

ALTER TABLE chunks ADD COLUMN tenant text NOT NULL DEFAULT 'default';
ALTER TABLE chunks ALTER COLUMN tenant DROP DEFAULT;
ALTER TABLE chunks ADD CONSTRAINT chunks_tenant_id CHECK (CASE
    WHEN tenant = 'default' THEN strpos(doc_id, '/') = 0
    ELSE starts_with(doc_id, tenant || '/') END);
CREATE INDEX chunks_tenant_idx ON chunks (tenant);

ALTER TABLE api_keys ADD COLUMN tenant text NOT NULL DEFAULT 'default'
    CHECK (tenant ~ '^[a-z0-9][a-z0-9_-]{0,62}$');
ALTER TABLE api_keys ALTER COLUMN tenant DROP DEFAULT;

ALTER TABLE ingest_jobs ADD COLUMN tenant text NOT NULL DEFAULT 'default';
ALTER TABLE ingest_jobs ALTER COLUMN tenant DROP DEFAULT;
CREATE INDEX ingest_jobs_tenant_created ON ingest_jobs (tenant, created_at DESC);
