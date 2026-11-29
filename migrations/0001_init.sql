-- 0001_init: documents, chunks, dense (HNSW) + lexical (BM25) indexes.
-- {embedding_dim} is substituted by `hybrid-rag db migrate` from HRAG_EMBEDDING__DIMENSIONS.
-- Changing the embedding model/dimension is a re-index, recorded in `embedding_spaces`.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_search;

CREATE TABLE IF NOT EXISTS embedding_spaces (
    id          smallint PRIMARY KEY DEFAULT 1 CHECK (id = 1),  -- single active space
    model       text        NOT NULL,
    dimensions  integer     NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS documents (
    doc_id          text PRIMARY KEY,
    title           text        NOT NULL,
    source_uri      text,
    mime_type       text        NOT NULL,
    content_sha256  char(64)    NOT NULL,
    ingest_fingerprint text     NOT NULL,
    metadata        jsonb       NOT NULL DEFAULT '{}'::jsonb,
    created_at      timestamptz NOT NULL DEFAULT now(),
    updated_at      timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_key     text PRIMARY KEY,                -- "{doc_id}:{chunk_id}" == citation key
    doc_id        text    NOT NULL REFERENCES documents (doc_id) ON DELETE CASCADE,
    chunk_id      text    NOT NULL,
    ordinal       integer NOT NULL,
    doc_title     text    NOT NULL,
    text          text    NOT NULL,
    char_start    integer NOT NULL,
    char_end      integer NOT NULL,
    token_count   integer NOT NULL,
    section_path  text[]  NOT NULL DEFAULT '{}',
    metadata      jsonb   NOT NULL DEFAULT '{}'::jsonb,
    embedding     vector({embedding_dim}) NOT NULL,
    UNIQUE (doc_id, ordinal),
    CHECK (char_end > char_start)
);

CREATE INDEX IF NOT EXISTS chunks_doc_idx      ON chunks (doc_id);
CREATE INDEX IF NOT EXISTS chunks_metadata_idx ON chunks USING gin (metadata jsonb_path_ops);
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
-- ParadeDB BM25 (unicode_words tokenizer, lowercased, no stemming/stopwords, k1=1.2 b=0.75).
-- key_field is required by older pg_search releases and accepted-but-ignored by >= 0.25.
CREATE INDEX IF NOT EXISTS chunks_bm25
    ON chunks USING bm25 (chunk_key, text) WITH (key_field = 'chunk_key');
