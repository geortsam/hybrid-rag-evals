-- 0005_embedding_spaces: several embedding models side by side, so the model can be switched
-- without downtime (`hybrid-rag embeddings`). Vectors move from chunks.embedding into
-- chunk_embeddings, one row per (space, chunk), each space with its own partial HNSW index.

-- The registry held exactly one row (id = 1). It now holds every live space.
ALTER TABLE embedding_spaces DROP CONSTRAINT IF EXISTS embedding_spaces_id_check;
CREATE SEQUENCE embedding_spaces_id_seq AS smallint OWNED BY embedding_spaces.id;
SELECT setval('embedding_spaces_id_seq', coalesce((SELECT max(id) FROM embedding_spaces), 0) + 1, false);
ALTER TABLE embedding_spaces ALTER COLUMN id SET DEFAULT nextval('embedding_spaces_id_seq');

ALTER TABLE embedding_spaces
    ADD COLUMN state text NOT NULL DEFAULT 'active'
        CHECK (state IN ('building', 'active', 'standby')),
    -- NULL only on a space from before this migration: the next `db migrate` fills them in
    -- from the settings, which were the prefixes it was embedded with.
    ADD COLUMN document_prefix text,
    ADD COLUMN query_prefix text,
    ADD COLUMN activated_at timestamptz;
UPDATE embedding_spaces SET activated_at = created_at;
ALTER TABLE embedding_spaces ALTER COLUMN state DROP DEFAULT;
CREATE UNIQUE INDEX embedding_spaces_one_active ON embedding_spaces (state) WHERE state = 'active';

-- `vector` without a dimension holds any size; each space's index casts to its own size.
CREATE TABLE chunk_embeddings (
    space_id   smallint NOT NULL REFERENCES embedding_spaces (id) ON DELETE CASCADE,
    chunk_key  text     NOT NULL REFERENCES chunks (chunk_key) ON DELETE CASCADE,
    embedding  vector   NOT NULL,
    PRIMARY KEY (space_id, chunk_key)
);
CREATE INDEX chunk_embeddings_chunk_idx ON chunk_embeddings (chunk_key);

INSERT INTO chunk_embeddings (space_id, chunk_key, embedding)
SELECT s.id, c.chunk_key, c.embedding
FROM chunks c CROSS JOIN embedding_spaces s;

DO $$
DECLARE s record;
BEGIN
    FOR s IN SELECT id, dimensions FROM embedding_spaces LOOP
        EXECUTE format(
            'CREATE INDEX chunk_embeddings_hnsw_s%s ON chunk_embeddings '
            'USING hnsw ((embedding::vector(%s)) vector_cosine_ops) '
            'WITH (m = 16, ef_construction = 64) WHERE space_id = %s',
            s.id, s.dimensions, s.id);
    END LOOP;
END $$;

DROP INDEX IF EXISTS chunks_embedding_hnsw;
ALTER TABLE chunks DROP COLUMN embedding;
