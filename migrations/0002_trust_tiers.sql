-- Trust tiers. Every document and chunk carries metadata.trust ('official' | 'community') so
-- answers can exclude unverified sources with an indexed `metadata @> '{"trust": "official"}'`
-- filter. Rows written before this migration were all treated as official, so tag them that
-- way; ingestion keeps their fingerprints, so nothing is re-embedded.

UPDATE documents
SET metadata = metadata || '{"trust": "official"}'::jsonb
WHERE NOT metadata ? 'trust';

UPDATE chunks
SET metadata = metadata || '{"trust": "official"}'::jsonb
WHERE NOT metadata ? 'trust';
