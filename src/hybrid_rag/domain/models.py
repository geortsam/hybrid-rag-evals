"""Core domain schemas: documents, chunks, retrieval candidates, grounded answers, telemetry.

Design rules
- Every model is frozen and rejects unknown fields: these objects cross layer boundaries and
  are written to eval reports, so silent mutation or typos must be impossible.
- A chunk is addressed by ``doc_id:chunk_id``. That exact key is the citation syntax and
  the join key in eval reports. Stores key it by tenant too (:func:`storage_id`), so two
  tenants may use the same document id.
- Scores from each retrieval stage are kept side by side on ``ScoredChunk`` so ranking
  decisions are debuggable after the fact instead of being collapsed into one float.
"""

import re
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    StringConstraints,
    computed_field,
    model_validator,
)

# ------------------------------------------------------------------ identity ---

_DOC_ID_BODY = r"[A-Za-z0-9][A-Za-z0-9_.\-]{0,127}"
_CHUNK_ID_BODY = r"c\d{4,6}"
_TENANT_BODY = r"[a-z0-9][a-z0-9_\-]{0,62}"

TenantId = Annotated[str, StringConstraints(pattern=rf"^{_TENANT_BODY}$")]
"""Whose data it is. Every document, API key and ingest job belongs to exactly one tenant,
and a search only ever sees its own tenant's chunks."""

DEFAULT_TENANT = "default"
"""The tenant of single-tenant deployments, of keys without one, and of data from before
tenants existed."""


def storage_id(tenant: str, doc_id: str) -> str:
    """How stores key a document: ``tenant/doc_id``, except in the default tenant, so data
    written before tenants keeps its keys. Neither id can contain ``/``."""
    return doc_id if tenant == DEFAULT_TENANT else f"{tenant}/{doc_id}"


def split_storage_id(stored: str) -> tuple[str, str]:
    """``(tenant, doc_id)`` of a stored document id."""
    tenant, sep, doc_id = stored.partition("/")
    return (tenant, doc_id) if sep else (DEFAULT_TENANT, stored)


DocId = Annotated[str, StringConstraints(pattern=rf"^{_DOC_ID_BODY}$")]
"""Stable document id: caller-supplied, or ``sha256(normalized_text)[:16]`` when omitted."""

ChunkId = Annotated[str, StringConstraints(pattern=rf"^{_CHUNK_ID_BODY}$")]
"""Per-document ordinal, zero-padded: ``c0000``, ``c0001`` ..."""

CITATION_PATTERN: re.Pattern[str] = re.compile(
    rf"\[(?P<doc_id>{_DOC_ID_BODY}):(?P<chunk_id>{_CHUNK_ID_BODY})\]"
)
CITATION_KEY_PATTERN: re.Pattern[str] = re.compile(
    rf"(?P<doc_id>{_DOC_ID_BODY}):(?P<chunk_id>{_CHUNK_ID_BODY})"
)

ABSTENTION_MESSAGE = "Insufficient evidence in the provided documents"

MetadataValue = str | int | float | bool
Metadata = dict[str, MetadataValue]


def chunk_id_for(ordinal: int) -> str:
    """Deterministic chunk id for the n-th chunk of a document."""
    return f"c{ordinal:04d}"


class DomainModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# ------------------------------------------------------------------ ingestion ---


Trust = Literal["official", "community"]
TRUST_KEY = "trust"
"""Reserved metadata key that carries a document's trust tier into every one of its chunks."""


class DocumentIn(DomainModel):
    """A document as submitted for ingestion."""

    doc_id: DocId | None = Field(default=None, description="Omit to derive a content-addressed id.")
    title: str = Field(min_length=1, max_length=512)
    text: str = Field(min_length=1)
    source_uri: str | None = None
    mime_type: str = "text/plain"
    metadata: Metadata = Field(default_factory=dict)
    trust: Trust = Field(
        default="official",
        description="official: may be stated as fact in answers. community: unverified "
        "(forum posts, user uploads); excluded from answers unless a request opts in, but "
        "always searchable through /v1/retrieve.",
    )

    @model_validator(mode="after")
    def _trust_is_not_metadata(self) -> Self:
        if TRUST_KEY in self.metadata:
            raise ValueError(f"metadata key {TRUST_KEY!r} is reserved; set the `trust` field")
        return self

    def stored_metadata(self) -> Metadata:
        """Metadata as stored on the document and its chunks, trust tier included."""
        return {**self.metadata, TRUST_KEY: self.trust}


class Document(DomainModel):
    """A stored document. ``content_sha256`` makes re-ingestion idempotent."""

    doc_id: DocId
    title: str
    source_uri: str | None
    mime_type: str
    content_sha256: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
    ingest_fingerprint: str = Field(
        description="Hash of content + chunking config + embedding model; equal => skip re-ingest."
    )
    metadata: Metadata
    created_at: datetime
    updated_at: datetime
    tenant: TenantId = DEFAULT_TENANT

    @property
    def storage_id(self) -> str:
        return storage_id(self.tenant, self.doc_id)


class IngestOutcome(DomainModel):
    doc_id: DocId
    content_sha256: str
    chunk_count: NonNegativeInt
    status: Literal["created", "updated", "unchanged"]


class ChunkingConfig(DomainModel):
    max_tokens: Annotated[int, Field(ge=32, le=4096)] = 400
    overlap_tokens: Annotated[int, Field(ge=0, le=1024)] = 60
    tokenizer: str = Field(default="cl100k_base", description="tiktoken encoding name.")
    respect_markdown_headings: bool = True

    @model_validator(mode="after")
    def _overlap_smaller_than_window(self) -> Self:
        if self.overlap_tokens >= self.max_tokens:
            raise ValueError("overlap_tokens must be smaller than max_tokens")
        return self


class Chunk(DomainModel):
    """A retrievable unit. Offsets point into the original document text."""

    doc_id: DocId
    chunk_id: ChunkId
    ordinal: NonNegativeInt
    doc_title: str
    text: str = Field(min_length=1)
    char_start: NonNegativeInt
    char_end: NonNegativeInt
    token_count: Annotated[int, Field(ge=1)]
    section_path: tuple[str, ...] = Field(
        default=(), description="Markdown heading breadcrumb, e.g. ('Billing', 'Refunds')."
    )
    metadata: Metadata = Field(default_factory=dict)
    tenant: TenantId = Field(
        default=DEFAULT_TENANT,
        exclude=True,
        description="Not serialised: API responses only ever hold the caller's own chunks.",
    )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def key(self) -> str:
        return f"{self.doc_id}:{self.chunk_id}"

    @property
    def storage_key(self) -> str:
        """The key stores use: unique across tenants, unlike :attr:`key`."""
        return f"{storage_id(self.tenant, self.doc_id)}:{self.chunk_id}"

    def contextual_text(self) -> str:
        """Text with a title/section header, used for embedding and reranking.

        Prepending where a passage sits ("Billing > Refunds") disambiguates short chunks
        without polluting the stored text, offsets, or BM25 statistics.
        """
        parts = [self.doc_title]
        for p in self.section_path:
            if p != parts[-1]:  # "# Billing" under a doc titled "Billing" is not news
                parts.append(p)
        return f"{' > '.join(parts)}\n\n{self.text}"

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.char_end <= self.char_start:
            raise ValueError("char_end must be greater than char_start")
        if self.chunk_id != chunk_id_for(self.ordinal):
            raise ValueError(f"chunk_id {self.chunk_id!r} does not match ordinal {self.ordinal}")
        return self


# ------------------------------------------------------------------ embedding spaces ---


class SpaceSpec(DomainModel):
    """What makes vectors comparable: same model, size and task prefixes.

    Changing any of these produces vectors that cannot be searched with the old ones, so
    it is a new space, filled and switched to with ``hybrid-rag embeddings``.
    """

    model: str = Field(min_length=1)
    dimensions: Annotated[int, Field(ge=1)]
    document_prefix: str = ""
    query_prefix: str = ""

    def describe(self) -> str:
        return f"{self.model} ({self.dimensions} dims)"


SpaceState = Literal["building", "active", "standby"]
"""building: being filled, not searched. active: serves every query (exactly one).
standby: the previous active space, still written to so a rollback is instant."""


class EmbeddingSpace(SpaceSpec):
    space_id: Annotated[int, Field(ge=1)]
    state: SpaceState
    created_at: datetime
    activated_at: datetime | None = None

    @property
    def spec(self) -> SpaceSpec:
        return SpaceSpec(
            model=self.model,
            dimensions=self.dimensions,
            document_prefix=self.document_prefix,
            query_prefix=self.query_prefix,
        )


class SpaceStatus(DomainModel):
    space: EmbeddingSpace
    chunks: NonNegativeInt
    missing: NonNegativeInt = Field(description="Chunks without a vector in this space.")
    index_ready: bool = Field(description="Its ANN index exists and is valid.")

    @property
    def complete(self) -> bool:
        return self.missing == 0 and self.index_ready


# ------------------------------------------------------------------ retrieval ---


class RetrievalQuery(DomainModel):
    text: str = Field(min_length=1, max_length=4000)
    top_n: Annotated[int, Field(ge=1, le=50)] | None = Field(
        default=None, description="None -> RetrievalSettings.rerank_top_n."
    )
    filters: Metadata = Field(
        default_factory=dict, description="Exact-match metadata filters (AND)."
    )
    tenant: TenantId = Field(
        default=DEFAULT_TENANT, description="Only this tenant's chunks are searched."
    )


RetrievalComponent = Literal["dense", "lexical", "rerank"]


class ScoredChunk(DomainModel):
    """One candidate with its full scoring lineage across stages.

    Ranks are 1-based and ``None`` when the chunk was not returned by that retriever.
    ``rerank_score`` is the cross-encoder output mapped to [0, 1] (sigmoid of the logit),
    which is what the abstention threshold is compared against.
    """

    chunk: Chunk
    dense_rank: Annotated[int, Field(ge=1)] | None = None
    dense_score: float | None = None
    lexical_rank: Annotated[int, Field(ge=1)] | None = None
    lexical_score: float | None = None
    rrf_score: NonNegativeFloat
    rerank_score: Annotated[float, Field(ge=0.0, le=1.0)] | None = None
    final_rank: Annotated[int, Field(ge=1)]
    subquery: Annotated[int, Field(ge=0)] | None = Field(
        default=None,
        description="Which part of a split question found this passage (index into "
        "RetrievalResult.subqueries); its scores are relative to that part.",
    )

    @model_validator(mode="after")
    def _came_from_somewhere(self) -> Self:
        if self.dense_rank is None and self.lexical_rank is None:
            raise ValueError("a fused candidate must come from at least one retriever")
        return self


class RetrievalResult(DomainModel):
    query: RetrievalQuery
    candidates: tuple[ScoredChunk, ...]
    confidence: Annotated[float, Field(ge=0.0, le=1.0)] = Field(
        description=(
            "Top rerank score; normalised RRF when no reranker is configured; 0 with no "
            "candidates or when reranking failed (fail closed). Drives pre-generation abstention."
        )
    )
    degraded: tuple[RetrievalComponent, ...] = Field(
        default=(), description="Components that failed and were skipped for this query."
    )
    subqueries: tuple[str, ...] = Field(
        default=(),
        description="The searches run for a split question: the question itself (unless "
        "decompose_keep_whole is off), then each part. Empty when it was searched once, whole.",
    )

    @model_validator(mode="after")
    def _ranks_are_ordered(self) -> Self:
        ranks = [c.final_rank for c in self.candidates]
        if ranks != list(range(1, len(ranks) + 1)):
            raise ValueError("candidates must be ordered by final_rank starting at 1")
        return self


# ----------------------------------------------------------------- generation ---


class Citation(DomainModel):
    doc_id: DocId
    chunk_id: ChunkId

    @computed_field  # type: ignore[prop-decorator]
    @property
    def key(self) -> str:
        return f"{self.doc_id}:{self.chunk_id}"

    @classmethod
    def parse_all(cls, text: str) -> list["Citation"]:
        """All citations in order of appearance, de-duplicated."""
        seen: dict[str, Citation] = {}
        for m in CITATION_PATTERN.finditer(text):
            c = cls(doc_id=m["doc_id"], chunk_id=m["chunk_id"])
            seen.setdefault(c.key, c)
        return list(seen.values())


class AbstentionReason(StrEnum):
    NO_CANDIDATES = "no_candidates"
    LOW_RETRIEVAL_CONFIDENCE = "low_retrieval_confidence"
    MODEL_ABSTAINED = "model_abstained"
    CITATION_VERIFICATION_FAILED = "citation_verification_failed"


class CitationStatus(StrEnum):
    VALID = "valid"
    NOT_IN_CONTEXT = "not_in_context"  # well-formed, but that chunk was not shown to the model
    MALFORMED = "malformed"  # bracketed ref that does not match the grammar


class AttributedSentence(DomainModel):
    """A sentence of the answer and the chunks it cites. Unit of groundedness scoring."""

    text: str
    citations: tuple[Citation, ...]


class CitationVerification(DomainModel):
    """What the verifier saw in the raw model output and what it did about it."""

    policy: Literal["drop", "reject"]
    statuses: dict[str, CitationStatus] = Field(
        default_factory=dict, description="Every bracketed reference in the raw output."
    )
    kept_sentences: NonNegativeInt = 0
    dropped_sentences: NonNegativeInt = Field(
        default=0, description="Substantive sentences removed for lacking a valid citation."
    )
    removed_citations: tuple[str, ...] = ()
    model_abstained: bool = False
    finish_reason: str | None = None
    repair_attempts: NonNegativeInt = Field(
        default=0, description="Extra LLM calls made to re-cite sentences that had no citation."
    )
    repaired: bool = Field(
        default=False, description="The served answer comes from a repair call's output."
    )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def clean(self) -> bool:
        """True when the served output needed no removals at all."""
        return self.dropped_sentences == 0 and not self.removed_citations


class GroundedAnswer(DomainModel):
    """The only answer shape the system emits: cited, or an explicit abstention."""

    text: str
    sentences: tuple[AttributedSentence, ...] = ()
    citations: tuple[Citation, ...] = ()
    citation_checks: dict[str, CitationStatus] = Field(
        default_factory=dict, description="Keyed by citation key or the raw malformed token."
    )
    abstained: bool
    abstention_reason: AbstentionReason | None = None

    @model_validator(mode="after")
    def _abstention_invariants(self) -> Self:
        if self.abstained:
            if self.text != ABSTENTION_MESSAGE:
                raise ValueError("abstained answers must use the canonical abstention message")
            if self.citations or self.abstention_reason is None:
                raise ValueError("abstained answers carry a reason and no citations")
        else:
            if not self.citations:
                raise ValueError("non-abstained answers must cite at least one chunk")
            if self.abstention_reason is not None:
                raise ValueError("abstention_reason is only valid when abstained")
            bad = [k for k, s in self.citation_checks.items() if s is not CitationStatus.VALID]
            if bad:
                raise ValueError(f"answer contains unverified citations: {bad}")
        return self


# ------------------------------------------------------------------ telemetry ---


class Stage(StrEnum):
    EMBED_QUERY = "embed_query"
    RETRIEVE_DENSE = "retrieve_dense"
    RETRIEVE_LEXICAL = "retrieve_lexical"
    FUSE = "fuse"
    RERANK = "rerank"
    DECOMPOSE = "decompose"
    CONDENSE = "condense_question"
    GENERATE = "generate"
    VERIFY_CITATIONS = "verify_citations"
    REPAIR_CITATIONS = "repair_citations"


class StageTiming(DomainModel):
    stage: Stage
    duration_ms: NonNegativeFloat


class TokenUsage(DomainModel):
    """What one model call (or batch of calls) consumed, as the provider counted it."""

    model: str
    prompt_tokens: NonNegativeInt = 0
    completion_tokens: NonNegativeInt = 0
    search_units: NonNegativeInt = Field(
        default=0, description="Billed rerank searches, for per-search pricing (Cohere-style)."
    )
    reported_cost_usd: NonNegativeFloat | None = Field(
        default=None,
        description="Cost the provider reported for these calls (e.g. OpenRouter `usage.cost`). "
        "Preferred over the price table when present.",
    )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def billable(self) -> bool:
        """False for calls that consumed nothing billable, such as a local cross-encoder."""
        return bool(self.total_tokens or self.search_units or self.reported_cost_usd)


class CostEstimate(DomainModel):
    usd: NonNegativeFloat
    priced: bool = Field(description="False when a billable model is missing from the price table.")
    reported_usd: NonNegativeFloat = Field(
        default=0.0,
        description="Part of `usd` that providers reported directly; the rest is estimated "
        "from the price table.",
    )


class QueryTrace(DomainModel):
    request_id: str
    timings: tuple[StageTiming, ...]
    usage: tuple[TokenUsage, ...] = Field(
        default=(), description="One entry per model call (embedding, generation, judge...)."
    )
    cost: CostEstimate
    total_ms: NonNegativeFloat = Field(
        description="End-to-end wall clock. Not sum(timings): dense and lexical run concurrently."
    )
