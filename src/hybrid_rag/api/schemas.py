"""HTTP request/response DTOs. Thin wrappers over domain types; versioned under /v1."""

from datetime import datetime
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from hybrid_rag.domain.models import (
    TRUST_KEY,
    ChunkId,
    ChunkingConfig,
    Citation,
    CitationVerification,
    DocId,
    DocumentIn,
    GroundedAnswer,
    IngestOutcome,
    Metadata,
    QueryTrace,
    RetrievalComponent,
    ScoredChunk,
    Trust,
)
from hybrid_rag.jobs.queue import IngestJob, JobStatus


class ApiModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class IngestRequest(ApiModel):
    documents: Annotated[list[DocumentIn], Field(min_length=1, max_length=256)]
    chunking: ChunkingConfig | None = Field(
        default=None, description="Override server defaults for this batch."
    )


class IngestResponse(ApiModel):
    documents: list[IngestOutcome]


class JobView(ApiModel):
    """An ingest job as clients see it: progress and outcome, not the submitted text."""

    job_id: str
    status: JobStatus
    status_url: str
    document_ids: list[str | None] = Field(description="None where the id is content-derived.")
    attempts: int
    max_attempts: int
    next_attempt_at: datetime | None = Field(
        default=None, description="When a queued retry becomes due."
    )
    result: list[IngestOutcome] | None = None
    last_error: str | None = None
    submitted_by: str | None = None
    created_at: datetime
    updated_at: datetime
    finished_at: datetime | None = None

    @classmethod
    def of(cls, job: IngestJob) -> "JobView":
        return cls(
            job_id=job.job_id,
            status=job.status,
            status_url=f"/v1/jobs/{job.job_id}",
            document_ids=[d.doc_id for d in job.documents],
            attempts=job.attempts,
            max_attempts=job.max_attempts,
            next_attempt_at=job.run_after if job.status == "queued" else None,
            result=list(job.result) if job.result is not None else None,
            last_error=job.last_error,
            submitted_by=job.submitted_by,
            created_at=job.created_at,
            updated_at=job.updated_at,
            finished_at=job.finished_at,
        )


class JobList(ApiModel):
    jobs: list[JobView]


class QueryRequest(ApiModel):
    question: str = Field(min_length=1, max_length=4000)
    top_n: Annotated[int, Field(ge=1, le=20)] | None = None
    filters: Metadata = Field(default_factory=dict)
    min_rerank_score: Annotated[float, Field(ge=0.0, le=1.0)] | None = Field(
        default=None, description="Per-request abstention threshold override."
    )
    include_community: bool | None = Field(
        default=None,
        description="Allow documents ingested with trust=community (unverified) in this answer. "
        "Default: the server setting, normally false.",
    )
    include_trace: bool = True

    @model_validator(mode="after")
    def _trust_filter_needs_opt_in(self) -> Self:
        if TRUST_KEY in self.filters and self.include_community is not True:
            raise ValueError(f"filtering on {TRUST_KEY!r} requires include_community=true")
        return self


class SourceSnippet(ApiModel):
    """A passage shown to the model. ``cited`` marks the ones the answer relies on."""

    doc_id: DocId
    chunk_id: ChunkId
    title: str
    section_path: tuple[str, ...]
    text: str
    char_start: int
    char_end: int
    rerank_score: float | None
    trust: Trust = Field(description="community sources are unverified; label them in UIs.")
    cited: bool
    subquery: int | None = Field(
        default=None,
        description="When the question was split: which entry of `subqueries` found this "
        "passage (0 is the whole question).",
    )

    @classmethod
    def from_scored(cls, c: ScoredChunk, cited_keys: frozenset[str]) -> "SourceSnippet":
        return cls(
            doc_id=c.chunk.doc_id,
            chunk_id=c.chunk.chunk_id,
            title=c.chunk.doc_title,
            section_path=c.chunk.section_path,
            text=c.chunk.text,
            char_start=c.chunk.char_start,
            char_end=c.chunk.char_end,
            trust="community" if c.chunk.metadata.get(TRUST_KEY) == "community" else "official",
            rerank_score=c.rerank_score,
            cited=c.chunk.key in cited_keys,
            subquery=c.subquery,
        )


class QueryResponse(ApiModel):
    request_id: str
    answer: GroundedAnswer
    sources: list[SourceSnippet]
    retrieval_confidence: float
    degraded: list[RetrievalComponent] = Field(default_factory=list)
    subqueries: list[str] = Field(
        default_factory=list,
        description="The searches run when the question was split "
        "(HRAG_GENERATION__DECOMPOSE_QUESTIONS): the question itself, then each part. Empty "
        "when it was searched once, whole.",
    )
    verification: CitationVerification | None = Field(
        default=None, description="Absent when generation was skipped by the abstention gate."
    )
    trace: QueryTrace | None = None


class StreamStarted(ApiModel):
    """``retrieval`` event: the first thing /v1/query/stream sends."""

    request_id: str
    sources: list[SourceSnippet] = Field(
        description="Passages shown to the model. `cited` is false here; the `done` event "
        "says which ones the answer cites."
    )
    retrieval_confidence: float
    degraded: list[RetrievalComponent] = Field(default_factory=list)
    subqueries: list[str] = Field(default_factory=list)
    generating: bool = Field(
        description="false when the abstention gate stopped before generation: `done` follows "
        "at once with the abstention."
    )


class StreamSentence(ApiModel):
    """``sentence`` event: one sentence that passed the citation check."""

    index: int
    text: str
    citations: tuple[Citation, ...]
    separator: str = Field(
        description='Goes before `text`: "" for the first sentence, " " on the same line, '
        '"\\n" on a new one. Appending separator + text rebuilds the answer.'
    )


class StreamRevised(ApiModel):
    """``revised`` event: a citation repair improved the answer; replace what was shown."""

    answer: GroundedAnswer


class RetrieveRequest(ApiModel):
    question: str = Field(min_length=1, max_length=4000)
    top_n: Annotated[int, Field(ge=1, le=50)] | None = None
    filters: Metadata = Field(default_factory=dict)


class ErrorResponse(ApiModel):
    request_id: str
    error: str
    detail: str | None = None
