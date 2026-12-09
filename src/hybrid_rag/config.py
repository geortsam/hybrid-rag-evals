"""Typed runtime configuration. Every knob is an env var: ``HRAG_<SECTION>__<FIELD>``."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from hybrid_rag.domain.models import DEFAULT_TENANT, ChunkingConfig, TenantId


class _Section(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class DatabaseSettings(_Section):
    url: str = "postgresql://rag:rag@localhost:5432/rag"
    pool_min_size: int = 1
    pool_max_size: int = Field(
        default=10,
        description="Connections per process. Searches hold one for about 0.1 s, so size it "
        "to at least peak requests per second x 0.1 (see docs/performance.md).",
    )
    parallel_workers_per_query: Annotated[int, Field(ge=0)] | None = Field(
        default=0,
        description="max_parallel_workers_per_gather for this service's connections. 0: each "
        "search runs in one process, which under concurrent load costs about a third of the "
        "database CPU of fanning out. None keeps the server's setting.",
    )


class StoreSettings(_Section):
    backend: Literal["memory", "postgres"] = "memory"


class EmbeddingSettings(_Section):
    kind: Literal["openai_compatible", "fake"] = "openai_compatible"
    base_url: str | None = None  # None -> api.openai.com
    model: str = "nomic-embed-text"
    dimensions: Annotated[int, Field(ge=8, le=8192)] = 768
    api_key: SecretStr | None = None
    batch_size: Annotated[int, Field(ge=1, le=2048)] = 64
    timeout_s: float = 30.0
    max_retries: Annotated[int, Field(ge=0, le=10)] = 3
    # Asymmetric models want task prefixes, e.g. nomic: "search_query: " / "search_document: ".
    query_prefix: str = ""
    document_prefix: str = ""
    vector_file: Path | None = Field(
        default=None,
        description="Passage vectors made ahead of time by `hybrid-rag vectors build`, for a "
        "process that ingests a fixed corpus at startup (the in-memory demo). Passages found "
        "there are not embedded again; it is ignored if it was made with another model.",
    )


class LLMSettings(_Section):
    kind: Literal["openai_compatible", "anthropic", "fake"] = "openai_compatible"
    base_url: str | None = None
    model: str = "llama3.1:8b"
    api_key: SecretStr | None = None
    temperature: Annotated[float, Field(ge=0.0, le=2.0)] = Field(
        default=0.0, description="OpenAI-compatible only; the Anthropic API no longer takes it."
    )
    seed: int | None = Field(
        default=7, description="Best-effort determinism where the server honours it."
    )
    max_output_tokens: Annotated[int, Field(ge=1)] = 800
    max_tokens_param: Literal["max_tokens", "max_completion_tokens"] = Field(
        default="max_tokens",
        description="Ollama/vLLM use max_tokens; OpenAI reasoning models require "
        "max_completion_tokens.",
    )
    stream_usage: bool = Field(
        default=True,
        description="When streaming, ask for token usage on the final chunk "
        "(stream_options.include_usage). Turn off for servers that reject the option.",
    )
    timeout_s: float = 60.0
    max_retries: Annotated[int, Field(ge=0, le=10)] = 3


class GenerationSettings(_Section):
    max_context_tokens: Annotated[int, Field(ge=64)] = Field(
        default=3000, description="Budget for retrieved passages in the prompt."
    )
    max_context_chunks: Annotated[int, Field(ge=1, le=50)] = Field(
        default=8, description="Cap on passages in the prompt, independent of retrieval top_n."
    )
    context_min_score: Annotated[float, Field(ge=0.0, le=1.0)] = Field(
        default=0.0, description="Drop reranked passages below this score from the prompt."
    )
    uncited_sentence_policy: Literal["drop", "reject"] = Field(
        default="drop",
        description="drop: remove uncited sentences and invalid citations, keep the rest. "
        "reject: any uncited claim or invalid citation turns the answer into an abstention.",
    )
    citation_repair_attempts: Annotated[int, Field(ge=0, le=3)] = Field(
        default=1,
        description="When the citation check would remove uncited sentences, ask the model up "
        "to this many times to re-cite its answer. A repair is verified as strictly as the "
        "original and only used if it loses fewer sentences. 0 disables repairs.",
    )
    citation_repair_extra_sources: Annotated[int, Field(ge=0, le=50)] = Field(
        default=2,
        description="A repair call sees the passages the answer already cites plus this many "
        "top-ranked ones, not the whole context. Set it to max_context_chunks to resend all.",
    )
    decompose_questions: bool = Field(
        default=False,
        description="Ask the model to split a question that needs several facts into parts, "
        "and search and rerank each part separately. Costs one small model call per question "
        "and one rerank per extra part. Off: every question is searched as a whole.",
    )
    max_question_parts: Annotated[int, Field(ge=2, le=5)] = 3
    decompose_keep_whole: bool = Field(
        default=True,
        description="When a question is split, also search it whole. That ranking leads the "
        "merge (after every ranking's best passage, two of its passages for each one from a "
        "part), so a bad split cannot push out what the whole question finds near the top. "
        "One more rerank per split question.",
    )
    history_turns: Annotated[int, Field(ge=1, le=8)] = Field(
        default=4,
        description="Earlier turns of a conversation used to rewrite a follow-up question "
        "(the most recent ones). Only requests that send history pay for the rewrite: one "
        "small model call.",
    )
    include_community_sources: bool = Field(
        default=False,
        description="Let answers use documents ingested with trust=community. Off by default: "
        "a cited passage proves attribution, not truth, and untrusted pages can carry injected "
        "instructions. Requests can opt in with include_community.",
    )
    max_concurrency: Annotated[int, Field(ge=1, le=1024)] = Field(
        default=8, description="Concurrent LLM calls per process (protects local GPU servers)."
    )


class RerankerSettings(_Section):
    kind: Literal["cross_encoder_local", "http", "none", "fake"] = "cross_encoder_local"
    model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    base_url: str | None = None  # for kind="http"
    api_style: Literal["tei", "cohere"] = Field(
        default="tei",
        description="tei: POST /rerank {query, texts}. cohere: POST /v1/rerank {query, documents} "
        "(vLLM, Jina, Cohere).",
    )
    api_key: SecretStr | None = None
    batch_size: Annotated[int, Field(ge=1)] = 32
    timeout_s: float = 30.0
    max_retries: Annotated[int, Field(ge=0, le=10)] = 2
    device: str | None = None  # cross_encoder_local: "cpu", "cuda", "mps"; None = auto


class RetrievalSettings(_Section):
    dense_k: Annotated[int, Field(ge=1, le=500)] = 50
    lexical_k: Annotated[int, Field(ge=1, le=500)] = 50
    rrf_k: Annotated[int, Field(ge=1)] = Field(
        default=60, description="RRF constant: score = sum(1 / (rrf_k + rank))."
    )
    rerank_candidates: Annotated[int, Field(ge=1, le=200)] = Field(
        default=30, description="How many fused candidates the cross-encoder sees."
    )
    rerank_top_n: Annotated[int, Field(ge=1, le=50)] = 8
    dense_weight: Annotated[float, Field(gt=0.0)] = 1.0
    lexical_weight: Annotated[float, Field(gt=0.0)] = 1.0


class AbstentionSettings(_Section):
    min_rerank_score: Annotated[float, Field(ge=0.0, le=1.0)] = 0.35
    min_supporting_chunks: Annotated[int, Field(ge=1)] = Field(
        default=1, description="Candidates that must clear min_rerank_score to attempt an answer."
    )


class IngestSettings(_Section):
    api_worker: bool = Field(
        default=True,
        description="Run an ingest worker inside the API process. Turn off when dedicated "
        "`hybrid-rag worker` processes drain the queue (docker-compose does).",
    )
    max_attempts: Annotated[int, Field(ge=1, le=20)] = 5
    lease_s: Annotated[float, Field(ge=5.0)] = Field(
        default=120.0, description="A worker renews its lease every third of this while working."
    )
    poll_interval_s: Annotated[float, Field(gt=0.0)] = 1.0
    retry_base_s: Annotated[float, Field(gt=0.0)] = Field(
        default=2.0, description="First retry delay; doubles per attempt, with jitter."
    )
    retry_max_s: Annotated[float, Field(gt=0.0)] = 300.0


class UiSettings(_Section):
    """The browser UI served at ``/``: ask questions and see each sentence's source."""

    enabled: bool = Field(
        default=True, description="Serve the UI at / and its files under /ui. Off: API only."
    )
    title: Annotated[str, Field(min_length=1, max_length=60)] = Field(
        default="Hybrid RAG", description="Shown in the header and the browser tab."
    )
    example_questions: Annotated[tuple[str, ...], Field(max_length=8)] = Field(
        default=(),
        description="Questions offered on the empty page, as a JSON list. Pick ones your "
        "documents answer, and one they do not, to show an abstention.",
    )


class SpacesSettings(_Section):
    """Embedding spaces: switching embedding models without downtime (`hybrid-rag embeddings`)."""

    refresh_s: Annotated[float, Field(ge=0.0)] = Field(
        default=5.0,
        description="How long a process trusts its view of which space is active. A switch "
        "reaches every replica within this time.",
    )
    backfill_batch_size: Annotated[int, Field(ge=1, le=2048)] = 64
    smoke_sample: Annotated[int, Field(ge=1, le=1000)] = Field(
        default=50, description="Chunks the pre-switch smoke test searches for by their own text."
    )
    smoke_k: Annotated[int, Field(ge=1, le=100)] = 10
    smoke_min_rate: Annotated[float, Field(ge=0.0, le=1.0)] = Field(
        default=0.9,
        description="Share of sampled chunks that must find themselves in the top smoke_k "
        "before a switch is allowed (override with --force).",
    )


LatencyPair = tuple[Annotated[float, Field(gt=0)], Annotated[float, Field(gt=0)]]


class SimulatedLatency(_Section):
    """Make the fake providers wait like real ones, for load tests (`hybrid-rag bench`).

    Each value is the (median, p95) of a log-normal delay in milliseconds; unset means no
    delay. Only allowed with `kind: fake` providers: real ones have real latency.
    """

    embed_ms: LatencyPair | None = None
    rerank_ms: LatencyPair | None = None
    generate_ms: LatencyPair | None = None
    first_token_share: Annotated[float, Field(gt=0.0, le=1.0)] = Field(
        default=0.3, description="Streaming: share of the generation delay before the first token."
    )
    seed: int | None = None

    @model_validator(mode="after")
    def _median_below_p95(self) -> "SimulatedLatency":
        for name in ("embed_ms", "rerank_ms", "generate_ms"):
            pair = getattr(self, name)
            if pair is not None and pair[0] > pair[1]:
                raise ValueError(f"{name}: the median must not exceed the p95")
        return self

    @property
    def enabled(self) -> bool:
        return any(p is not None for p in (self.embed_ms, self.rerank_ms, self.generate_ms))


class StaticKey(_Section):
    """A key configured by hash, for deployments without a key table (or as a break-glass)."""

    name: str = Field(min_length=1)
    key_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    prefix: Annotated[str, Field(pattern=r"^[0-9a-f]{8}$")]
    scopes: tuple[Literal["query", "ingest", "admin"], ...] = Field(min_length=1)
    rate_limit_per_minute: Annotated[int, Field(ge=1)] | None = None
    tenant: TenantId = DEFAULT_TENANT


class AuthSettings(_Section):
    enabled: bool = Field(
        default=False,
        description="Require an API key on every /v1 route (health checks stay open). Off by "
        "default for local development; docker-compose turns it on.",
    )
    static_keys: tuple[StaticKey, ...] = Field(
        default=(),
        description="Keys by hash, as JSON (`hybrid-rag keys static` prints one). Useful without "
        "a database; with Postgres, keys normally live in the api_keys table.",
    )
    requests_per_minute: Annotated[int, Field(ge=1)] = Field(
        default=60, description="Default per-key rate; a key record can override it."
    )
    burst: Annotated[int, Field(ge=1)] = Field(
        default=20, description="Requests a key may make back to back before being limited."
    )
    public_query: bool = Field(
        default=False,
        description="With auth on, let callers without a key use the query routes (asking, "
        "retrieval, reading a document), each client address limited to "
        "public_requests_per_minute. Ingesting and deleting still need a key. For public demos.",
    )
    public_requests_per_minute: Annotated[int, Field(ge=1)] = Field(
        default=10, description="Rate per client address for callers without a key."
    )
    client_ip_header: str | None = Field(
        default=None,
        description="Request header holding the caller's address, set by the proxy in front "
        "(on Vercel: x-real-ip); the first entry of a list is used. Unset: the connection's "
        "address. Set it only behind a proxy that overwrites the header, or callers can pick "
        "their own address and so their own limit.",
    )


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="HRAG_",
        env_nested_delimiter="__",
        env_file=".env",
        env_ignore_empty=True,
        extra="ignore",
        frozen=True,
    )

    env: Literal["dev", "test", "prod"] = "dev"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_json: bool = True
    log_query_text: bool = Field(
        default=False,
        description="Log raw questions. Off by default: queries often contain personal data; "
        "a length and sha256 prefix are logged instead.",
    )
    pricing_file: Path = Path("config/pricing.yaml")
    migrations_dir: Path = Path("migrations")

    database: DatabaseSettings = DatabaseSettings()
    store: StoreSettings = StoreSettings()
    embedding: EmbeddingSettings = EmbeddingSettings()
    embedding_next: EmbeddingSettings | None = Field(
        default=None,
        description="A second embedding model, during a switch. Processes embed with whichever "
        "of the two the active space uses, and write vectors for both.",
    )
    spaces: SpacesSettings = SpacesSettings()
    fake_latency: SimulatedLatency = SimulatedLatency()
    llm: LLMSettings = LLMSettings()
    reranker: RerankerSettings = RerankerSettings()
    retrieval: RetrievalSettings = RetrievalSettings()
    abstention: AbstentionSettings = AbstentionSettings()
    generation: GenerationSettings = GenerationSettings()
    chunking: ChunkingConfig = ChunkingConfig()
    auth: AuthSettings = AuthSettings()
    ingest: IngestSettings = IngestSettings()
    ui: UiSettings = UiSettings()
