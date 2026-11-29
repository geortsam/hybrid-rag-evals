import pytest
from pydantic import ValidationError

from hybrid_rag.config import Settings
from hybrid_rag.domain.models import (
    ABSTENTION_MESSAGE,
    AbstentionReason,
    Chunk,
    ChunkingConfig,
    Citation,
    CitationStatus,
    GroundedAnswer,
    RetrievalQuery,
    RetrievalResult,
    ScoredChunk,
)
from hybrid_rag.evals.schemas import EvidenceSpan, GoldenDataset, GoldenExample


def make_chunk(ordinal: int = 0, doc_id: str = "doc") -> Chunk:
    return Chunk(
        doc_id=doc_id,
        chunk_id=f"c{ordinal:04d}",
        ordinal=ordinal,
        doc_title="T",
        text="hello",
        char_start=0,
        char_end=5,
        token_count=1,
    )


def test_chunk_key_and_ordinal_consistency() -> None:
    assert make_chunk(3, "handbook-v2").key == "handbook-v2:c0003"
    with pytest.raises(ValidationError, match="does not match ordinal"):
        Chunk(**{**make_chunk(1).model_dump(exclude={"key"}), "chunk_id": "c0002"})
    with pytest.raises(ValidationError, match="char_end"):
        Chunk(**{**make_chunk().model_dump(exclude={"key"}), "char_end": 0})


@pytest.mark.parametrize("bad", ["", "-lead", "has space", "a:b", "x" * 129])
def test_doc_id_grammar(bad: str) -> None:
    with pytest.raises(ValidationError):
        make_chunk(0, bad)


def test_models_are_frozen_and_strict() -> None:
    c = make_chunk()
    with pytest.raises(ValidationError):
        c.text = "mutated"  # type: ignore[misc]
    with pytest.raises(ValidationError, match="Extra inputs"):
        RetrievalQuery(text="q", unknown=1)  # type: ignore[call-arg]


def test_citation_parsing_dedupes_and_ignores_malformed() -> None:
    text = "A [handbook-v2:c0003]. B [faq:c0001][handbook-v2:c0003] [bad:7] [x:c12]"
    assert [c.key for c in Citation.parse_all(text)] == ["handbook-v2:c0003", "faq:c0001"]


def test_grounded_answer_invariants() -> None:
    cite = Citation(doc_id="d", chunk_id="c0001")
    GroundedAnswer(
        text="X [d:c0001]",
        citations=(cite,),
        citation_checks={"d:c0001": CitationStatus.VALID},
        abstained=False,
    )
    GroundedAnswer(
        text=ABSTENTION_MESSAGE,
        abstained=True,
        abstention_reason=AbstentionReason.LOW_RETRIEVAL_CONFIDENCE,
    )
    with pytest.raises(ValidationError, match="must cite"):
        GroundedAnswer(text="uncited", abstained=False)
    with pytest.raises(ValidationError, match="canonical"):
        GroundedAnswer(
            text="I'm not sure", abstained=True, abstention_reason=AbstentionReason.MODEL_ABSTAINED
        )
    with pytest.raises(ValidationError, match="reason"):
        GroundedAnswer(text=ABSTENTION_MESSAGE, abstained=True)
    with pytest.raises(ValidationError, match="unverified"):
        GroundedAnswer(
            text="X [d:c0001]",
            citations=(cite,),
            citation_checks={"d:c0001": CitationStatus.NOT_IN_CONTEXT},
            abstained=False,
        )


def test_scored_chunk_and_result_invariants() -> None:
    with pytest.raises(ValidationError, match="at least one retriever"):
        ScoredChunk(chunk=make_chunk(), rrf_score=0.1, final_rank=1)
    a = ScoredChunk(chunk=make_chunk(0), dense_rank=1, rrf_score=0.1, final_rank=1)
    b = ScoredChunk(chunk=make_chunk(1), lexical_rank=1, rrf_score=0.1, final_rank=2)
    RetrievalResult(query=RetrievalQuery(text="q"), candidates=(a, b), confidence=0.5)
    with pytest.raises(ValidationError, match="ordered"):
        RetrievalResult(query=RetrievalQuery(text="q"), candidates=(b, a), confidence=0.5)
    with pytest.raises(ValidationError):
        ScoredChunk(chunk=make_chunk(), dense_rank=1, rrf_score=0.1, rerank_score=1.5, final_rank=1)


def test_chunking_config_validation() -> None:
    with pytest.raises(ValidationError, match="overlap_tokens"):
        ChunkingConfig(max_tokens=100, overlap_tokens=100)


def test_golden_example_label_consistency() -> None:
    ev = (EvidenceSpan(doc_id="d", quote="12345678"),)
    GoldenExample(id="q1", question="?", answerable=True, evidence=ev, reference_answer="a")
    GoldenExample(id="q2", question="?", answerable=False)
    with pytest.raises(ValidationError, match="must not carry evidence"):
        GoldenExample(id="q3", question="?", answerable=False, evidence=ev)
    with pytest.raises(ValidationError, match="need evidence"):
        GoldenExample(id="q4", question="?", answerable=True)
    with pytest.raises(ValidationError, match="duplicate"):
        GoldenDataset(
            name="g",
            version="1",
            corpus_dir="c",
            examples=(GoldenExample(id="q", question="?", answerable=False),) * 2,
        )


def test_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HRAG_RETRIEVAL__RRF_K", "42")
    monkeypatch.setenv("HRAG_LLM__API_KEY", "")
    monkeypatch.setenv("HRAG_STORE__BACKEND", "postgres")
    s = Settings(_env_file=None)
    assert s.retrieval.rrf_k == 42
    assert s.llm.api_key is None  # empty env var ignored
    assert s.store.backend == "postgres"
    monkeypatch.setenv("HRAG_STORE__BACKEND", "qdrant")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
