"""Golden dataset loading and integrity checks.

A dataset is a YAML file with ``corpus_dir`` (relative to the file) and examples. Loading
fails loudly if any evidence quote is not a verbatim substring of its (normalised) source
document - a silently unmatched quote would make recall look worse than it is.
"""

from dataclasses import dataclass
from pathlib import Path

import yaml

from hybrid_rag.domain.models import DocumentIn
from hybrid_rag.evals.schemas import EvidenceQuote, EvidenceSpan, GoldenDataset, GoldenExample
from hybrid_rag.ingestion.loaders import load_paths
from hybrid_rag.text import normalize_text


class DatasetError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class EvalCorpus:
    dataset: GoldenDataset
    path: Path
    documents: tuple[DocumentIn, ...]
    normalized: dict[str, str]  # doc_id -> normalised text (the space chunk offsets live in)

    def locations(self, evidence: EvidenceSpan) -> list[tuple[str, tuple[int, int]]]:
        """Every place that states this fact: the primary quote, then its ``also`` quotes."""
        return [(q.doc_id, self.span(q)) for q in (evidence, *evidence.also)]

    def examples(self, split: str = "all") -> tuple[GoldenExample, ...]:
        selected = tuple(e for e in self.dataset.examples if split == "all" or e.split == split)
        if not selected:
            raise DatasetError(f"no examples in split {split!r}")
        return selected

    def span(self, evidence: EvidenceQuote) -> tuple[int, int]:
        text = self.normalized.get(evidence.doc_id)
        if text is None:
            raise DatasetError(f"evidence cites unknown document {evidence.doc_id!r}")
        quote = normalize_text(evidence.quote)
        start = text.find(quote)
        if start < 0:
            raise DatasetError(f"quote not found in {evidence.doc_id!r}: {evidence.quote[:60]!r}")
        if text.find(quote, start + 1) >= 0:
            raise DatasetError(
                f"quote is ambiguous in {evidence.doc_id!r}: {evidence.quote[:60]!r}"
            )
        return start, start + len(quote)


def load_dataset(path: Path) -> EvalCorpus:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    dataset = GoldenDataset.model_validate(raw)
    corpus_dir = (path.parent / dataset.corpus_dir).resolve()
    if not corpus_dir.is_dir():
        raise DatasetError(f"corpus_dir does not exist: {corpus_dir}")
    docs = tuple(load_paths([corpus_dir]))
    if not docs:
        raise DatasetError(f"no documents in {corpus_dir}")
    corpus = EvalCorpus(
        dataset=dataset,
        path=path,
        documents=docs,
        normalized={d.doc_id or "": normalize_text(d.text) for d in docs},
    )
    for example in dataset.examples:
        for ev in example.evidence:
            try:
                corpus.locations(ev)
            except DatasetError as exc:
                raise DatasetError(f"{example.id}: {exc}") from exc
    return corpus
