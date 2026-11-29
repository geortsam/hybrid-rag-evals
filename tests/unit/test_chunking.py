import random
from itertools import pairwise

import pytest

from hybrid_rag.domain.models import Chunk, ChunkingConfig
from hybrid_rag.ingestion.chunking import chunk_document, pack, split_sections
from hybrid_rag.ingestion.tokenizers import RegexTokenizer
from hybrid_rag.text import normalize_text

WORDS = [
    "alpha",
    "beta",
    "gamma",
    "delta",
    "epsilon",
    "zeta",
    "eta",
    "theta",
    "iota",
    "kappa",
    "lambda",
    "mu",
    "nu",
    "xi",
]


def synthetic_doc(seed: int, paragraphs: int = 12) -> str:
    rng = random.Random(seed)
    paras = []
    for _ in range(paragraphs):
        sentences = [
            " ".join(rng.choice(WORDS) for _ in range(rng.randint(3, 18))).capitalize() + "."
            for _ in range(rng.randint(1, 6))
        ]
        paras.append(" ".join(sentences))
    return "\n\n".join(paras)


def run(text: str, **cfg: object) -> tuple[str, list[Chunk]]:
    config = ChunkingConfig.model_validate({"tokenizer": "regex", **cfg})
    norm = normalize_text(text)
    return norm, chunk_document(doc_id="doc", title="Doc", text=norm, config=config)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize(("max_tokens", "overlap"), [(32, 0), (64, 12), (200, 40)])
def test_invariants_hold_on_synthetic_documents(seed: int, max_tokens: int, overlap: int) -> None:
    text, chunks = run(synthetic_doc(seed), max_tokens=max_tokens, overlap_tokens=overlap)
    tok = RegexTokenizer()
    assert chunks
    for i, c in enumerate(chunks):
        assert c.text == text[c.char_start : c.char_end]  # exact slice of normalised text
        assert c.token_count == tok.count(c.text) <= max_tokens
        assert c.ordinal == i
        assert c.chunk_id == f"c{i:04d}"
        assert c.text == c.text.strip()
    # Every non-whitespace character is covered by at least one chunk.
    covered = [False] * len(text)
    for c in chunks:
        covered[c.char_start : c.char_end] = [True] * (c.char_end - c.char_start)
    assert all(covered[i] or text[i].isspace() for i in range(len(text)))
    # Chunks advance monotonically.
    assert all(a.char_start < b.char_start for a, b in pairwise(chunks))


def test_overlap_repeats_trailing_sentences() -> None:
    text = " ".join(f"Sentence number {i} is short." for i in range(40))
    _, chunks = run(text, max_tokens=40, overlap_tokens=14)
    assert len(chunks) > 2
    for prev, nxt in pairwise(chunks):
        assert nxt.char_start < prev.char_end, "consecutive chunks should overlap"


def test_zero_overlap_produces_disjoint_chunks() -> None:
    text = " ".join(f"Sentence number {i} is short." for i in range(40))
    _, chunks = run(text, max_tokens=40, overlap_tokens=0)
    for prev, nxt in pairwise(chunks):
        assert nxt.char_start >= prev.char_end


def test_markdown_sections_and_breadcrumbs() -> None:
    md = (
        "Preamble text before any heading.\n\n"
        "# Guide\n\nIntro paragraph.\n\n"
        "## Install\n\nRun the installer.\n\n"
        "### Linux\n\nUse the tarball.\n\n"
        "## Usage\n\n"  # heading-only section followed by a sub-heading
        "### CLI\n\nRun the command.\n"
    )
    _, chunks = run(md, max_tokens=200, overlap_tokens=0)
    paths = [c.section_path for c in chunks]
    assert paths == [
        (),
        ("Guide",),
        ("Guide", "Install"),
        ("Guide", "Install", "Linux"),
        ("Guide", "Usage", "CLI"),
    ]
    assert chunks[3].text.startswith("### Linux")  # heading kept with its body
    assert not any(c.text.strip() == "## Usage" for c in chunks)  # heading-only dropped


def test_chunks_never_cross_sections() -> None:
    md = "# A\n\n" + synthetic_doc(1, 3) + "\n\n# B\n\n" + synthetic_doc(2, 3)
    _, chunks = run(md, max_tokens=500, overlap_tokens=0)
    assert [c.section_path for c in chunks] == [("A",), ("B",)]


def test_headings_inside_code_fences_are_ignored() -> None:
    md = "# Real\n\nText.\n\n```bash\n# not a heading\necho hi\n```\n"
    _, chunks = run(md, max_tokens=200, overlap_tokens=0)
    assert len(chunks) == 1
    assert chunks[0].section_path == ("Real",)
    assert "# not a heading" in chunks[0].text


def test_code_block_with_blank_lines_stays_together() -> None:
    md = "Intro.\n\n```python\ndef f():\n\n    return 1\n```\n\nOutro."
    _, chunks = run(md, max_tokens=200, overlap_tokens=0)
    assert len(chunks) == 1
    assert "def f():\n\n    return 1\n```" in chunks[0].text


def test_oversized_sentence_is_split_by_words() -> None:
    sentence = " ".join(WORDS[i % len(WORDS)] for i in range(300)) + "."
    text, chunks = run(sentence, max_tokens=50, overlap_tokens=0)
    assert len(chunks) >= 6
    assert all(c.token_count <= 50 for c in chunks)
    assert "".join(c.text for c in chunks).replace(" ", "") == text.replace(" ", "")


class CharTokenizer:
    """1 token per character: lets a single word exceed the budget."""

    @property
    def name(self) -> str:
        return "chars"

    def count(self, text: str) -> int:
        return len(text)


def test_single_word_over_budget_falls_back_to_char_windows() -> None:
    text = "x" * 500
    chunks = chunk_document(
        doc_id="d",
        title="T",
        text=text,
        config=ChunkingConfig(max_tokens=64, overlap_tokens=0),
        tokenizer=CharTokenizer(),
    )
    assert all(c.token_count <= 64 for c in chunks)
    assert "".join(c.text for c in chunks) == text


def test_deterministic_and_metadata_copied() -> None:
    config = ChunkingConfig(max_tokens=48, overlap_tokens=8, tokenizer="regex")
    text = normalize_text(synthetic_doc(9))
    a = chunk_document(doc_id="d", title="T", text=text, config=config, metadata={"k": 1})
    b = chunk_document(doc_id="d", title="T", text=text, config=config, metadata={"k": 1})
    assert a == b
    assert all(c.metadata == {"k": 1} and c.doc_title == "T" for c in a)


def test_respect_headings_false_yields_flat_paths() -> None:
    md = "# A\n\nx y z.\n\n# B\n\nq r s."
    _, chunks = run(md, max_tokens=200, respect_markdown_headings=False)
    assert len(chunks) == 1
    assert chunks[0].section_path == ()


def test_split_sections_on_empty_text() -> None:
    assert split_sections("") == []
    assert split_sections("   ", respect_headings=False) == []


def test_pack_always_makes_progress() -> None:
    from hybrid_rag.ingestion.chunking import Span

    text = "aaaa bbbb cccc dddd"
    units = [Span(0, 4), Span(5, 9), Span(10, 14), Span(15, 19)]
    # Huge overlap budget relative to window must not loop forever.
    out = pack(units, text, RegexTokenizer(), max_tokens=2, overlap_tokens=1)
    assert out == [(0, 1), (1, 2), (2, 3)]


def test_contextual_text_header() -> None:
    _, chunks = run("# Doc\n\n## Part\n\nBody text.", max_tokens=200)
    assert chunks[0].contextual_text().startswith("Doc > Part\n\n## Part")
