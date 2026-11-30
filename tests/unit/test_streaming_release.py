"""SentenceReleaser: what streams early is exactly what the full citation check keeps."""

import itertools
import random

import pytest

from hybrid_rag.domain.models import ABSTENTION_MESSAGE
from hybrid_rag.generation.citations import (
    Policy,
    ReleasedSentence,
    SentenceReleaser,
    verify_answer,
)
from hybrid_rag.providers.llm import text_pieces

CTX = frozenset({"billing:c0000", "billing:c0001", "errors:c0000"})

# Each one exercises a rule that can change a sentence after its full stop.
TEXTS = [
    "Refunds take 5 business days [billing:c0000]. Invoices are monthly [billing:c0001].",
    "Refunds take 5 business days. [billing:c0000] Invoices are monthly. [billing:c0001]",
    "Refunds take 5 days. [billing:c0000] [billing:c0001] Then it is final [errors:c0000].",
    "Refunds take 5 days.\n[billing:c0000]\nInvoices are monthly [billing:c0001].",
    "Here is what I found. Refunds take 5 days [billing:c0000]. Also call support.",
    "Pay by card, e.g. Visa [billing:c0000]. Or wire, i.e. SEPA [billing:c0001].",
    "Steps:\n1. Open billing [billing:c0000].\n2. Click refund [billing:c0001].\n3. Wait.",
    "- Refunds take 5 days [billing:c0000].\n- Errors retry [errors:c0000].",
    "It costs 3.5 percent [billing:c0000]. Really? Yes [billing:c0001]!",
    'He said "refunds are fast." [billing:c0000] Invoices too (monthly). [billing:c0001]',
    "Bad cite [billing:c9999]. Junk [3]. Good one [billing:c0000]. Doc [billing].",
    "Mixed [billing:c0000, billing:c9999]. Plain [errors:c0000, billing:c0001].",
    f"Refunds take 5 days [billing:c0000]. {ABSTENTION_MESSAGE} about shipping.",
    ABSTENTION_MESSAGE,
    "No citations at all. None here either.",
    "Truncated answer that stops mid sente",
    "First [billing:c0000].\n\n\nSecond paragraph [billing:c0001]. Same line [errors:c0000].",
    "Ellipsis works... [billing:c0000] Next one [billing:c0001]...",
    "Trailing cite only line.\n[billing:c0000]",
    "Two cites after stop. [billing:c0000]\n[billing:c0001]\nNext [errors:c0000].",
    "Unclosed bracket at the end [billing:c00",
    "Brackets [sic] stay as text [billing:c0000]. Optional [optional] too [billing:c0001].",
]


def chunkings(text: str, seed: int) -> list[str]:
    """Random cuts, including mid-word and mid-citation."""
    rng = random.Random(seed)
    cuts = sorted(rng.sample(range(1, len(text)), k=min(len(text) - 1, rng.randint(0, 12))))
    bounds = [0, *cuts, len(text)]
    return [text[a:b] for a, b in itertools.pairwise(bounds) if b > a]


def stream(pieces: list[str], policy: Policy = "drop") -> tuple[list[ReleasedSentence], int]:
    """Feed pieces; return every release and how many came before the end."""
    releaser = SentenceReleaser(CTX, policy=policy)
    early: list[ReleasedSentence] = []
    for piece in pieces:
        early.extend(releaser.feed(piece))
    answer, _ = verify_answer(releaser.text, CTX, policy=policy)
    return early + releaser.finish(answer), len(early)


@pytest.mark.parametrize("policy", ["drop", "reject"])
@pytest.mark.parametrize("text", TEXTS)
def test_any_chunking_streams_exactly_the_verified_answer(text: str, policy: Policy) -> None:
    answer, _ = verify_answer(text, CTX, policy=policy)
    for seed in range(40):
        released, _ = stream(chunkings(text, seed), policy)
        assert [r.sentence for r in released] == list(answer.sentences), seed
        assert [r.index for r in released] == list(range(len(released)))
        if not answer.abstained:
            assert "".join(r.separator + r.sentence.text for r in released) == answer.text


ATOMS = [
    *["Refunds", "take", "5", "days", "Invoices", "x", "e.g.", "etc.", "3.5", "1.", "-"],
    *[".", "!", "?", "...", '"', ")", ","],
    *["[billing:c0000]", "[billing:c0001]", "[errors:c0000]", "[billing:c9999]", "[3]"],
    *["[sic]", "[billing]", "[billing:c0000, errors:c0000]", "\n", "\n\n", ABSTENTION_MESSAGE],
]


def test_random_texts_and_chunkings() -> None:
    """Fuzz: random mixes of the tricky tokens, cut at random places."""
    rng = random.Random(7)
    for n in range(600):
        text = "".join(
            ("" if rng.random() < 0.3 else " ") + rng.choice(ATOMS)
            for _ in range(rng.randint(2, 18))
        ).strip()
        if len(text) < 2:
            continue
        answer, _ = verify_answer(text, CTX)
        for seed in range(2):
            released, _ = stream(chunkings(text, n * 2 + seed))
            assert [r.sentence for r in released] == list(answer.sentences), repr(text)


@pytest.mark.parametrize("text", TEXTS)
def test_word_by_word_matches_too(text: str) -> None:
    answer, _ = verify_answer(text, CTX)
    released, _ = stream(text_pieces(text))
    assert [r.sentence for r in released] == list(answer.sentences)


def test_sentences_are_released_before_the_end() -> None:
    text = "Refunds take 5 days [billing:c0000]. Invoices are monthly [billing:c0001]. Done"
    releaser = SentenceReleaser(CTX)
    assert releaser.feed("Refunds take 5 days [billing:c0000].") == []  # could still grow
    assert releaser.feed(" ") == []
    first = releaser.feed("I")  # the next sentence has started
    assert [r.sentence.text for r in first] == ["Refunds take 5 days [billing:c0000]."]
    assert first[0].separator == ""
    released, early = stream(text_pieces(text))
    assert early == 2 and len(released) == 2


def test_a_citation_after_the_full_stop_is_waited_for() -> None:
    releaser = SentenceReleaser(CTX)
    for piece in ["Refunds take 5 days.", " [billing", ":c00"]:
        assert releaser.feed(piece) == []
    assert releaser.feed("00]") == []
    out = releaser.feed(" Next")
    assert out[0].sentence.text == "Refunds take 5 days. [billing:c0000]"


def test_a_citation_only_line_is_waited_for() -> None:
    releaser = SentenceReleaser(CTX)
    assert releaser.feed("Refunds take 5 days.\n") == []
    assert releaser.feed("[billing:c0000]\n") == []
    out = releaser.feed("Next")
    assert [c.key for c in out[0].sentence.citations] == ["billing:c0000"]


def test_uncited_sentences_are_never_released() -> None:
    released, _ = stream(text_pieces("Here is what I found. Refunds take 5 days [billing:c0000]."))
    assert [r.sentence.text for r in released] == ["Refunds take 5 days [billing:c0000]."]


def test_reject_policy_releases_nothing_early() -> None:
    text = "Refunds take 5 days [billing:c0000]. Invoices are monthly [billing:c0001]."
    released, early = stream(text_pieces(text), "reject")
    assert early == 0 and len(released) == 2
    released, _ = stream(text_pieces(text + " Uncited."), "reject")
    assert released == []


def test_separators_rebuild_lines() -> None:
    text = "First [billing:c0000].\n\nSecond [billing:c0001]. Same line [errors:c0000]."
    released, _ = stream(text_pieces(text))
    assert [r.separator for r in released] == ["", "\n", " "]
