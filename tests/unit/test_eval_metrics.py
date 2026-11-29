import numpy as np
import pytest

from hybrid_rag.domain.models import Chunk
from hybrid_rag.evals.groundedness import (
    judge_groundedness,
    lexical_groundedness,
    parse_verdicts,
)
from hybrid_rag.evals.metrics import (
    abstention_metrics,
    contains_any,
    covers,
    evidence_ranks,
    lexical_support,
    percentile,
    recall_at_k,
    reciprocal_rank,
    relevant_ranks,
)
from hybrid_rag.generation.citations import verify_answer
from hybrid_rag.generation.fake_llm import ScriptedLLM


def chunk(doc: str, ordinal: int, start: int, end: int) -> Chunk:
    return Chunk(
        doc_id=doc,
        chunk_id=f"c{ordinal:04d}",
        ordinal=ordinal,
        doc_title=doc,
        text="x" * (end - start),
        char_start=start,
        char_end=end,
        token_count=1,
    )


def test_covers_requires_same_doc_and_half_the_quote() -> None:
    c = chunk("a", 0, 100, 200)
    assert covers(c, "a", (120, 180))  # fully inside
    assert covers(c, "a", (180, 220))  # 20/40 = 50%
    assert not covers(c, "a", (185, 225))  # 15/40
    assert not covers(c, "b", (120, 180))
    assert not covers(c, "a", (200, 260))  # touching is not overlapping


def test_recall_mrr_for_multi_hop() -> None:
    ranked = [chunk("x", 0, 0, 10), chunk("a", 0, 0, 100), chunk("b", 3, 300, 400)]
    evidence = [[("a", (10, 50))], [("b", (310, 350))], [("c", (0, 10))]]
    ranks = evidence_ranks(ranked, evidence)
    assert ranks == [2, 3, None]
    assert recall_at_k(ranks, 1) == 0.0
    assert recall_at_k(ranks, 2) == pytest.approx(1 / 3)
    assert recall_at_k(ranks, 10) == pytest.approx(2 / 3)
    assert relevant_ranks(ranked, evidence) == [2, 3]
    assert reciprocal_rank(2) == 0.5
    assert reciprocal_rank(None) == 0.0
    assert recall_at_k([], 5) == 0.0


@pytest.mark.parametrize("values", [[5.0], [1.0, 2.0], [3.0, 1.0, 4.0, 1.5, 9.0, 2.6]])
@pytest.mark.parametrize("q", [0, 50, 95, 100])
def test_percentile_matches_numpy(values: list[float], q: float) -> None:
    assert percentile(values, q) == pytest.approx(float(np.percentile(values, q)))


def test_percentile_edge_cases() -> None:
    assert percentile([], 50) == 0.0
    with pytest.raises(ValueError, match="q must be"):
        percentile([1.0], 101)


def test_abstention_metrics() -> None:
    pairs = [  # (answerable, abstained)
        (True, False),  # correct answer
        (True, True),  # false abstention
        (False, True),  # correct abstention
        (False, False),  # hallucination
        (False, True),  # correct abstention
    ]
    m = abstention_metrics(pairs)
    assert m.accuracy == pytest.approx(3 / 5)
    assert m.precision == pytest.approx(2 / 3)
    assert m.recall == pytest.approx(2 / 3)
    assert m.false_abstention_rate == pytest.approx(1 / 2)
    empty = abstention_metrics([])
    assert (empty.accuracy, empty.false_abstention_rate) == (1.0, 0.0)


def test_lexical_support() -> None:
    passage = "Refunds are returned to the original payment method within 10 business days."
    assert lexical_support("Refunds return within 10 business days", [passage]) == pytest.approx(
        5 / 6
    )
    assert lexical_support("Shipping is free worldwide", [passage]) == 0.0
    assert lexical_support("The of and", [passage]) == 1.0  # nothing to support


PASSAGES = {"billing:c0000": "Refunds are returned to the original payment method."}


def test_lexical_groundedness_per_sentence() -> None:
    answer, _ = verify_answer(
        "Refunds go to the original payment method [billing:c0000]. "
        "Shipping is free worldwide [billing:c0000].",
        PASSAGES.keys(),
    )
    g = lexical_groundedness(answer, PASSAGES, threshold=0.6)
    assert g.per_sentence == (True, False)
    assert g.score == 0.5


def test_parse_verdicts() -> None:
    assert parse_verdicts("Sure: [true, false]", 2) == (True, False)
    assert parse_verdicts("[true]", 2) is None
    assert parse_verdicts("[1, 0]", 2) is None
    assert parse_verdicts("no json here", 1) is None


async def test_llm_judge_and_fallback() -> None:
    answer, _ = verify_answer(
        "Refunds go to the original payment method [billing:c0000].", PASSAGES
    )
    judged = await judge_groundedness(answer, PASSAGES, ScriptedLLM(["[false]"]), 0.6)
    assert (judged.score, judged.method) == (0.0, "llm_judge")
    fallback = await judge_groundedness(answer, PASSAGES, ScriptedLLM(["I think so"]), 0.6)
    assert (fallback.score, fallback.method) == (1.0, "lexical_fallback")


def test_any_listed_place_satisfies_a_fact() -> None:
    table = chunk("plans", 0, 0, 100)
    detail = chunk("alerts", 0, 0, 100)
    fact = [("alerts", (10, 60)), ("plans", (20, 70))]  # stated on two pages
    assert evidence_ranks([table, detail], [fact]) == [1]
    assert relevant_ranks([table, detail], [fact]) == [1, 2]
    assert evidence_ranks([chunk("other", 0, 0, 100)], [fact]) == [None]


def test_contains_any_alternatives() -> None:
    assert contains_any("Limit is 1200 per minute", "1,200|1200")
    assert contains_any("ROTATED EVERY 90 DAYS", "90 days")
    assert not contains_any("600 per minute", "1,200|1200")
    assert not contains_any("anything", " | ")
