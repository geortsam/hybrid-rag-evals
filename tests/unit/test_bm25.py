import math

import pytest

from hybrid_rag.storage.bm25 import BM25Index


@pytest.fixture
def index() -> BM25Index:
    idx = BM25Index()
    idx.add("d1", "apple banana")
    idx.add("d2", "apple apple cherry")
    idx.add("d3", "cherry")
    return idx


def test_scores_match_hand_computation(index: BM25Index) -> None:
    idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
    # avgdl = 2; d1: tf=1, dl=2 -> 1*2.2/(1+1.2) ; d2: tf=2, dl=3 -> 2*2.2/(2+1.2*1.375)
    expected = {"d1": idf * 2.2 / 2.2, "d2": idf * 4.4 / (2 + 1.65)}
    results = dict(index.search("apple", 10))
    assert results == pytest.approx(expected)
    assert [k for k, _ in index.search("apple", 10)] == ["d2", "d1"]


def test_rare_terms_weigh_more(index: BM25Index) -> None:
    assert index.idf("banana") > index.idf("apple")
    assert index.search("banana cherry", 1)[0][0] == "d1"


def test_query_is_case_insensitive_and_deduplicated(index: BM25Index) -> None:
    assert index.search("APPLE", 10) == index.search("apple apple apple", 10)


def test_no_match_returns_empty(index: BM25Index) -> None:
    assert index.search("durian", 10) == []
    assert index.search("", 10) == []
    assert index.search("apple", 0) == []


def test_remove_and_replace_keep_statistics_consistent(index: BM25Index) -> None:
    index.remove("d2")
    assert len(index) == 2
    assert [k for k, _ in index.search("apple", 10)] == ["d1"]
    index.add("d1", "cherry only")  # replace
    assert index.search("apple", 10) == []
    assert index.search("banana", 10) == []
    fresh = BM25Index()
    fresh.add("d3", "cherry")
    fresh.add("d1", "cherry only")
    assert dict(index.search("cherry", 10)) == pytest.approx(dict(fresh.search("cherry", 10)))


def test_allow_filter(index: BM25Index) -> None:
    assert [k for k, _ in index.search("apple", 10, allow=lambda k: k != "d2")] == ["d1"]


def test_parameter_validation() -> None:
    with pytest.raises(ValueError, match="k1"):
        BM25Index(k1=-1)
    with pytest.raises(ValueError, match="k1"):
        BM25Index(b=1.5)
