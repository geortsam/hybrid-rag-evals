import pytest

from hybrid_rag.retrieval.fusion import max_rrf_score, reciprocal_rank_fusion


def test_exact_scores_and_order() -> None:
    fused = reciprocal_rank_fusion({"a": ["x", "y"], "b": ["y", "z"]}, k=60)
    assert [f.key for f in fused] == ["y", "x", "z"]
    scores = {f.key: f.score for f in fused}
    assert scores["y"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["x"] == pytest.approx(1 / 61)
    assert scores["z"] == pytest.approx(1 / 62)


def test_ranks_are_recorded_per_source() -> None:
    fused = {f.key: f for f in reciprocal_rank_fusion({"a": ["x", "y"], "b": ["y"]})}
    assert fused["x"].ranks == {"a": 1}
    assert fused["y"].ranks == {"a": 2, "b": 1}


def test_duplicates_count_once_and_do_not_shift_ranks() -> None:
    fused = {f.key: f for f in reciprocal_rank_fusion({"a": ["x", "x", "y"]}, k=1)}
    assert fused["x"].score == pytest.approx(1 / 2)
    assert fused["y"].ranks == {"a": 2}


def test_weights_scale_contributions() -> None:
    fused = reciprocal_rank_fusion(
        {"dense": ["d"], "lexical": ["l"]}, k=10, weights={"dense": 1.0, "lexical": 3.0}
    )
    assert [f.key for f in fused] == ["l", "d"]
    assert fused[0].score == pytest.approx(3 / 11)


def test_ties_are_broken_deterministically_by_first_appearance() -> None:
    fused = reciprocal_rank_fusion({"a": ["p"], "b": ["q"]})
    assert [f.key for f in fused] == ["p", "q"]
    fused = reciprocal_rank_fusion({"b": ["q"], "a": ["p"]})
    assert [f.key for f in fused] == ["q", "p"]


def test_consensus_beats_single_source_at_same_rank() -> None:
    for r in range(1, 20):
        pad = [f"pad{i}" for i in range(r - 1)]
        fused = reciprocal_rank_fusion({"a": [*pad, "both", "solo"], "b": [*pad, "both"]})
        order = [f.key for f in fused]
        assert order.index("both") < order.index("solo")


def test_empty_and_validation() -> None:
    assert reciprocal_rank_fusion({}) == []
    assert reciprocal_rank_fusion({"a": [], "b": []}) == []
    with pytest.raises(ValueError, match="k must be"):
        reciprocal_rank_fusion({"a": ["x"]}, k=0)
    with pytest.raises(ValueError, match="unknown sources"):
        reciprocal_rank_fusion({"a": ["x"]}, weights={"b": 1.0})
    with pytest.raises(ValueError, match="positive"):
        reciprocal_rank_fusion({"a": ["x"]}, weights={"a": 0.0})


def test_max_rrf_score_normalises_top_item_to_one() -> None:
    weights = {"a": 1.0, "b": 2.0}
    fused = reciprocal_rank_fusion({"a": ["x"], "b": ["x"]}, k=60, weights=weights)
    assert fused[0].score / max_rrf_score(60, weights) == pytest.approx(1.0)
