import pytest

from aura_core.memory.fusion import RRF_K, rrf_scores


def test_rrf_scores_counts_ranks_from_one_and_sums_across_lists():
  # Rank 1 is worth 1/(K+1): the off-by-one between the two former copies is what this module was made to end.
  # An item ranked by both lists gets both terms; first-seen order is kept for ties downstream.
  scores = rrf_scores(["a", "b"], ["b", "c"])
  assert list(scores) == ["a", "b", "c"]
  assert scores["a"] == pytest.approx(1 / (RRF_K + 1))
  assert scores["b"] == pytest.approx(1 / (RRF_K + 2) + 1 / (RRF_K + 1))
  assert scores["c"] == pytest.approx(1 / (RRF_K + 2))
  assert max(scores, key=scores.get) == "b"


def test_rrf_scores_empty_and_custom_k():
  assert rrf_scores() == {} and rrf_scores([], []) == {}
  assert rrf_scores(["x"], rrf_k=0) == {"x": 1.0}
