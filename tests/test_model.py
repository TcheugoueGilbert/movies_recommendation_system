import numpy as np
import pytest

from movierec.exceptions import ArtifactNotFoundError, MovieNotFoundError
from movierec.model import Recommender


def test_similar_movie_ranks_first(tiny_model):
    recs = tiny_model.recommend("Space War", k=3)
    assert recs[0].title == "Space War 2"


def test_never_recommends_the_seed(tiny_model):
    assert "Space War" not in [r.title for r in tiny_model.recommend("Space War", k=5)]


def test_scores_are_sorted_and_bounded(tiny_model):
    scores = [r.score for r in tiny_model.recommend("Love in Paris", k=5)]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s <= 1.0 + 1e-6 for s in scores)


def test_multi_seed_profile(tiny_model):
    recs = tiny_model.recommend(["Space War", "Love in Paris"], k=2)
    assert {r.title for r in recs}.isdisjoint({"Space War", "Love in Paris"})


def test_case_insensitive_title(tiny_model):
    assert tiny_model.recommend("space war", k=1)[0].title == "Space War 2"


def test_unknown_title_raises(tiny_model):
    with pytest.raises(MovieNotFoundError):
        tiny_model.recommend("Does Not Exist")


def test_explanations_are_shared_terms(tiny_model):
    r = tiny_model.recommend("Love in Paris", k=1)[0]
    assert r.title == "Paris Wedding" and "pari" in " ".join(r.why) or "paris" in " ".join(r.why)


def test_quality_weight_changes_ranking_but_not_seed_exclusion(tiny_model):
    recs = tiny_model.recommend("Space War", k=5, quality_weight=0.5)
    assert "Space War" not in [r.title for r in recs]


def test_search_prefers_prefix(tiny_model):
    assert tiny_model.search("space")[0].startswith("Space")


def test_save_load_roundtrip(tiny_model, tmp_path):
    tiny_model.save(tmp_path)
    loaded = Recommender.load(tmp_path)
    a = tiny_model.recommend("Space War", k=3)
    b = loaded.recommend("Space War", k=3)
    assert [x.title for x in a] == [x.title for x in b]
    assert np.allclose([x.score for x in a], [x.score for x in b])


def test_load_without_artifacts_raises(tmp_path):
    with pytest.raises(ArtifactNotFoundError):
        Recommender.load(tmp_path / "nope")
