import numpy as np

from movierec.evaluation import _Truth, _metrics, top_k_matrix


def test_top_k_excludes_self_and_has_right_shape(tiny_model):
    top = top_k_matrix(tiny_model, k=3)
    assert top.shape == (6, 3)
    assert all(i not in row for i, row in enumerate(top))


def test_metrics_in_valid_ranges(tiny_model, tiny_catalog):
    top = top_k_matrix(tiny_model, k=3)
    m = _metrics(top, _Truth(tiny_catalog), tiny_model.X)
    for key in ("genre_hit", "genre_jaccard", "same_director", "same_company", "coverage", "diversity"):
        assert 0.0 <= m[key] <= 1.0
    assert m["genre_hit"] > 0.3     # tiny set is built so that content ~ genre
