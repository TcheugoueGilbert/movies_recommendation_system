import pandas as pd
import pytest

from movierec import preprocessing as pp
from movierec.exceptions import DataValidationError


def test_names_parses_tmdb_json():
    assert pp.names('[{"id": 1, "name": "Action"}, {"id": 2, "name": "Science Fiction"}]') == ["Action", "Science Fiction"]


def test_names_is_robust_to_garbage():
    assert pp.names("not a list") == []
    assert pp.names(None) == []


def test_top_cast_limits_to_n():
    txt = str([{"name": f"A{i}"} for i in range(6)])
    assert pp.top_cast(txt, 3) == ["A0", "A1", "A2"]


def test_director_only_first_director():
    txt = str([{"job": "Editor", "name": "E"}, {"job": "Director", "name": "D1"}, {"job": "Director", "name": "D2"}])
    assert pp.director(txt) == ["D1"]


def test_squash_keeps_people_as_single_tokens():
    assert pp.squash(["Sam Worthington", "Science Fiction"]) == ["samworthington", "sciencefiction"]


def test_stem_text():
    assert pp.stem_text("running movies") == "run movi"


def _frames(dup_title=False):
    movies = pd.DataFrame({c: [] for c in pp.MOVIE_COLS})
    credits = pd.DataFrame({c: [] for c in pp.CREDIT_COLS})
    return movies, credits


def test_validate_raw_detects_missing_columns():
    movies, credits = _frames()
    with pytest.raises(DataValidationError):
        pp.validate_raw(movies.drop(columns=["overview"]), credits)


def test_build_catalog_merges_on_id_not_title():
    """Regression: merging on title duplicated rows when two films share a title."""
    base = dict(overview="a story", genres='[{"name": "Drama"}]', keywords="[]", release_date="2000-01-01",
                vote_average=6, vote_count=10, popularity=1, original_language="en",
                production_companies="[]", runtime=90)
    movies = pd.DataFrame([{**base, "id": 1, "title": "Same"}, {**base, "id": 2, "title": "Same"}])
    credits = pd.DataFrame([
        {"movie_id": 1, "title": "Same", "cast": '[{"name": "X Y"}]', "crew": '[{"job": "Director", "name": "D"}]'},
        {"movie_id": 2, "title": "Same", "cast": '[{"name": "Z W"}]', "crew": '[{"job": "Director", "name": "E"}]'}])
    cat = pp.build_catalog(movies, credits)
    assert len(cat) == 2
    assert cat["movie_id"].tolist() == [1, 2]
    assert "xy" in cat.loc[0, "tags"]
