"""End-to-end check on the real data (skipped when the CSVs are absent)."""
import pytest

from movierec.config import Paths, load_config
from movierec.model import Recommender
from movierec.preprocessing import load_and_build

CFG = load_config()
PATHS = Paths.from_config(CFG)
pytestmark = pytest.mark.skipif(not PATHS.movies_csv.exists(), reason="TMDB CSVs not available")


@pytest.fixture(scope="module")
def real_model():
    catalog, report = load_and_build(PATHS, CFG["features"]["top_cast"], CFG["features"]["stem"])
    return Recommender.fit(catalog, CFG["features"]), report


def test_catalog_size_and_no_duplicate_ids(real_model):
    rec, report = real_model
    assert report["catalog_rows"] == 4800
    assert rec.catalog["movie_id"].is_unique


def test_franchise_sanity(real_model):
    rec, _ = real_model
    assert rec.recommend("Spider-Man 2", k=3)[0].title in {"Spider-Man 3", "Spider-Man"}
    assert "The Dark Knight" in [r.title for r in rec.recommend("The Dark Knight Rises", k=3)]
