import pandas as pd
import pytest

from movierec.model import Recommender

FEATS = {"vectorizer": "tfidf", "max_features": 200, "ngram_range": [1, 1], "stop_words": "english"}


def _row(i, title, tags, genres, director, year=2000, lang="en"):
    return dict(movie_id=i, title=title, tags=tags, overview="", year=year, vote_average=6.0 + i * 0.1,
                vote_count=100 * i, popularity=1.0, original_language=lang, runtime=100,
                genres=genres, keywords=[], cast=[], director=director, companies=["Acme"],
                primary_genre=genres[0])


@pytest.fixture(scope="session")
def tiny_catalog():
    rows = [
        _row(1, "Space War", "space alien war laser star ship galaxy", ["Sci-Fi"], ["Ann"]),
        _row(2, "Space War 2", "space alien war laser star ship sequel", ["Sci-Fi"], ["Ann"]),
        _row(3, "Galaxy Quest", "space alien comedy galaxy ship", ["Sci-Fi", "Comedy"], ["Bob"]),
        _row(4, "Love in Paris", "romance paris love wedding flowers", ["Romance"], ["Cy"]),
        _row(5, "Paris Wedding", "romance paris wedding love family", ["Romance"], ["Cy"]),
        _row(6, "Dark Alley", "crime police detective murder night", ["Crime"], ["Di"]),
    ]
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def tiny_model(tiny_catalog):
    return Recommender.fit(tiny_catalog, FEATS)
