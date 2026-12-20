"""Stage 1 - validation + cleaning + feature text ("tags") construction."""
from __future__ import annotations

import ast
from functools import lru_cache
from typing import Iterable

import pandas as pd

from .config import Paths
from .exceptions import DataValidationError
from .logger import get_logger

log = get_logger(__name__)

MOVIE_COLS = ["id", "title", "overview", "genres", "keywords", "release_date",
              "vote_average", "vote_count", "popularity", "original_language",
              "production_companies", "runtime"]
CREDIT_COLS = ["movie_id", "title", "cast", "crew"]


# ----------------------------------------------------------------------------- parsing helpers
def _loads(text) -> list:
    """Safely parse the JSON-like strings used by TMDB (returns [] on failure)."""
    if not isinstance(text, str):
        return []
    try:
        value = ast.literal_eval(text)
        return value if isinstance(value, list) else []
    except (ValueError, SyntaxError):
        return []


def names(text) -> list[str]:
    return [d["name"] for d in _loads(text) if "name" in d]


def top_cast(text, n: int = 3) -> list[str]:
    return [d["name"] for d in _loads(text)[:n] if "name" in d]


def director(text) -> list[str]:
    for d in _loads(text):
        if d.get("job") == "Director":
            return [d["name"]]
    return []


def squash(tokens: Iterable[str]) -> list[str]:
    """'Sam Worthington' -> 'samworthington' so a person/keyword stays ONE token."""
    return [t.replace(" ", "").lower() for t in tokens]


@lru_cache(maxsize=1)
def _stemmer():
    from nltk.stem import PorterStemmer
    return PorterStemmer()


def stem_text(text: str) -> str:
    ps = _stemmer()
    return " ".join(ps.stem(w) for w in text.split())


# ----------------------------------------------------------------------------- validation
def validate_raw(movies: pd.DataFrame, credits: pd.DataFrame) -> dict:
    """Schema + integrity checks. Returns a small report dict, raises on fatal issues."""
    for name, df, cols in (("movies", movies, MOVIE_COLS), ("credits", credits, CREDIT_COLS)):
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise DataValidationError(f"{name} CSV is missing columns: {missing}")
    if not movies["id"].is_unique or not credits["movie_id"].is_unique:
        raise DataValidationError("Duplicate TMDB ids found - ids must be unique.")
    orphan = set(movies["id"]) ^ set(credits["movie_id"])
    report = {
        "movies_rows": int(len(movies)),
        "credits_rows": int(len(credits)),
        "ids_without_match": int(len(orphan)),
        "duplicate_titles": int(movies["title"].duplicated().sum()),
        "missing_overview": int(movies["overview"].isna().sum()),
    }
    log.info("Validation report: %s", report)
    return report


# ----------------------------------------------------------------------------- main transform
def build_catalog(movies: pd.DataFrame, credits: pd.DataFrame, n_cast: int = 3,
                  stem: bool = True) -> pd.DataFrame:
    """Merge on the TMDB id and build one text document ("tags") per movie.

    NOTE: the original notebook merged on *title*, which silently duplicated 6 rows
    (3 titles are shared by two different films). Merging on the unique id fixes it.
    """
    df = movies[MOVIE_COLS].merge(credits[["movie_id", "cast", "crew"]],
                                  left_on="id", right_on="movie_id", how="inner")
    df = df.drop(columns="movie_id").rename(columns={"id": "movie_id"})
    n0 = len(df)
    df = df.dropna(subset=["overview"]).reset_index(drop=True)
    log.info("Dropped %d row(s) without overview", n0 - len(df))

    df["genres_l"] = df["genres"].apply(names)
    df["keywords_l"] = df["keywords"].apply(names)
    df["cast_l"] = df["cast"].apply(lambda t: top_cast(t, n_cast))
    df["director_l"] = df["crew"].apply(director)
    df["companies_l"] = df["production_companies"].apply(names)

    overview_tokens = df["overview"].str.lower().str.split()
    tags = (overview_tokens + df["genres_l"].apply(squash) + df["keywords_l"].apply(squash)
            + df["cast_l"].apply(squash) + df["director_l"].apply(squash))
    df["tags"] = tags.apply(" ".join)
    if stem:
        df["tags"] = df["tags"].apply(stem_text)

    df["year"] = pd.to_datetime(df["release_date"], errors="coerce").dt.year
    df["primary_genre"] = df["genres_l"].apply(lambda g: g[0] if g else "Unknown")
    keep = ["movie_id", "title", "tags", "overview", "year", "vote_average", "vote_count",
            "popularity", "original_language", "runtime", "genres_l", "keywords_l",
            "cast_l", "director_l", "companies_l", "primary_genre"]
    out = df[keep].rename(columns={"genres_l": "genres", "keywords_l": "keywords",
                                   "cast_l": "cast", "director_l": "director",
                                   "companies_l": "companies"})
    log.info("Catalog built: %d movies", len(out))
    return out


def load_and_build(paths: Paths, n_cast: int = 3, stem: bool = True) -> tuple[pd.DataFrame, dict]:
    movies = pd.read_csv(paths.movies_csv)
    credits = pd.read_csv(paths.credits_csv)
    report = validate_raw(movies, credits)
    catalog = build_catalog(movies, credits, n_cast=n_cast, stem=stem)
    report["catalog_rows"] = int(len(catalog))
    return catalog, report
