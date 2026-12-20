"""Stages 2-3 - vectorisation and the content-based recommender.

Design choice: instead of materialising the full N x N similarity matrix (184 MB as a
pickle in the original project) we store the *sparse* document-term matrix (~1 MB) and
compute cosine similarity on demand. One query is a sparse mat-vec product (~1 ms).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

from .exceptions import ArtifactNotFoundError, MovieNotFoundError
from .logger import get_logger

log = get_logger(__name__)


def make_vectorizer(kind: str = "tfidf", max_features: int = 5000,
                    ngram_range: Sequence[int] = (1, 1), stop_words: str | None = "english"):
    kw = dict(max_features=max_features, stop_words=stop_words, ngram_range=tuple(ngram_range))
    if kind == "tfidf":
        return TfidfVectorizer(sublinear_tf=True, **kw)
    if kind == "count":
        return CountVectorizer(**kw)
    raise ValueError(f"Unknown vectorizer '{kind}' (use 'tfidf' or 'count')")


@dataclass
class Recommendation:
    movie_id: int
    title: str
    score: float
    year: float | None = None
    genres: list[str] = field(default_factory=list)
    director: list[str] = field(default_factory=list)
    vote_average: float | None = None
    why: list[str] = field(default_factory=list)


class Recommender:
    """Content-based recommender over a movie catalog."""

    def __init__(self, catalog: pd.DataFrame, matrix: sp.csr_matrix, feature_names: list[str],
                 config: dict | None = None):
        self.catalog = catalog.reset_index(drop=True)
        self.X = normalize(matrix.tocsr())          # L2-normalised rows -> dot product == cosine
        self.features = np.asarray(feature_names)
        self.config = config or {}
        self._title_to_idx = {t.lower(): i for i, t in enumerate(self.catalog["title"])}
        self._quality = self._bayesian_quality()

    # ------------------------------------------------------------------ construction
    @classmethod
    def fit(cls, catalog: pd.DataFrame, feat_cfg: dict, model_cfg: dict | None = None) -> "Recommender":
        vec = make_vectorizer(feat_cfg.get("vectorizer", "tfidf"), feat_cfg.get("max_features", 5000),
                              feat_cfg.get("ngram_range", (1, 1)), feat_cfg.get("stop_words", "english"))
        X = vec.fit_transform(catalog["tags"])
        log.info("Document-term matrix: %s, density %.3f%%", X.shape, 100 * X.nnz / np.prod(X.shape))
        return cls(catalog, X, vec.get_feature_names_out().tolist(),
                   {"features": feat_cfg, "model": model_cfg or {}})

    # ------------------------------------------------------------------ persistence
    def save(self, directory: str | Path) -> Path:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        sp.save_npz(d / "matrix.npz", self.X)
        self.catalog.to_json(d / "catalog.json", orient="records", force_ascii=False)
        (d / "meta.json").write_text(json.dumps(
            {"features": self.features.tolist(), "config": self.config, "n_movies": len(self.catalog)}),
            encoding="utf-8")
        log.info("Artifacts saved in %s", d)
        return d

    @classmethod
    def load(cls, directory: str | Path) -> "Recommender":
        d = Path(directory)
        needed = [d / n for n in ("matrix.npz", "catalog.json", "meta.json")]
        if not all(p.exists() for p in needed):
            raise ArtifactNotFoundError(
                f"Model artifacts not found in '{d}'. Train first: `movierec train`.")
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        catalog = pd.read_json(d / "catalog.json", orient="records")
        for col in ("genres", "keywords", "cast", "director", "companies"):
            catalog[col] = catalog[col].apply(list)
        return cls(catalog, sp.load_npz(d / "matrix.npz"), meta["features"], meta.get("config"))

    # ------------------------------------------------------------------ helpers
    def _bayesian_quality(self) -> np.ndarray:
        """IMDb-style weighted rating scaled to [0, 1] (used only if quality_weight > 0)."""
        v = self.catalog["vote_count"].to_numpy(float)
        r = self.catalog["vote_average"].to_numpy(float)
        c = np.average(r, weights=np.maximum(v, 1))
        m = np.percentile(v, 80)
        return ((v / (v + m)) * r + (m / (v + m)) * c) / 10.0

    @property
    def titles(self) -> list[str]:
        return self.catalog["title"].tolist()

    def index_of(self, title: str) -> int:
        i = self._title_to_idx.get(title.strip().lower())
        if i is None:
            raise MovieNotFoundError(f"'{title}' is not in the catalog.")
        return i

    def search(self, query: str, limit: int = 10) -> list[str]:
        q = query.strip().lower()
        hits = [t for t in self.titles if q in t.lower()]
        return sorted(hits, key=lambda t: (not t.lower().startswith(q), len(t)))[:limit]

    def _why(self, seed_vec: sp.csr_matrix, j: int, n: int = 5) -> list[str]:
        prod = seed_vec.multiply(self.X[j]).tocoo()
        if prod.nnz == 0:
            return []
        top = np.argsort(prod.data)[::-1][:n]
        return [str(self.features[prod.col[k]]) for k in top]

    # ------------------------------------------------------------------ recommendation
    def scores_for(self, seed_idx: Sequence[int]) -> np.ndarray:
        """Cosine similarity of every movie to the mean profile of the seed movies."""
        profile = normalize(sp.csr_matrix(self.X[list(seed_idx)].mean(axis=0)))
        return np.asarray((self.X @ profile.T).todense()).ravel(), profile

    def recommend(self, titles: str | Sequence[str], k: int = 5, quality_weight: float | None = None,
                  explain: bool = True) -> list[Recommendation]:
        titles = [titles] if isinstance(titles, str) else list(titles)
        if not titles:
            raise MovieNotFoundError("Provide at least one movie title.")
        seeds = [self.index_of(t) for t in titles]
        sim, profile = self.scores_for(seeds)
        w = quality_weight if quality_weight is not None else self.config.get("model", {}).get("quality_weight", 0.0)
        score = (1 - w) * sim + w * self._quality if w else sim
        score = score.copy()
        score[seeds] = -np.inf                       # never recommend the input movies
        order = np.argsort(score)[::-1][:k]
        out = []
        for j in order:
            row = self.catalog.iloc[j]
            out.append(Recommendation(
                movie_id=int(row.movie_id), title=row.title, score=float(sim[j]),
                year=None if pd.isna(row.year) else int(row.year), genres=list(row.genres),
                director=list(row.director), vote_average=float(row.vote_average),
                why=self._why(profile, j) if explain else []))
        return out
