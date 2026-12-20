"""Offline evaluation.

The TMDB 5000 data contains NO user ratings, so classic accuracy metrics (RMSE, NDCG on
held-out ratings) are impossible. We therefore use *proxy* metrics computed over every
movie used as a query (leave-nothing-out, k = 5):

  Metrics that use signals ALSO present in the features (optimistic, sanity checks):
    genre_hit@k      share of recommendations sharing >= 1 genre with the query
    genre_jaccard@k  mean Jaccard overlap of genre sets
    same_director@k  share of recommendations with the same director

  Metrics on signals NOT used by the model (fairer, harder to game):
    same_language@k  share of recommendations in the same original language
    same_company@k   share sharing >= 1 production company
    year_gap         median |release year difference|

  List-level metrics:
    coverage         fraction of the catalog that appears in at least one top-k list
    diversity        1 - mean pairwise cosine similarity inside a top-k list
    mean_rating      mean TMDB vote_average of recommended movies (popularity bias)
A uniformly random recommender is reported as the floor.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.preprocessing import MultiLabelBinarizer

from .model import Recommender


def _multi_hot(series: pd.Series) -> sp.csr_matrix:
    mlb = MultiLabelBinarizer(sparse_output=True)
    return mlb.fit_transform(series).tocsr().astype(np.float32)


class _Truth:
    """Pre-computed side information used to judge recommendations."""

    def __init__(self, catalog: pd.DataFrame):
        self.G = _multi_hot(catalog["genres"])
        self.C = _multi_hot(catalog["companies"])
        self.lang = catalog["original_language"].to_numpy()
        self.dir = catalog["director"].apply(lambda d: d[0] if d else None).to_numpy(object)
        self.year = catalog["year"].to_numpy(float)
        self.rating = catalog["vote_average"].to_numpy(float)
        self.votes = catalog["vote_count"].to_numpy(float)
        self.gsize = np.asarray(self.G.sum(1)).ravel()


def _metrics(top: np.ndarray, truth: _Truth, X: sp.csr_matrix) -> dict:
    n, k = top.shape
    q = np.repeat(np.arange(n), k)
    r = top.ravel()
    inter = np.asarray(truth.G[q].multiply(truth.G[r]).sum(1)).ravel()
    union = truth.gsize[q] + truth.gsize[r] - inter
    comp = np.asarray(truth.C[q].multiply(truth.C[r]).sum(1)).ravel()
    same_dir = np.array([a is not None and a == b for a, b in zip(truth.dir[q], truth.dir[r])])
    ygap = np.abs(truth.year[q] - truth.year[r])
    div = []
    for row in top:                                   # intra-list diversity
        sub = X[row]
        s = (sub @ sub.T).toarray()
        div.append(1 - (s.sum() - np.trace(s)) / (k * (k - 1)))
    return {
        "genre_hit": float((inter > 0).mean()),
        "genre_jaccard": float(np.where(union > 0, inter / np.maximum(union, 1), 0).mean()),
        "same_director": float(same_dir.mean()),
        "same_language": float((truth.lang[q] == truth.lang[r]).mean()),
        "same_company": float((comp > 0).mean()),
        "year_gap_median": float(np.nanmedian(ygap)),
        "coverage": float(len(np.unique(r)) / n),
        "diversity": float(np.mean(div)),
        "mean_rating": float(np.nanmean(truth.rating[r])),
        "mean_votes": float(np.nanmean(truth.votes[r])),
    }


def top_k_matrix(rec: Recommender, k: int = 5, quality_weight: float = 0.0) -> np.ndarray:
    S = (rec.X @ rec.X.T).toarray().astype(np.float32)
    if quality_weight:
        S = (1 - quality_weight) * S + quality_weight * rec._quality.astype(np.float32)[None, :]
    np.fill_diagonal(S, -np.inf)
    part = np.argpartition(-S, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(S, part, 1), axis=1)
    return np.take_along_axis(part, order, 1)


def latency_ms(rec: Recommender, n: int = 200, k: int = 5, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    titles = [rec.titles[i] for i in rng.choice(len(rec.titles), n, replace=False)]
    t0 = time.perf_counter()
    for t in titles:
        rec.recommend(t, k=k, explain=False)
    return (time.perf_counter() - t0) / n * 1000


def evaluate_variants(catalog: pd.DataFrame, variants: dict[str, dict], k: int = 5, seed: int = 42) -> dict:
    """variants = {name: {"features": {...}, "quality_weight": float}}"""
    truth = _Truth(catalog)
    results: dict[str, dict] = {}
    base_X = None
    for name, spec in variants.items():
        rec = Recommender.fit(catalog, spec["features"])
        base_X = base_X if base_X is not None else rec.X
        top = top_k_matrix(rec, k, spec.get("quality_weight", 0.0))
        m = _metrics(top, truth, rec.X)
        m["latency_ms"] = latency_ms(rec, k=k)
        m["vocab"] = int(len(rec.features))
        results[name] = m
    rng = np.random.default_rng(seed)                 # random floor
    n = len(catalog)
    rand = np.array([rng.choice(np.delete(np.arange(n), i), k, replace=False) for i in range(n)])
    results["random (floor)"] = {**_metrics(rand, truth, base_X), "latency_ms": 0.0, "vocab": 0}
    return results
