"""Evaluation runner + figure generation for the reports (matplotlib)."""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from .config import Paths, load_config
from .evaluation import evaluate_variants
from .logger import get_logger
from .model import Recommender
from .preprocessing import load_and_build

log = get_logger(__name__)
RED, DARK, GREY, BLUE, GOLD = "#E50914", "#1F2430", "#8A93A5", "#2F6FED", "#F5A623"


def _variants(cfg: dict) -> dict:
    base = cfg["features"]
    def f(**kw):
        d = deepcopy(base); d.update(kw); return d
    return {
        "Count (original notebook)": {"features": f(vectorizer="count")},
        "TF-IDF (default)": {"features": f(vectorizer="tfidf")},
        "TF-IDF + bigrams": {"features": f(vectorizer="tfidf", ngram_range=[1, 2], max_features=10000)},
        "TF-IDF + quality 0.2": {"features": f(vectorizer="tfidf"), "quality_weight": 0.2},
    }


def run_evaluation(config_path: str | None = None) -> dict:
    cfg = load_config(config_path)
    paths = Paths.from_config(cfg)
    catalog, _ = load_and_build(paths, cfg["features"]["top_cast"], cfg["features"]["stem"])
    res = evaluate_variants(catalog, _variants(cfg), k=cfg["model"]["top_k_default"])
    paths.reports_dir.mkdir(exist_ok=True)
    (paths.reports_dir / "metrics.json").write_text(json.dumps(res, indent=2))
    log.info("Metrics written to %s", paths.reports_dir / "metrics.json")
    return res


def _style(plt):
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": GREY, "axes.labelcolor": DARK, "xtick.color": DARK,
                         "ytick.color": DARK, "axes.titleweight": "bold", "axes.titlesize": 12})


def make_figures(config_path: str | None = None) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    from sklearn.decomposition import TruncatedSVD

    _style(plt)
    cfg = load_config(config_path)
    paths = Paths.from_config(cfg)
    out = paths.reports_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    rec = Recommender.load(paths.artifacts_dir)
    cat = rec.catalog

    # 1 - genres ---------------------------------------------------------------
    g = cat["genres"].explode().value_counts().head(12)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(g.index, g.values, color=RED)
    for i, v in enumerate(g.values):
        ax.text(v + 15, i, f"{v:,}", va="center", fontsize=8, color=DARK)
    ax.set_title("Top 12 genres in the catalog"); ax.set_xlabel("Number of movies")
    fig.tight_layout(); fig.savefig(out / "fig_genres.png", dpi=170); plt.close(fig)

    # 2 - years -----------------------------------------------------------------
    dec = (cat["year"].dropna() // 10 * 10).astype(int).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(dec.index.astype(str) + "s", dec.values, color=BLUE)
    ax.set_title("Movies per decade"); ax.set_ylabel("Number of movies")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout(); fig.savefig(out / "fig_decades.png", dpi=170); plt.close(fig)

    # 3 - ratings ----------------------------------------------------------------
    r = cat.loc[cat["vote_count"] >= 50, "vote_average"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(r, bins=30, color=GOLD, edgecolor="white")
    ax.axvline(r.median(), color=DARK, ls="--", lw=1)
    ax.text(r.median() + 0.05, ax.get_ylim()[1] * 0.9, f"median {r.median():.1f}", fontsize=9)
    ax.set_title("Average rating (movies with >= 50 votes)"); ax.set_xlabel("TMDB vote average")
    fig.tight_layout(); fig.savefig(out / "fig_ratings.png", dpi=170); plt.close(fig)

    # 4 - similarity distribution ---------------------------------------------------
    rng = np.random.default_rng(1)
    idx = rng.choice(len(cat), 600, replace=False)
    top1, top5 = [], []
    for i in idx:
        s, _ = rec.scores_for([i]); s[i] = -1
        srt = np.sort(s)[::-1]; top1.append(srt[0]); top5.append(srt[4])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(top1, bins=30, alpha=.85, color=RED, label="best match (rank 1)")
    ax.hist(top5, bins=30, alpha=.7, color=GREY, label="rank 5")
    ax.set_title("Cosine similarity of the recommendations (600 random queries)")
    ax.set_xlabel("Cosine similarity"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(out / "fig_similarity.png", dpi=170); plt.close(fig)

    # 5 - 2D map -------------------------------------------------------------------------
    xy = TruncatedSVD(2, random_state=0).fit_transform(rec.X)
    top_g = cat["primary_genre"].value_counts().head(6).index.tolist()
    pal = [RED, BLUE, GOLD, "#1BA784", "#8E44AD", "#E67E22"]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(xy[:, 0], xy[:, 1], s=4, c="#D5D9E0", label="other")
    for gname, c in zip(top_g, pal):
        m = (cat["primary_genre"] == gname).to_numpy()
        ax.scatter(xy[m, 0], xy[m, 1], s=7, c=c, label=gname, alpha=.8)
    ax.set_title("Movie map: 2-D projection of the TF-IDF space (SVD)")
    ax.set_xlabel("component 1"); ax.set_ylabel("component 2"); ax.legend(frameon=False, fontsize=8, markerscale=2)
    fig.tight_layout(); fig.savefig(out / "fig_map.png", dpi=170); plt.close(fig)

    # 6 - model comparison -------------------------------------------------------------------
    mpath = paths.reports_dir / "metrics.json"
    if mpath.exists():
        res = json.loads(mpath.read_text())
        names = list(res)
        panels = [("genre_hit", "Genre hit rate"), ("same_company", "Shares a production company"),
                  ("coverage", "Catalog coverage"), ("mean_rating", "Mean rating of recommendations")]
        fig, axs = plt.subplots(1, 4, figsize=(12, 3.8), sharey=False)
        cols = [GREY, RED, BLUE, GOLD, "#C9CED8"]
        for ax, (key, title) in zip(axs, panels):
            vals = [res[n][key] for n in names]
            ax.bar(range(len(names)), vals, color=cols[:len(names)])
            ax.set_xticks(range(len(names))); ax.set_xticklabels(["Count", "TF-IDF", "+bigr.", "+qual.", "random"], rotation=35, ha="right", fontsize=8)
            ax.set_title(title, fontsize=10)
            for i, v in enumerate(vals):
                ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
        fig.tight_layout(); fig.savefig(out / "fig_models.png", dpi=170); plt.close(fig)

    # 7 - footprint ----------------------------------------------------------------------------
    n = len(cat)
    old_mb = (184781252 + 2235270) / 1e6          # similarity.pkl + movie_list.pkl shipped with the original project
    new_mb = sum(f.stat().st_size for f in paths.artifacts_dir.glob("*") if f.is_file()) / 1e6
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.bar(["Original\n(N x N similarity\n+ movie list)", "This project\n(sparse matrix\n+ catalog + meta)"], [old_mb, new_mb], color=[GREY, RED])
    for i, v in enumerate([old_mb, new_mb]):
        ax.text(i, v, f"{v:.1f} MB", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Model artifact size (MB)"); ax.set_title("Artifact footprint")
    fig.tight_layout(); fig.savefig(out / "fig_footprint.png", dpi=170); plt.close(fig)

    # 8 - architecture diagram --------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11, 3.4)); ax.axis("off"); ax.set_xlim(0, 11); ax.set_ylim(0, 3.4)
    boxes = [("TMDB CSVs\n(movies,\ncredits)", GREY), ("Ingestion &\nvalidation", BLUE),
             ("Cleaning &\nfeature text\n(tags)", BLUE), ("TF-IDF\nvectoriser", BLUE),
             ("Sparse matrix\n+ catalog\n(artifacts/)", RED), ("Recommender\n(cosine top-k)", RED),
             ("Streamlit app\n/ CLI", DARK)]
    w, gap = 1.3, 0.3
    for i, (t, c) in enumerate(boxes):
        x = 0.1 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 1.0), w, 1.3, boxstyle="round,pad=0.03", fc=c, ec="none"))
        ax.text(x + w / 2, 1.65, t, ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        if i < len(boxes) - 1:
            ax.annotate("", xy=(x + w + gap - .02, 1.65), xytext=(x + w + .02, 1.65),
                        arrowprops=dict(arrowstyle="->", color=DARK, lw=1.5))
    ax.text(0.1, 0.45, "Training pipeline (offline, ~10 s)", fontsize=9, color=BLUE, fontweight="bold")
    ax.text(5.9, 0.45, "Serving (online, ~3 ms per query)", fontsize=9, color=RED, fontweight="bold")
    fig.savefig(out / "fig_architecture.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    # 9 - annotated schematic of the app's Recommend tab (real model output) --------------------
    recs = rec.recommend(["Spider-Man 2"], k=5)
    fig, ax = plt.subplots(figsize=(11, 5.6)); ax.axis("off"); ax.set_xlim(0, 11); ax.set_ylim(0, 5.6)
    ax.add_patch(FancyBboxPatch((0.05, 0.05), 10.9, 5.5, boxstyle="round,pad=0.02", fc="#0F1115", ec=GREY))
    ax.add_patch(FancyBboxPatch((0.15, 0.15), 2.0, 5.3, boxstyle="round,pad=0.02", fc="#1A1D24", ec="none"))
    ax.text(0.3, 5.1, "Settings", color="white", fontsize=10, fontweight="bold")
    for y, t in ((4.4, "Number of recommendations  [ 5 ]"), (3.6, "Quality boost  [ 0.0 ]"), (2.2, "Retrain model")):
        ax.add_patch(FancyBboxPatch((0.3, y - 0.2), 1.7, 0.45, boxstyle="round,pad=0.02", fc="#2A2F3A", ec="none"))
        ax.text(0.38, y, t, color="#DDD", fontsize=6.5, va="center")
    ax.text(2.5, 5.1, "Movie Recommender", color="white", fontsize=14, fontweight="bold")
    ax.text(2.5, 4.75, "Recommend  |  Catalog dashboard  |  Model quality", color=RED, fontsize=8)
    ax.add_patch(FancyBboxPatch((2.5, 4.05), 8.2, 0.45, boxstyle="round,pad=0.02", fc="#2A2F3A", ec="none"))
    ax.text(2.6, 4.28, "Spider-Man 2  x      (type to search and add up to 5 movies)", color="#DDD", fontsize=8, va="center")
    for i, r in enumerate(recs):
        x = 2.5 + i * 1.65
        ax.add_patch(FancyBboxPatch((x, 1.2), 1.5, 2.55, boxstyle="round,pad=0.02", fc="#1A1D24", ec="#333"))
        ax.add_patch(FancyBboxPatch((x + 0.1, 2.35), 1.3, 1.25, boxstyle="round,pad=0.02", fc="#2F3542", ec="none"))
        ax.text(x + 0.75, 2.97, "poster\n(optional)", color=GREY, fontsize=6.5, ha="center", va="center")
        ax.text(x + 0.1, 2.15, (r.title[:19] + (f" ({r.year})")) if len(r.title) <= 19 else r.title[:17] + "..",
                color="white", fontsize=6.8, fontweight="bold")
        ax.add_patch(FancyBboxPatch((x + 0.1, 1.82), 1.3, 0.1, boxstyle="round,pad=0", fc="#333", ec="none"))
        ax.add_patch(FancyBboxPatch((x + 0.1, 1.82), 1.3 * min(r.score * 1.4, 1), 0.1, boxstyle="round,pad=0", fc=RED, ec="none"))
        ax.text(x + 0.1, 1.66, f"{r.score:.2f}", color="#DDD", fontsize=6.5)
        ax.text(x + 0.1, 1.42, ", ".join(r.genres[:2]), color=GREY, fontsize=6)
    for n, (x, y) in enumerate([(0.25, 5.3), (2.4, 4.6), (2.4, 3.7), (2.4, 1.05)], 1):
        ax.add_patch(plt.Circle((x, y), 0.15, color=GOLD)); ax.text(x, y, str(n), ha="center", va="center", fontsize=8, fontweight="bold")
    ax.text(2.6, 0.78, "1 Sidebar: number of results, quality boost, retrain     2 Movie picker: type to search, up to 5 titles", color=GOLD, fontsize=7.2)
    ax.text(2.6, 0.5, "3 Result cards: title, year, similarity bar, genres, director, 'Why' terms", color=GOLD, fontsize=7.2)
    ax.text(2.6, 0.22, "4 Expandable table of results with CSV download", color=GOLD, fontsize=7.2)
    fig.savefig(out / "fig_ui_schematic.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    log.info("Figures written to %s", out)
    return out
