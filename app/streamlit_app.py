"""Streamlit app: recommendations, catalog dashboard and model-quality tab.

Run:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from movierec.config import Paths, load_config          # noqa: E402
from movierec.exceptions import ArtifactNotFoundError    # noqa: E402
from movierec.model import Recommender                   # noqa: E402
from movierec.pipeline import run_training               # noqa: E402
from movierec.posters import poster_for                  # noqa: E402

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")

CFG = load_config()
PATHS = Paths.from_config(CFG)


@st.cache_resource(show_spinner="Loading model…")
def get_model() -> Recommender:
    return Recommender.load(PATHS.artifacts_dir)


@st.cache_data(show_spinner=False)
def cached_poster(movie_id: int) -> str | None:
    return poster_for(movie_id, CFG["poster"])


def similarity_badge(score: float) -> str:
    return "🟢 strong" if score >= 0.35 else "🟡 moderate" if score >= 0.2 else "⚪ loose"


# ----------------------------------------------------------------------------- model loading
try:
    rec = get_model()
except ArtifactNotFoundError:
    st.title("🎬 Movie Recommender")
    st.warning("The model has not been trained yet.")
    if st.button("Train now (about 15 seconds)", type="primary"):
        with st.spinner("Training…"):
            run_training()
        st.cache_resource.clear()
        st.rerun()
    st.stop()

cat = rec.catalog

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    k = st.slider("Number of recommendations", 3, 12, 5)
    qw = st.slider("Quality boost", 0.0, 0.5, 0.0, 0.05,
                   help="0 = purely content-based. Higher values favour well-rated movies.")
    st.divider()
    st.caption("Posters appear when the TMDB_API_KEY environment variable is set.")
    if st.button("🔄 Retrain model"):
        with st.spinner("Retraining…"):
            run_training()
        st.cache_resource.clear()
        st.success("Training completed.")
        st.rerun()

st.title("🎬 Movie Recommender")
st.caption("Content-based recommendations from plot, genres, keywords, cast and director "
           f"· {len(cat):,} movies")

tab_rec, tab_dash, tab_quality = st.tabs(["Recommend", "Catalog dashboard", "Model quality"])

# ----------------------------------------------------------------------------- tab 1
with tab_rec:
    default = ["Spider-Man 2"] if "Spider-Man 2" in rec.titles else rec.titles[:1]
    picked = st.multiselect("Pick one or more movies you like (type to search)", rec.titles,
                            default=default, max_selections=5)
    if not picked:
        st.info("Select at least one movie to get recommendations.")
    else:
        results = rec.recommend(picked, k=k, quality_weight=qw)
        cols = st.columns(min(len(results), 5))
        for i, r in enumerate(results):
            with cols[i % len(cols)]:
                url = cached_poster(r.movie_id)
                if url:
                    st.image(url, use_container_width=True)
                st.markdown(f"**{r.title}**" + (f" ({r.year})" if r.year else ""))
                st.progress(min(max(r.score, 0.0), 1.0), text=f"{r.score:.2f} · {similarity_badge(r.score)}")
                st.caption(" · ".join(r.genres[:3]) + (f" — dir. {r.director[0]}" if r.director else ""))
                if r.why:
                    st.caption("Why: " + ", ".join(r.why[:4]))
        df = pd.DataFrame([{"title": r.title, "year": r.year, "similarity": round(r.score, 3),
                            "genres": ", ".join(r.genres), "director": ", ".join(r.director),
                            "rating": r.vote_average} for r in results])
        with st.expander("Results as a table"):
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.download_button("Download CSV", df.to_csv(index=False), "recommendations.csv", "text/csv")

# ----------------------------------------------------------------------------- tab 2
with tab_dash:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Movies", f"{len(cat):,}")
    c2.metric("Distinct genres", cat["genres"].explode().nunique())
    c3.metric("Years covered", f"{int(cat['year'].min())}–{int(cat['year'].max())}")
    c4.metric("Vocabulary", f"{len(rec.features):,} terms")
    left, right = st.columns(2)
    with left:
        st.subheader("Top genres")
        st.bar_chart(cat["genres"].explode().value_counts().head(12))
    with right:
        st.subheader("Movies per decade")
        st.bar_chart((cat["year"].dropna() // 10 * 10).astype(int).value_counts().sort_index())
    left, right = st.columns(2)
    with left:
        st.subheader("Most frequent directors")
        d = cat["director"].explode().dropna().value_counts().head(10)
        st.bar_chart(d)
    with right:
        st.subheader("Rating distribution (≥ 50 votes)")
        r = cat.loc[cat["vote_count"] >= 50, "vote_average"].round(1).value_counts().sort_index()
        st.bar_chart(r)
    st.subheader("Browse the catalog")
    genre = st.selectbox("Filter by genre", ["All"] + sorted(cat["genres"].explode().dropna().unique()))
    view = cat if genre == "All" else cat[cat["genres"].apply(lambda g: genre in g)]
    st.dataframe(view[["title", "year", "vote_average", "vote_count", "primary_genre"]]
                 .sort_values("vote_count", ascending=False), use_container_width=True, hide_index=True)

# ----------------------------------------------------------------------------- tab 3
with tab_quality:
    mpath = PATHS.reports_dir / "metrics.json"
    st.markdown("Offline proxy metrics (no user ratings exist in this dataset). "
                "Re-generate with `movierec evaluate`.")
    if mpath.exists():
        m = pd.DataFrame(json.loads(mpath.read_text())).T
        st.dataframe(m.style.format("{:.3f}", subset=[c for c in m.columns if c not in ("vocab",)]),
                     use_container_width=True)
        fig = PATHS.reports_dir / "figures" / "fig_models.png"
        if fig.exists():
            st.image(str(fig))
    else:
        st.info("Run `movierec evaluate` to produce reports/metrics.json.")
