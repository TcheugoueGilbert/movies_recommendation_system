# 🎬 Movie Recommender System

A **content-based movie recommender** built on the TMDB 5000 dataset: a reproducible training pipeline, an offline evaluation harness, a CLI and a Streamlit app with a catalog dashboard.

![Architecture](reports/figures/fig_architecture.png)

## Highlights

| | |
|---|---|
| **Catalog** | 4,800 movies, 20 genres, 1916–2017 |
| **Features** | plot overview, genres, keywords, top-3 cast, director → one text document per movie |
| **Model** | stemmed text → TF-IDF (5,000 terms) → cosine similarity, computed on demand |
| **Latency** | ~3 ms per query (single CPU) |
| **Model size** | 7.3 MB (vs. 187 MB for the original full similarity matrix) |
| **Explainable** | every recommendation lists the shared terms that drove it |
| **Multi-movie input** | pick several favourites; the model averages them into one taste profile |
| **Tests** | 25 automated tests (unit, regression, end-to-end, UI smoke test) |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .

movierec train                                        # ~15 s, writes artifacts/
movierec recommend "Spider-Man 2" -k 5                # CLI
streamlit run app/streamlit_app.py                    # web app on http://localhost:8501
```

Optional posters: copy `.env.example`, get a free key at themoviedb.org and export `TMDB_API_KEY`.

## CLI

| Command | What it does |
|---|---|
| `movierec ingest [--download]` | checks for (or downloads) the raw CSVs |
| `movierec train` | ingestion → validation/cleaning → vectorisation → artifacts |
| `movierec recommend "Toy Story" "Finding Nemo" -k 5` | recommendations for one or several titles |
| `movierec evaluate` | offline metrics for 4 model variants → `reports/metrics.json` |
| `movierec report` | regenerates all figures in `reports/figures/` |

## Project layout

```
├── app/streamlit_app.py      # UI: Recommend · Catalog dashboard · Model quality
├── src/movierec/
│   ├── ingestion.py          # stage 0  find / download raw data
│   ├── preprocessing.py      # stage 1  validation, cleaning, "tags" text
│   ├── model.py              # stages 2-3  TF-IDF + Recommender (fit/save/load/recommend)
│   ├── evaluation.py         # offline proxy metrics
│   ├── reporting.py          # evaluation runner + figures
│   ├── posters.py            # optional TMDB poster lookup
│   ├── pipeline.py · cli.py · config.py · logger.py · exceptions.py
├── tests/                    # pytest suite
├── config.yaml               # all tunables
├── data/                     # tmdb_5000_movies.csv, tmdb_5000_credits.csv
├── artifacts/                # trained model (matrix.npz, catalog.json, meta.json)
├── reports/                  # metrics.json, training_report.json, figures/
├── Dockerfile · Makefile · .github/workflows/ci.yml
```

## How it works

1. **Validate & merge** – the two CSVs are checked (schema, unique ids) and merged on the TMDB **id**.
2. **Build a document per movie** – overview words + genres + keywords + 3 lead actors + director. Names are squashed (`Sam Worthington → samworthington`) so a person stays one token; text is lower-cased and Porter-stemmed.
3. **Vectorise** – TF-IDF (sublinear TF, English stop-words, 5,000 terms) → sparse matrix (0.6 % dense).
4. **Recommend** – cosine similarity between the query profile and every movie; the inputs are excluded; the top-k are returned with the terms they share with the query.

## Evaluation (k = 5, all 4,800 movies used as queries)

The dataset has **no user ratings**, so classic accuracy metrics are impossible. Proxy metrics are used; see `src/movierec/evaluation.py` for definitions.

| Variant | Genre hit | Same company | Coverage | Diversity | Mean rating | Latency |
|---|---|---|---|---|---|---|
| Count (original notebook) | **0.89** | 0.074 | 0.84 | 0.75 | 5.97 | 3.0 ms |
| **TF-IDF (default)** | 0.80 | 0.089 | **0.96** | **0.91** | 6.07 | 2.6 ms |
| TF-IDF + bigrams | 0.81 | **0.095** | **0.96** | **0.92** | 6.05 | 3.1 ms |
| TF-IDF + quality boost 0.2 | 0.80 | 0.090 | 0.94 | 0.91 | **6.23** | 3.3 ms |
| Random (floor) | 0.50 | 0.023 | 0.99 | 0.95 | 6.08 | – |

**Reading it honestly:** raw counts match genres more often, because genre words dominate the counts; TF-IDF gives up some genre consistency for far better catalog coverage and more specific matches (shared studio, director, characters). "Genre hit" is optimistic since genres are model inputs. Pick the variant in `config.yaml` (`features.vectorizer`). None of these numbers measure real user satisfaction – that needs an A/B test or rating data.

![Models](reports/figures/fig_models.png)


## Docker

```bash
docker build -t movie-recommender .
docker run -p 8501:8501 -e TMDB_API_KEY=$TMDB_API_KEY movie-recommender
```
> The Dockerfile and CI workflow were written but not executed in the authoring environment (no Docker daemon available).

## Limitations & next steps

- Cold-start friendly but **no personalisation** across sessions; adding ratings would enable hybrid/collaborative filtering.
- Bag-of-words ignores semantics; sentence embeddings are a natural upgrade (compare with `movierec evaluate`).
- Dataset ends in 2017.
- Evaluation is proxy-based (see above).

## License & data

MIT for the code. Data: TMDB 5000 Movie Dataset (check TMDB's terms of use; this product uses the TMDB API but is not endorsed or certified by TMDB).
