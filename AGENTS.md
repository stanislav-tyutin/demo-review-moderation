# AGENTS.md — trading-view-test-1

## Setup

```bash
pipenv install        # create venv + install deps (Pipfile)
pipenv shell          # activate
cp .env.example .env  # add your OPENROUTER_API_KEY
```

Python 3.14.2, managed via **pipenv** (Pipfile / Pipfile.lock). No `setup.py` or `pyproject.toml` — run scripts directly.

Requires `OPENROUTER_API_KEY` in `.env` for the moderation pipeline.

## Scripts

### Moderation pipeline (root)

| Command | Purpose |
|---|---|
| `python main.py` | Batch moderation — loads `data/external/test_dataset.csv` (300 reviews), processes one by one, compares against ground truth, prints session summary on Ctrl+C |
| `python live.py` | Interactive moderation — prompts for rating + text, runs full pipeline, prints result, loops until Ctrl+C |
| `python evaluate.py` | Train/test split (200 test) on `reviews_with_embeddings.parquet`, runs pipeline on all test reviews, prints accuracy metrics and pipeline statistics → `data/processed/evaluation_results.json` |

### EDA (`src/eda/`)

Run from repo root:

| Command | Purpose |
|---|---|
| `python src/eda/fetch_reviews.py` | Scrape broker review metadata (1 page each) → `data/external/brokers_reviews.json` |
| `python src/eda/download_all_reviews.py` | Scrape **all** review pages per broker → `data/external/all_reviews.json` (paginated, rate-limited) |
| `python src/eda/eda.py` | Stacked-area plot of reviews/day by rating → `data/processed/plots/` (PNG + HTML) |
| `python src/eda/make_embeddings.py` | Sentence-transformers embeddings → `data/processed/reviews_with_embeddings.parquet` |
| `python src/eda/make_embeddings.py --test` | Same, but only 2 batches (1024 reviews) → `*_test.parquet` |
| `python src/eda/knn/dataset_demo.py` | Random review + 10 nearest neighbors (sim > 0.9) with `is_informative` and `categories` |
| `python src/eda/knn/dataset_predict.py` | Random review → predict `is_informative`/`categories` from confident neighbors |
| `python src/eda/knn/predict_user_input.py` | Type review text/rating → embed → predict `is_informative`/`categories` |

`download_all_reviews.py` adds a `broker` field to each review item; the first page also carries a `categories` list per broker.

## Pipeline modules (`src/`)

| Module | Stage |
|---|---|
| `preprocessing.py` | Sanitize → langdetect → embed (768-dim `paraphrase-multilingual-mpnet-base-v2`) |
| `rules.py` | R0 (empty), R1 (trivial positive), R2 (generic positive), R3 (hard violations), R4 (symbol only) |
| `knn.py` | sklearn NearestNeighbors index; confidence=1.0 on exact match or full consensus |
| `few_shots.py` | Merge fixed anchors + moderator feedback + KNN neighbors (≤8 per prompt) |
| `llm.py` | Call 1 (categories) + Call 2 (moderation) via OpenRouter; JSON parsing with retry |
| `router.py` | Confidence routing (auto / auto_with_flag / escalate); derives confidence from `abs(probability - 0.5) * 2` |
| `pipeline.py` | Orchestrates all stages; try/except per step |

## Data layout

```
data/
├── external/
│   ├── all_reviews.json               # full paginated scrape
│   ├── brokers_reviews.json           # metadata scrape (1 page per broker)
│   ├── brokers_list.txt               # 125 broker identifiers
│   └── test_dataset.csv               # 300 reviews for batch testing
├── raw/                               # (empty)
├── processed/
│   ├── reviews_with_embeddings.parquet # 127,479 reviews (768-dim)
│   ├── reviews_with_embeddings_test.parquet
│   ├── evaluation_results.json        # 200-review evaluation output
│   └── plots/
├── few_shots.json                     # 10 call1 + 10 call2 boundary examples
├── moderator_feedback.json            # 4 feedback entries (3 overrides)
.env                                   # OPENROUTER_API_KEY + LLM_MODEL
config.py                              # all constants, env loading
```

## Quirks

- No tests, no linter, no typechecker, no CI.
- `make_embeddings.py` requires GPU memory for the model (`paraphrase-multilingual-mpnet-base-v2`); falls back to CPU if CUDA unavailable.
- EDA uses **kaleido** for static PNG export of Plotly figures.
- Scrapers include hardcoded rate-limit sleeps (2–7s between pages, 15–45s between brokers).
- LLM calls go through OpenRouter; model defaults to `anthropic/claude-3-haiku` (set `LLM_MODEL` in `.env`).