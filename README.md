# Airline Tweet Clustering

Unsupervised theme discovery over 14,640 US airline tweets from the
[Kaggle / Crowdflower "Twitter US Airline Sentiment"](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment)
dataset (17-24 Feb 2015).

The goal is to cluster tweets by **topic** (not sentiment) using modern
sentence embeddings, then label the discovered clusters with an LLM. The
held-out `airline_sentiment` and `negativereason` columns are used only for
validation — never as model input.

## Pipeline

```
raw CSV ─► clean ─► embed ─► PCA ─► KMeans ─► LLM labelling ─► validation
```

| Stage | Module | What it does |
|-------|--------|-------------|
| Load | `src/load.py` | Reads `data/raw/Tweets.csv`, asserts shape (14,640 x 15) and zero nulls in `text`/`airline` |
| Clean | `src/clean.py` | Strips airline @-handles, URLs, mentions; derives true carrier from @-handle (fixes Delta/JetBlue mislabel); deduplicates; drops non-English tweets |
| Embed | `src/embed.py` | Encodes cleaned text with `all-MiniLM-L6-v2` (384-dim, L2-normalised); caches `.npy` to `artifacts/` |
| Reduce | `src/reduce.py` | PCA to 30 components (44.8% variance explained) |
| Cluster | `src/cluster.py` | KMeans k-sweep (k=2..20), final fit at k=11 |
| Label | `src/label.py` | *(not yet implemented)* LLM-based cluster labelling |
| Evaluate | `src/evaluate.py` | *(not yet implemented)* Validation against held-out labels |

## Data cleaning details

Starting from 14,640 raw tweets:

| Filter | Rows after |
|--------|-----------|
| Derive airline + fallback | 14,640 |
| Strip handles, URLs, mentions | 14,640 |
| Min 15 chars | 14,172 |
| Min 3 words | 14,121 |
| Deduplicate (normalised) | 13,902 |
| Drop non-English | 13,886 |

Key decisions:

- **No stopword removal, stemming, or lemmatisation.** Sentence-transformers
  need natural sentences — stripping function words destroys contextual meaning.
- **Airline @-handles are stripped** before embedding so KMeans clusters by
  topic rather than by carrier.
- **The Delta mislabel is fixed.** All 2,222 rows labelled "Delta" in the raw
  CSV are actually tweets to @JetBlue. The pipeline derives the true airline
  from the first @-handle in the tweet text.
- **Language filter is inverted.** Rather than keeping only tweets detected as
  English (which drops short tweets lingua can't classify), the filter only
  drops tweets *confidently* detected as non-English (16 rows).

## Embedding & dimensionality reduction

- **Model:** `sentence-transformers/all-MiniLM-L6-v2` — 384-dim embeddings,
  L2-normalised.
- **PCA:** Reduced from 384 to **30 components** (44.8% variance explained).

The choice of 30 components was made via an ablation study
(`scripts/ablate_components.py`) testing 30, 50, 100, and 244 components.
30 components produced the highest silhouette score at every value of k tested:

| n_components | Variance explained | Best silhouette |
|-------------|-------------------|-----------------|
| 30 | 44.8% | 0.0976 (k=2) |
| 50 | 55.4% | 0.0791 (k=2) |
| 100 | 73.8% | 0.0613 (k=2) |
| 244 | 95.0% | 0.0483 (k=2) |

## Cluster selection

KMeans was swept across k=2 to k=20 on the 30-component projection:

![k-selection plot](reports/k_selection.png)

| k | Inertia | Silhouette |
|---|---------|------------|
| 2 | 4,561 | **0.0976** |
| 3 | 4,371 | 0.0827 |
| 4 | 4,227 | 0.0594 |
| 5 | 4,093 | 0.0654 |
| 6 | 3,992 | 0.0655 |
| 7 | 3,900 | 0.0674 |
| 8 | 3,816 | 0.0685 |
| 9 | 3,743 | 0.0712 |
| 10 | 3,677 | 0.0696 |
| **11** | **3,620** | **0.0738** |
| 12 | 3,569 | 0.0732 |
| 13 | 3,523 | 0.0716 |
| 14 | 3,486 | 0.0710 |
| 15 | 3,451 | 0.0710 |
| 16 | 3,418 | 0.0711 |
| 17 | 3,387 | 0.0701 |
| 18 | 3,356 | 0.0703 |
| 19 | 3,330 | 0.0685 |
| 20 | 3,304 | 0.0690 |

**k=2** has the highest silhouette globally but only splits tweets into
"operational disruptions" vs "customer service interactions" — not granular
enough for theme discovery. A diagnostic (`scripts/diagnose_k2.py`) confirmed
both clusters remain majority-negative (72% vs 57%) and do not correspond to
sentiment polarity.

**k=11** was chosen as the final cluster count — it sits at the secondary
silhouette peak (0.0738) and provides enough granularity for meaningful theme
separation.

Final cluster sizes at k=11:

| Cluster | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---------|---|---|---|---|---|---|---|---|---|---|---|
| Size | 876 | 1,706 | 976 | 978 | 117 | 1,951 | 1,469 | 1,512 | 1,208 | 1,403 | 1,690 |

## Project structure

```
Airline-Tweet-Sentiments/
  configs/
    base.yaml              # all parameters — no magic numbers in code
  data/
    raw/Tweets.csv          # original Kaggle dataset (not committed)
    processed/clean.parquet # cleaned output
  src/
    __init__.py
    config.py               # YAML loader + seed setter
    load.py                 # raw CSV loader with assertions
    clean.py                # text cleaning pipeline
    embed.py                # sentence-transformer encoding + caching
    reduce.py               # PCA dimensionality reduction
    cluster.py              # KMeans sweep + final fit
  scripts/
    ablate_components.py    # PCA component ablation study
    diagnose_k2.py          # k=2 diagnostic crosstabs
  tests/
    test_clean.py           # pytest suite for cleaning functions
  artifacts/                # cached embeddings, PCA/KMeans models (gitignored)
  reports/
    k_selection.png         # elbow + silhouette plot
    k_sweep.csv             # full sweep results table
```

## Setup

```bash
# Python 3.12 recommended (3.14 has compatibility issues with pinned deps)
conda create -p .venv python=3.12 --no-default-packages
conda activate ./.venv

# CPU-only PyTorch (saves ~2 GB vs full CUDA build)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Running the pipeline

Each module is runnable standalone. Run them in order:

```bash
python -m src.load          # validate raw data
python -m src.clean         # clean + write parquet
python -m src.embed         # generate embeddings (cached after first run)
python -m src.reduce        # PCA reduction
python -m src.cluster       # k-sweep + final fit
```

## Running tests

```bash
python -m pytest tests/ -v
```

## Configuration

All parameters live in `configs/base.yaml`. Key settings:

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `seed` | 42 | Global random seed |
| `clean.min_chars` | 15 | Minimum cleaned text length |
| `clean.min_words` | 3 | Minimum word count |
| `embed.model_name` | `all-MiniLM-L6-v2` | Sentence-transformer model |
| `reduce.n_components` | 30 | PCA dimensions for clustering |
| `cluster.k_final` | 11 | Final number of clusters |
| `cluster.n_init` | 10 | KMeans initialisations |

## Status

- [x] Data loading and validation
- [x] Text cleaning pipeline
- [x] Sentence embeddings with caching
- [x] PCA dimensionality reduction (ablation-tested)
- [x] KMeans k-sweep and final fit
- [ ] LLM-based cluster labelling
- [ ] Validation against held-out labels
- [ ] 2-D visualisation scatter plot
