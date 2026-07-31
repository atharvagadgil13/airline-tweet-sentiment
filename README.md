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
| Clean | `src/clean.py` | Reverses label injection; strips handles, URLs, mentions; derives true carrier; deduplicates; drops non-English |
| Embed | `src/embed.py` | Encodes cleaned text with `all-MiniLM-L6-v2` (384-dim, L2-normalised); caches `.npy` to `artifacts/` |
| Reduce | `src/reduce.py` | PCA to 30 components (44.8% variance explained) |
| Cluster | `src/cluster.py` | KMeans k-sweep (k=2..20), final fit at k=11 |
| Label | `src/label.py` | Per-cluster LLM labelling via Anthropic API with class-based TF-IDF distinctive terms |
| Evaluate | `src/evaluate.py` | *(not yet implemented)* Validation against held-out labels |

## Critical data fix: label injection

The source dataset had `negativereason` category strings find-and-replaced
into the `text` column, creating **label leakage** — the ground-truth
validation label was inside the model input. Three categories were injected:

| Injected string | Rows affected | Example mangling |
|---|---|---|
| `Cancelled Flight` | 1,020 | `cancelled` became `Cancelled Flightled` |
| `Late Flight` | 451 | `later` became `Late Flightr` |
| `Flight Booking Problems` | 145 | `rebook` became `reFlight Booking Problems` |

**1,552 unique rows** were repaired via 28 reversal patterns in
`undo_label_injection()`, applied before all other cleaning steps. An
assertion verifies zero leakage remains after cleaning.

## Data cleaning details

Starting from 14,640 raw tweets (from `reports/cleaning_steps.csv`):

| Step | Rows before | Rows after | Dropped |
|------|-------------|------------|---------|
| Undo label injection | 14,640 | 14,640 | 0 (1,552 repaired in-place) |
| Derive airline + fallback | 14,640 | 14,636 | 4 |
| Min 15 chars | 14,636 | 14,220 | 416 |
| Min 3 words | 14,220 | 14,182 | 38 |
| Deduplicate (normalised) | 14,182 | 13,903 | 279 |
| Language filter (drop non-English) | 13,903 | 13,884 | 19 |

**Final cleaned dataset: 13,884 rows.**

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
  drops tweets *confidently* detected as non-English (19 rows: 12 Yoruba,
  3 Tagalog, 2 Welsh, 1 Italian, 1 Tsonga).

## Embedding & dimensionality reduction

- **Model:** `sentence-transformers/all-MiniLM-L6-v2` — 384-dim embeddings,
  L2-normalised.
- **PCA:** Reduced from 384 to **30 components** (44.8% variance explained).

The choice of 30 components was made via an ablation study
(`scripts/ablate_components.py`) testing 30, 50, 100, and 244 components.
30 components produced the highest silhouette score at every value of k tested.

## Cluster selection

KMeans was swept across k=2 to k=20 on the 30-component projection
(post-leakage-fix):

![k-selection plot](reports/k_selection.png)

| k | Inertia | Silhouette |
|---|---------|------------|
| 2 | 4,592 | **0.0931** |
| 3 | 4,395 | 0.0801 |
| 4 | 4,248 | 0.0798 |
| 5 | 4,125 | 0.0649 |
| 6 | 4,025 | 0.0637 |
| 7 | 3,929 | 0.0641 |
| 8 | 3,842 | 0.0668 |
| 9 | 3,766 | 0.0700 |
| 10 | 3,704 | 0.0686 |
| 11 | 3,652 | 0.0678 |
| **12** | **3,597** | **0.0724** |
| 13 | 3,550 | 0.0711 |
| 14 | 3,514 | 0.0707 |
| 15 | 3,476 | 0.0722 |
| 16 | 3,442 | 0.0711 |
| 17 | 3,408 | 0.0705 |
| 18 | 3,384 | 0.0704 |
| 19 | 3,353 | 0.0686 |
| 20 | 3,328 | 0.0680 |

The label leakage fix flattened the silhouette curve — the injected category
strings were artificially inflating cluster separation. k=2 dropped from
0.0976 to 0.0931, and the secondary peak shifted from k=11 to k=12 (0.0724).

`k_final` is currently set to **11**. k re-selection is pending.

## LLM cluster labelling

`src/label.py` labels each cluster by:

1. Gathering the **15 tweets nearest** to the cluster centroid (`text_raw`)
2. A seeded **random sample of 10 other** members (to expose cluster edges)
3. **Top 10 distinctive terms** via class-based TF-IDF (`stop_words="english"`,
   `sublinear_tf=True`, `max_df=0.7`)

The centroid + random tweets are sent to `claude-sonnet-4-6` (temperature 0)
asking for a JSON label, description, and confidence. The distinctive terms
are withheld from the LLM as an independent check. If tweets lack a coherent
theme, the model is instructed to return "Mixed / no clear theme" rather than
inventing a label.

Current distinctive terms (post-leakage-fix, all content words):

| ID | Size | Distinctive terms |
|----|------|-------------------|
| 0 | 1,448 | arriving, 05pm, dpt, txt, deplane, planes |
| 1 | 807 | callback, disconnected, onholdwith, pst, hangs, calls |
| 2 | 1,645 | fleek, fleet, lmao, lauren, bruh, redcarpet |
| 3 | 1,141 | password, mobile, safari, username, iphone, ipad |
| 4 | 974 | bags, handlers, loaded, tag, carry, wet |
| 5 | 1,489 | destinationdragons, utah, south, st, louis, gorgeous |
| 6 | 1,094 | discounts, pricing, license, existing, coach, purchased |
| 7 | 1,139 | dmed, replies, happycustomer, beautiful, sharing, rock |
| 8 | 1,268 | reschedule, shv, canceling, agency, ripoff, rescheduled |
| 9 | 883 | experienced, unprofessional, attitude, worstcustomerserviceever, profits, billions |
| 10 | 1,996 | attendants, planes, airlines, airplanes, smooth, inflight |

Outputs: `reports/cluster_report.md`, `reports/cluster_labels.csv`.

## Diagnostics performed

- **k=2 diagnosis** (`scripts/diagnose_k2.py`): k=2 splits on operational
  disruptions vs customer service interactions, not sentiment polarity.
- **Over-splitting check** (`scripts/centroid_distances.py`): Clusters 0, 2, 9
  (all customer-service variants) appear in the top 5 closest centroid pairs.
  Clusters 6 and 7 (cancellations vs delays) are the closest pair overall.
- **Cluster audits** (`scripts/audit_cluster.py`): Confirmed cluster 5 (old
  labelling) was a residual bucket, not a coherent theme.
- **Label leakage audit** (`scripts/audit_label_leakage.py`): Full scan of all
  10 negativereason categories, mangled forms, and prefix/suffix attachments.

## Project structure

```
Airline-Tweet-Sentiments/
  configs/
    base.yaml                    # all parameters — no magic numbers in code
  data/
    raw/Tweets.csv               # original Kaggle dataset (not committed)
    processed/clean.parquet      # cleaned output
  src/
    __init__.py
    config.py                    # YAML loader + seed setter
    load.py                      # raw CSV loader with assertions
    clean.py                     # text cleaning pipeline + label injection fix
    embed.py                     # sentence-transformer encoding + caching
    reduce.py                    # PCA dimensionality reduction
    cluster.py                   # KMeans sweep + final fit
    label.py                     # LLM cluster labelling + c-TF-IDF terms
  scripts/
    ablate_components.py         # PCA component ablation study
    diagnose_k2.py               # k=2 diagnostic crosstabs
    audit_label_leakage.py       # label injection audit
    audit_cluster.py             # single-cluster deep dive
    centroid_distances.py        # pairwise centroid cosine distances
    quick_tfidf.py               # preview c-TF-IDF terms (no LLM)
  tests/
    test_clean.py                # 53 pytest cases for cleaning functions
  artifacts/                     # cached embeddings, PCA/KMeans models (gitignored)
  reports/
    k_selection.png              # elbow + silhouette plot
    k_sweep.csv                  # full sweep results table
    cleaning_steps.csv           # per-step row counts
    cluster_report.md            # full cluster report with sample tweets
    cluster_labels.csv           # compact cluster label summary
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

For LLM labelling, create a `.env` file in the project root:

```
ANTHROPIC_API_KEY=sk-ant-...
```

## Running the pipeline

Each module is runnable standalone. Run them in order:

```bash
python -m src.load          # validate raw data
python -m src.clean         # clean + write parquet
python -m src.embed         # generate embeddings (cached after first run)
python -m src.reduce        # PCA reduction
python -m src.cluster       # k-sweep + final fit
python -m src.label         # LLM labelling (requires ANTHROPIC_API_KEY)
```

## Running tests

```bash
python -m pytest tests/ -v
```

53 tests covering: label injection reversal (21), handle stripping,
mention/URL/hashtag processing, HTML unescaping, whitespace normalisation,
airline derivation (including Delta/JetBlue mislabel), text cleaning
composition, and clean_dataframe integration.

## Configuration

All parameters live in `configs/base.yaml`. Key settings:

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `seed` | 42 | Global random seed |
| `clean.min_chars` | 15 | Minimum cleaned text length |
| `clean.min_words` | 3 | Minimum word count |
| `clean.label_injection_fixes` | 28 patterns | Reverse label string injection |
| `embed.model_name` | `all-MiniLM-L6-v2` | Sentence-transformer model |
| `reduce.n_components` | 30 | PCA dimensions for clustering |
| `cluster.k_final` | 11 | Final number of clusters |
| `cluster.n_init` | 10 | KMeans initialisations |
| `label.model` | `claude-sonnet-4-6` | LLM for cluster labelling |

## Status

- [x] Data loading and validation
- [x] Text cleaning pipeline
- [x] Label injection fix (1,552 rows repaired)
- [x] Sentence embeddings with caching
- [x] PCA dimensionality reduction (ablation-tested)
- [x] KMeans k-sweep and final fit
- [x] LLM-based cluster labelling with c-TF-IDF
- [x] Cluster diagnostics (k=2 audit, over-splitting check, cluster audits)
- [ ] Re-run LLM labelling on leakage-fixed data
- [ ] Re-select k_final based on post-fix sweep
- [ ] Validation against held-out labels
- [ ] 2-D visualisation scatter plot
