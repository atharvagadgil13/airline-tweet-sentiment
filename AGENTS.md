# Airline Tweet Clustering — agent instructions

Unsupervised theme discovery over 14,640 US airline tweets (Kaggle / Crowdflower
"Twitter US Airline Sentiment", 17–24 Feb 2015).

Pipeline: clean -> sentence embeddings -> PCA -> KMeans -> LLM cluster labeling
-> validation against held-out labels.

## Verified facts about data/raw/Tweets.csv

Do not re-derive these; they have been checked. Do assert them in code.

- Shape: 14,640 rows x 15 columns. No nulls in `text` or `airline`.
- `airline_sentiment`: negative 9,178 (62.7%), neutral 3,099, positive 2,363.
- `negativereason`: 10 categories, 5,462 nulls (only negatives get a reason).
  Customer Service Issue 2,910 / Late Flight 1,665 / Can't Tell 1,190 /
  Cancelled Flight 847 / Lost Luggage 724 / Bad Flight 580 /
  Flight Booking Problems 529 / Flight Attendant Complaints 481 /
  longlines 178 / Damaged Luggage 74.
- **The `airline` column is WRONG for one carrier.** All 2,222 rows labeled
  "Delta" are actually tweets to @JetBlue (2,218 mention jetblue; only 6
  mention @delta). Derive the carrier from the first @handle in `text`
  instead of trusting the column. Never print "Delta" in any output.
- Duplicates: 213 exact `text` matches, 348 after normalizing. Only 4 rows are
  literally `RT `-prefixed; 767 have `retweet_count > 0`.
- 96.8% of tweets start with `@`; 100% contain at least one @mention.
- 8.0% contain a URL. 836 rows contain non-ASCII (mostly emoji, not other
  languages — expect language filtering to drop very few rows).
- Text length: 12–186 chars, median 114, median 19 words. Well inside the
  256-token limit of all-MiniLM-L6-v2. No truncation needed.

## Hard rules — NEVER violate

- NEVER remove stopwords, stem, or lemmatize. We use sentence-transformers,
  which need natural sentences. Most published work on this dataset uses
  TF-IDF and does strip stopwords; ignore it. If you are about to import
  NLTK stopwords, stop.
- ALWAYS strip airline @-handles before embedding: @united, @usairways,
  @americanair, @southwestair, @jetblue, @virginamerica, @delta
  (case-insensitive). Without this, KMeans clusters by carrier, not by topic.
- NEVER use `negativereason`, `airline_sentiment`, or their `_confidence` /
  `_gold` columns as model input. They are held-out validation labels only.
- ALWAYS seed randomness from config: PCA, KMeans, language detector,
  and any sampling.
- Read ALL parameters from configs/base.yaml. No magic numbers in code.
- Cache expensive artifacts to artifacts/ and reuse them if present.

## Conventions

- All logic lives in src/. Notebooks are for plots only and import from src.
- Type hints on every function signature. Google-style docstrings.
- Each module exposes one primary function and is runnable standalone
  via an `if __name__ == "__main__":` block.
- Print row counts before and after EVERY filtering step.
- Keep the untouched tweet in a `text_raw` column alongside cleaned `text`.
  Human-facing output (cluster samples, manual review CSV) uses `text_raw`.
- Prefer plain pandas/sklearn. Do not add dependencies not in
  requirements.txt without asking.
