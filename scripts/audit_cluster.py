"""Audit a single cluster: sample tweets, sentiment and reason breakdowns."""

from __future__ import annotations

import argparse
import os
import random
import sys

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

from src.embed import embed  # DLL load order fix for Windows

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.config import load_config
from src.reduce import fit_pca


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit a single cluster.")
    parser.add_argument("cluster_id", type=int, help="Cluster ID to audit")
    args = parser.parse_args()
    cid: int = args.cluster_id

    cfg = load_config("configs/base.yaml")
    seed: int = cfg["seed"]
    k: int = cfg["cluster"]["k_final"]

    df = pd.read_parquet(cfg["data"]["processed_path"])
    labels_df = pd.read_csv("reports/cluster_labels.csv")

    km = joblib.load(f"artifacts/kmeans_k{k}.joblib")
    X = embed(df["text"].tolist(), cfg)
    X_r, _ = fit_pca(X, cfg)

    cluster_labels = km.predict(X_r)
    df["cluster"] = cluster_labels

    cluster_info = labels_df[labels_df["cluster_id"] == cid].iloc[0]
    mask = df["cluster"] == cid
    subset = df[mask].copy()

    print(f"\n{'='*70}")
    print(f"AUDIT: Cluster {cid}")
    print(f"{'='*70}")
    print(f"Size:              {len(subset):,} tweets")
    print(f"Label:             {cluster_info['label']}")
    print(f"Confidence:        {cluster_info['confidence']}")
    print(f"Distinctive terms: {cluster_info['distinctive_terms']}")

    print(f"\n--- 25 random tweets (seed={seed}) ---")
    rng = random.Random(seed)
    sample_idx = rng.sample(range(len(subset)), min(25, len(subset)))
    for i, idx in enumerate(sample_idx, 1):
        row = subset.iloc[idx]
        sent = row.get("airline_sentiment", "?")
        print(f"  {i:2d}. [{sent}] {row['text_raw']}")

    print(f"\n--- airline_sentiment breakdown (row-normalised %) ---")
    if "airline_sentiment" in subset.columns:
        sent_ct = subset["airline_sentiment"].value_counts(normalize=True) * 100
        for val, pct in sent_ct.items():
            print(f"  {val:<10s} {pct:5.1f}%")

    print(f"\n--- negativereason breakdown (row-normalised %, non-null only) ---")
    if "negativereason" in subset.columns:
        neg_sub = subset[subset["negativereason"].notna()]
        if len(neg_sub) > 0:
            reason_ct = neg_sub["negativereason"].value_counts(normalize=True) * 100
            for val, pct in reason_ct.items():
                print(f"  {val:<35s} {pct:5.1f}%")
            print(f"  (based on {len(neg_sub)} rows with a negativereason)")
        else:
            print("  No rows with negativereason in this cluster.")


if __name__ == "__main__":
    main()
