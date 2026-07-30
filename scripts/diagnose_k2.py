"""Diagnose what k=2 is actually splitting on the 30-component projection."""

from __future__ import annotations

from src.embed import embed  # DLL load order fix for Windows

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from src.config import load_config


def main() -> None:
    cfg = load_config("configs/base.yaml")
    seed: int = cfg["seed"]
    n_components: int = cfg["reduce"]["n_components"]
    n_init: int = cfg["cluster"]["n_init"]

    df = pd.read_parquet(cfg["data"]["processed_path"])
    X = embed(df["text"].tolist(), cfg)

    pca = PCA(n_components=n_components, random_state=seed)
    X_r = pca.fit_transform(X)
    print(f"PCA: {X.shape[1]} -> {n_components} components "
          f"({pca.explained_variance_ratio_.sum():.4f} variance explained)")

    km = KMeans(n_clusters=2, n_init=n_init, random_state=seed)
    labels = km.fit_predict(X_r)
    df["cluster"] = labels

    print(f"\nCluster sizes: {np.bincount(labels)}")

    # --- crosstab vs airline_sentiment ---
    print("\n\n===== Cluster x airline_sentiment (row-normalised %) =====")
    ct_sent = pd.crosstab(df["cluster"], df["airline_sentiment"], normalize="index") * 100
    print(ct_sent.round(1).to_string())

    # --- crosstab vs negativereason ---
    print("\n\n===== Cluster x negativereason (row-normalised %) =====")
    df_neg = df[df["negativereason"].notna()].copy()
    ct_reason = pd.crosstab(df_neg["cluster"], df_neg["negativereason"], normalize="index") * 100
    print(ct_reason.round(1).to_string())

    # --- sample tweets ---
    for c in sorted(df["cluster"].unique()):
        subset = df[df["cluster"] == c]
        sample = subset.sample(n=min(10, len(subset)), random_state=seed)
        print(f"\n\n===== Cluster {c} — 10 sample tweets =====")
        for _, row in sample.iterrows():
            print(f"  [{row['airline_sentiment']}] {row['text_raw']}")


if __name__ == "__main__":
    main()
