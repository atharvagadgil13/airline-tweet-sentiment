"""Ablation: how does PCA component count affect KMeans silhouette?

Throwaway experiment — not part of the main pipeline.
Tests n_components in [30, 50, 100, 244] against the full k sweep range
and reports which (n_components, k) pair scores the best silhouette.
"""

from __future__ import annotations

# torch must load before numpy on Windows (DLL order)
from src.embed import embed

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from src.config import load_config

COMPONENT_COUNTS = [30, 50, 100, 244]


def main() -> None:
    cfg = load_config("configs/base.yaml")
    seed: int = cfg["seed"]
    k_min: int = cfg["cluster"]["k_min"]
    k_max: int = cfg["cluster"]["k_max"]
    n_init: int = cfg["cluster"]["n_init"]

    df = pd.read_parquet(cfg["data"]["processed_path"])
    X = embed(df["text"].tolist(), cfg)

    k_range = list(range(k_min, k_max + 1))
    results: dict[int, dict[int, float]] = {}

    for n_comp in COMPONENT_COUNTS:
        print(f"\n=== PCA n_components={n_comp} ===")
        pca = PCA(n_components=n_comp, random_state=seed)
        X_r = pca.fit_transform(X)
        var = pca.explained_variance_ratio_.sum()
        print(f"  variance explained: {var:.4f}")

        scores: dict[int, float] = {}
        for k in k_range:
            km = KMeans(n_clusters=k, n_init=n_init, random_state=seed)
            labels = km.fit_predict(X_r)
            sil = silhouette_score(X_r, labels) if k > 1 else 0.0
            scores[k] = sil
        results[n_comp] = scores

    # Build a table: rows = k, columns = n_components
    table = pd.DataFrame(results, index=k_range)
    table.index.name = "k"
    table.columns = [f"n={c}" for c in COMPONENT_COUNTS]

    print("\n\n========== Silhouette scores (n_components x k) ==========")
    print(table.to_string(float_format="{:.4f}".format))

    # Find the best combination
    best_sil = -1.0
    best_combo = (0, 0)
    for n_comp in COMPONENT_COUNTS:
        for k in k_range:
            s = results[n_comp][k]
            if s > best_sil:
                best_sil = s
                best_combo = (n_comp, k)

    # Find second-best for comparison
    second_sil = -1.0
    for n_comp in COMPONENT_COUNTS:
        for k in k_range:
            s = results[n_comp][k]
            if s > second_sil and (n_comp, k) != best_combo:
                second_sil = s

    margin = best_sil - second_sil
    print(f"\nBest: n_components={best_combo[0]}, k={best_combo[1]} "
          f"-> silhouette={best_sil:.4f}")
    print(f"Runner-up silhouette: {second_sil:.4f}  "
          f"(margin: +{margin:.4f})")


if __name__ == "__main__":
    main()
