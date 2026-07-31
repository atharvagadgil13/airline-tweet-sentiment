"""Compute pairwise cosine distances between cluster centroids."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

from src.embed import embed  # DLL load order fix

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_distances

from src.config import load_config


def main() -> None:
    cfg = load_config("configs/base.yaml")
    k: int = cfg["cluster"]["k_final"]
    km = joblib.load(f"artifacts/kmeans_k{k}.joblib")
    centroids = km.cluster_centers_

    labels_df = pd.read_csv("reports/cluster_labels.csv")
    names = labels_df["label"].tolist()

    dist_matrix = cosine_distances(centroids)

    pd.set_option("display.width", 300)
    pd.set_option("display.max_colwidth", None)
    pd.set_option("display.float_format", "{:.4f}".format)

    idx_labels = [str(i) for i in range(k)]
    dm = pd.DataFrame(dist_matrix, index=idx_labels, columns=idx_labels)
    print("===== Pairwise cosine distance matrix (11 centroids) =====")
    print(dm.to_string())

    pairs: list[tuple[int, int, float]] = []
    for i in range(k):
        for j in range(i + 1, k):
            pairs.append((i, j, dist_matrix[i, j]))
    pairs.sort(key=lambda x: x[2])

    print("\n\n===== 5 closest centroid pairs =====")
    header = f"{'Pair':<8s}  {'Distance':<10s}  Labels"
    print(header)
    print("-" * 80)
    for i, j, d in pairs[:5]:
        print(f"({i},{j:2d})     {d:.4f}      {names[i]}  <->  {names[j]}")

    cs_pairs = {(0, 2), (0, 9), (2, 9)}
    found = [
        (i, j, d)
        for i, j, d in pairs[:5]
        if (i, j) in cs_pairs or (j, i) in cs_pairs
    ]
    print("\nAre clusters 0, 2, 9 among the 5 closest pairs?")
    if found:
        for i, j, d in found:
            print(f"  YES: ({i},{j}) distance={d:.4f}")
    else:
        print("  NO: none of (0,2), (0,9), (2,9) appear in the top 5.")

    all_cs = [
        (i, j, d)
        for i, j, d in pairs
        if (i, j) in cs_pairs or (j, i) in cs_pairs
    ]
    print("\nDistances between the customer-service trio:")
    for i, j, d in all_cs:
        rank = pairs.index((i, j, d)) + 1
        print(f"  ({i},{j}) = {d:.4f}  (rank {rank} of {len(pairs)})")


if __name__ == "__main__":
    main()
