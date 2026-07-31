"""Quick c-TF-IDF terms for all clusters (no LLM calls)."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

from src.embed import embed  # DLL load order

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import load_config
from src.reduce import fit_pca


def main() -> None:
    cfg = load_config("configs/base.yaml")
    k: int = cfg["cluster"]["k_final"]
    n_terms: int = cfg["label"]["n_distinctive_terms"]

    df = pd.read_parquet(cfg["data"]["processed_path"])
    km = joblib.load(f"artifacts/kmeans_k{k}.joblib")

    X = embed(df["text"].tolist(), cfg)
    X_r, _ = fit_pca(X, cfg)
    labels = km.predict(X_r)
    df["cluster"] = labels

    cluster_docs: list[str] = []
    for c in range(k):
        texts = df.loc[df["cluster"] == c, "text"].tolist()
        cluster_docs.append(" ".join(texts))

    vectorizer = TfidfVectorizer(
        stop_words="english",
        sublinear_tf=True,
        max_df=0.7,
    )
    tfidf_matrix = vectorizer.fit_transform(cluster_docs)
    feature_names = vectorizer.get_feature_names_out()

    print(f"\n{'ID':>3}  {'Size':>5}  Top {n_terms} distinctive terms")
    print("-" * 90)
    for c in range(k):
        size = (labels == c).sum()
        row = tfidf_matrix[c].toarray().flatten()
        top_idx = row.argsort()[::-1][:n_terms]
        terms = [feature_names[i] for i in top_idx]
        print(f"{c:3d}  {size:5d}  {' | '.join(terms)}")


if __name__ == "__main__":
    main()
