"""PCA dimensionality reduction for tweet embeddings."""

from __future__ import annotations

from pathlib import Path

# src.embed must be imported before numpy/sklearn so that torch's DLLs
# load before numpy's MKL on Windows, avoiding a load-order conflict.
from src.embed import embed

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.config import load_config


def fit_pca(X: np.ndarray, config: dict) -> tuple[np.ndarray, PCA]:
    """Fit PCA with a fixed number of components from config.

    Uses ``config["reduce"]["n_components"]`` and prints the actual
    fraction of variance explained so the trade-off stays visible.

    Args:
        X: Embedding matrix, shape ``(n_samples, embedding_dim)``.
        config: Project configuration dictionary.

    Returns:
        A tuple of ``(X_reduced, pca_model)`` where *X_reduced* has shape
        ``(n_samples, n_components)`` and *pca_model* is the fitted
        :class:`~sklearn.decomposition.PCA`.
    """
    seed: int = config["seed"]
    n_components: int = config["reduce"]["n_components"]
    artifacts_dir = Path(config["paths"]["artifacts"])

    pca = PCA(n_components=n_components, random_state=seed)
    X_reduced = pca.fit_transform(X)

    actual_var = pca.explained_variance_ratio_.sum()
    print(f"PCA: {X.shape[1]} dims -> {n_components} components "
          f"({actual_var:.4f} variance explained)")

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifacts_dir / "pca.joblib"
    joblib.dump(pca, model_path)
    print(f"Saved PCA model to {model_path}")

    return X_reduced, pca


def fit_pca_2d(X: np.ndarray, config: dict) -> np.ndarray:
    """Fit a separate 2-D PCA for visualisation only.

    This projection is **never** used for clustering; it exists solely
    to produce scatter plots.

    Args:
        X: Embedding matrix, shape ``(n_samples, embedding_dim)``.
        config: Project configuration dictionary.

    Returns:
        Projected matrix with shape ``(n_samples, 2)``.
    """
    seed: int = config["seed"]
    n_components: int = config["reduce"]["plot_components"]

    pca_2d = PCA(n_components=n_components, random_state=seed)
    X_2d = pca_2d.fit_transform(X)

    var_explained = pca_2d.explained_variance_ratio_.sum()
    print(f"PCA 2-D (visualisation only): {var_explained:.4f} variance explained")

    return X_2d


if __name__ == "__main__":
    cfg = load_config("configs/base.yaml")
    df = pd.read_parquet(cfg["data"]["processed_path"])
    X = embed(df["text"].tolist(), cfg)

    X_reduced, pca_model = fit_pca(X, cfg)
    print(f"Reduced shape: {X_reduced.shape}")

    X_2d = fit_pca_2d(X, cfg)
    print(f"2-D shape: {X_2d.shape}")
