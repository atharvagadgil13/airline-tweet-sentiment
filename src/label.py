"""LLM-based cluster labelling with TF-IDF distinctive terms."""

from __future__ import annotations

import json
import random
from pathlib import Path

from src.embed import embed  # DLL load order fix for Windows

import anthropic
import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import load_config
from src.reduce import fit_pca


def _nearest_to_centroid(
    X_reduced: np.ndarray,
    centroid: np.ndarray,
    member_indices: np.ndarray,
    n: int,
) -> np.ndarray:
    """Return indices of the n members closest to the cluster centroid.

    Args:
        X_reduced: PCA-projected embedding matrix for all tweets.
        centroid: Centroid vector for this cluster.
        member_indices: Row indices of tweets belonging to this cluster.
        n: Number of nearest tweets to return.

    Returns:
        Array of DataFrame row indices sorted by ascending distance.
    """
    dists = np.linalg.norm(X_reduced[member_indices] - centroid, axis=1)
    closest = np.argsort(dists)[:n]
    return member_indices[closest]


def _class_tfidf(
    df: pd.DataFrame,
    labels: np.ndarray,
    k: int,
    n_terms: int,
) -> dict[int, list[str]]:
    """Compute top distinctive terms per cluster via class-based TF-IDF.

    Concatenates all cleaned text within each cluster into a single
    pseudo-document, fits TF-IDF across these k documents, and returns
    the top terms per cluster.

    Args:
        df: DataFrame with a ``text`` column (cleaned text).
        labels: Cluster assignments, shape ``(len(df),)``.
        k: Number of clusters.
        n_terms: Number of top terms to return per cluster.

    Returns:
        Dict mapping cluster id to a list of distinctive term strings.
    """
    cluster_docs: list[str] = []
    for c in range(k):
        texts = df.loc[labels == c, "text"].tolist()
        cluster_docs.append(" ".join(texts))

    vectorizer = TfidfVectorizer(
        stop_words="english",
        sublinear_tf=True,
        max_df=0.7,
    )
    tfidf_matrix = vectorizer.fit_transform(cluster_docs)
    feature_names = vectorizer.get_feature_names_out()

    terms: dict[int, list[str]] = {}
    for c in range(k):
        row = tfidf_matrix[c].toarray().flatten()
        top_idx = row.argsort()[::-1][:n_terms]
        terms[c] = [feature_names[i] for i in top_idx]

    return terms


def _build_prompt(
    centroid_tweets: list[str],
    random_tweets: list[str],
) -> str:
    """Build the labelling prompt for one cluster.

    Args:
        centroid_tweets: Tweets nearest to the cluster centroid (text_raw).
        random_tweets: Random sample of other cluster members (text_raw).

    Returns:
        The full prompt string.
    """
    lines = [
        "You are analysing clusters of airline-related tweets. Below are "
        "sample tweets from one cluster.\n",
        "TWEETS NEAREST TO CLUSTER CENTRE:",
    ]
    for i, t in enumerate(centroid_tweets, 1):
        lines.append(f"  {i}. {t}")

    lines.append("\nRANDOM SAMPLE FROM THE SAME CLUSTER:")
    for i, t in enumerate(random_tweets, 1):
        lines.append(f"  {i}. {t}")

    lines.append(
        "\nWhat theme unites these tweets? Respond with JSON only "
        "(no markdown fences, no extra text), with exactly these keys:\n"
        '  "label": a theme label of under 5 words\n'
        '  "description": one sentence describing the theme\n'
        '  "confidence": one of "high", "medium", or "low"\n'
        "\nIMPORTANT: If the tweets do not share a coherent theme, "
        'return label "Mixed / no clear theme" with confidence "low" '
        "rather than inventing a theme."
    )
    return "\n".join(lines)


def _call_llm(
    client: anthropic.Anthropic,
    model: str,
    prompt: str,
) -> dict[str, str]:
    """Call the Anthropic API and parse the JSON response.

    Retries once on parse failure.  If both attempts fail, returns
    a fallback dict with the raw response text.

    Args:
        client: Anthropic client instance.
        model: Model identifier string.
        prompt: The labelling prompt.

    Returns:
        Dict with keys ``label``, ``description``, ``confidence``.
    """
    for attempt in range(2):
        response = client.messages.create(
            model=model,
            max_tokens=256,
            temperature=0,
            messages=[{"role": "user", "content": prompt}],
        )
        raw_text = response.content[0].text.strip()

        try:
            parsed = json.loads(raw_text)
            if all(k in parsed for k in ("label", "description", "confidence")):
                return {
                    "label": str(parsed["label"]),
                    "description": str(parsed["description"]),
                    "confidence": str(parsed["confidence"]),
                }
            raise ValueError(f"Missing keys in response: {parsed}")
        except (json.JSONDecodeError, ValueError) as exc:
            if attempt == 0:
                print(f"    Parse failed (attempt 1), retrying: {exc}")
            else:
                print(f"    Parse failed (attempt 2), using raw response")
                return {
                    "label": "PARSE_ERROR",
                    "description": raw_text[:200],
                    "confidence": "low",
                }

    return {"label": "PARSE_ERROR", "description": "", "confidence": "low"}


def label_clusters(
    df: pd.DataFrame,
    X_reduced: np.ndarray,
    km: object,
    config: dict,
) -> pd.DataFrame:
    """Label each cluster using the Anthropic API and TF-IDF terms.

    Gathers centroid-nearest tweets, random samples, and distinctive
    terms for each cluster, calls the LLM for a label, and writes
    both a markdown report and a CSV summary.

    Args:
        df: Cleaned DataFrame with ``text`` and ``text_raw`` columns.
        X_reduced: PCA-projected embedding matrix.
        km: Fitted KMeans model with ``.labels_`` and ``.cluster_centers_``.
        config: Project configuration dictionary.

    Returns:
        DataFrame with one row per cluster containing the label metadata.
    """
    load_dotenv()

    seed: int = config["seed"]
    label_cfg = config["label"]
    n_nearest: int = label_cfg["n_nearest_centroid"]
    n_random: int = label_cfg["n_random_sample"]
    n_terms: int = label_cfg["n_distinctive_terms"]
    model: str = label_cfg["model"]
    k: int = config["cluster"]["k_final"]
    reports_dir = Path(config["paths"]["reports"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    labels = km.labels_
    centroids = km.cluster_centers_
    n_total = len(df)

    print(f"Computing class-based TF-IDF ({n_terms} terms per cluster)...")
    distinctive_terms = _class_tfidf(df, labels, k, n_terms)

    client = anthropic.Anthropic()
    rng = random.Random(seed)

    cluster_results: list[dict] = []
    report_sections: list[str] = []

    for c in range(k):
        member_idx = np.where(labels == c)[0]
        size = len(member_idx)
        pct = size / n_total * 100

        print(f"\nCluster {c} ({size:,} tweets, {pct:.1f}%)")

        nearest_idx = _nearest_to_centroid(X_reduced, centroids[c], member_idx, n_nearest)
        nearest_set = set(nearest_idx)
        remaining_idx = [i for i in member_idx if i not in nearest_set]

        n_sample = min(n_random, len(remaining_idx))
        random_idx = rng.sample(remaining_idx, n_sample)

        centroid_tweets = df.iloc[nearest_idx]["text_raw"].tolist()
        random_tweets = df.iloc[random_idx]["text_raw"].tolist()

        prompt = _build_prompt(centroid_tweets, random_tweets)
        print(f"  Calling {model}...")
        result = _call_llm(client, model, prompt)
        print(f"  Label: {result['label']} (confidence: {result['confidence']})")

        terms = distinctive_terms[c]
        terms_pipe = " | ".join(terms)

        cluster_results.append({
            "cluster_id": c,
            "label": result["label"],
            "description": result["description"],
            "confidence": result["confidence"],
            "size": size,
            "pct_of_corpus": round(pct, 1),
            "distinctive_terms": terms_pipe,
        })

        section = [
            f"## Cluster {c}: {result['label']}",
            "",
            f"- **Size:** {size:,} tweets ({pct:.1f}% of corpus)",
            f"- **Confidence:** {result['confidence']}",
            f"- **Description:** {result['description']}",
            f"- **Distinctive terms:** {terms_pipe}",
            "",
            "### Nearest to centroid",
            "",
        ]
        for i, t in enumerate(centroid_tweets, 1):
            section.append(f"{i}. {t}")
        section.append("")
        section.append("### Random sample")
        section.append("")
        for i, t in enumerate(random_tweets, 1):
            section.append(f"{i}. {t}")
        section.append("")

        report_sections.append("\n".join(section))

    results_df = pd.DataFrame(cluster_results)

    csv_path = reports_dir / "cluster_labels.csv"
    results_df.to_csv(csv_path, index=False)
    print(f"\nSaved cluster labels to {csv_path}")

    report_md = "# Cluster Report\n\n" + "\n---\n\n".join(report_sections)
    md_path = reports_dir / "cluster_report.md"
    md_path.write_text(report_md, encoding="utf-8")
    print(f"Saved cluster report to {md_path}")

    print("\n\n========== Cluster Summary ==========")
    print(f"{'ID':>3}  {'Size':>5}  {'Label':<30}  {'Conf':<6}  Top 6 distinctive terms")
    print("-" * 100)
    for _, row in results_df.iterrows():
        top6 = " | ".join(row["distinctive_terms"].split(" | ")[:6])
        print(f"{row['cluster_id']:3d}  {row['size']:5d}  "
              f"{row['label']:<30}  {row['confidence']:<6}  {top6}")

    return results_df


if __name__ == "__main__":
    cfg = load_config("configs/base.yaml")
    df = pd.read_parquet(cfg["data"]["processed_path"])
    X = embed(df["text"].tolist(), cfg)

    X_reduced, _ = fit_pca(X, cfg)

    k: int = cfg["cluster"]["k_final"]
    artifacts_dir = Path(cfg["paths"]["artifacts"])
    km_path = artifacts_dir / f"kmeans_k{k}.joblib"
    if km_path.exists():
        print(f"Loading cached KMeans model from {km_path}")
        km = joblib.load(km_path)
    else:
        from src.cluster import fit_final
        km = fit_final(X_reduced, cfg)

    label_clusters(df, X_reduced, km, cfg)
