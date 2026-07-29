"""Raw data loader with shape and null-count assertions."""

import pandas as pd

from src.config import load_config


def load_raw(config: dict) -> pd.DataFrame:
    """Read the raw CSV and validate it against known invariants.

    Args:
        config: Project configuration dictionary (as returned by
            :func:`src.config.load_config`).

    Returns:
        The raw DataFrame, unchanged.

    Raises:
        AssertionError: If the shape does not match expectations or if
            ``text`` / ``airline`` contain nulls.
    """
    data_cfg = config["data"]
    df = pd.read_csv(data_cfg["raw_path"])

    expected_shape = (data_cfg["expected_rows"], data_cfg["expected_cols"])
    assert df.shape == expected_shape, (
        f"Expected shape {expected_shape}, got {df.shape}"
    )

    assert df["text"].notna().all(), "Found nulls in 'text' column"
    assert df["airline"].notna().all(), "Found nulls in 'airline' column"

    print(f"Loaded {data_cfg['raw_path']}: {df.shape[0]:,} rows x {df.shape[1]} cols")
    return df


if __name__ == "__main__":
    cfg = load_config("configs/base.yaml")
    df = load_raw(cfg)

    print(f"\nShape: {df.shape}")

    print("\n--- Null counts per column ---")
    print(df.isnull().sum().to_string())

    print("\n--- airline_sentiment value counts ---")
    print(df["airline_sentiment"].value_counts().to_string())

    print("\n--- negativereason value counts (including NaN) ---")
    print(df["negativereason"].value_counts(dropna=False).to_string())
