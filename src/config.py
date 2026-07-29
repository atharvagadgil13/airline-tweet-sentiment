"""Project configuration loader and random-seed initialiser."""

import os
import random
from pathlib import Path

import numpy as np
import yaml


def load_config(path: str) -> dict:
    """Load the YAML configuration file and set all random seeds.

    Reads ``seed`` from the top level of the config and uses it to seed:
      - ``random`` (stdlib)
      - ``numpy``
      - ``PYTHONHASHSEED`` (environment variable)

    Args:
        path: Filesystem path to the YAML config file.

    Returns:
        The parsed configuration dictionary.

    Raises:
        FileNotFoundError: If *path* does not exist.
        KeyError: If the config is missing a ``seed`` key.
    """
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))

    seed: int = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    return config


if __name__ == "__main__":
    cfg = load_config("configs/base.yaml")
    print(f"Config loaded. Seed set to {cfg['seed']}.")
    print(f"Keys: {list(cfg.keys())}")
