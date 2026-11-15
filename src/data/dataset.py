# src/data/dataset.py
"""Load a task's dataset.csv together with its cached AST features, aligned by uuid."""
import numpy as np
import pandas as pd

from scripts.paths import task_paths


def load_multimodal(scheme="4class", task="main"):
    """Return (data, tokens, valid_steps, pooled, y, classes).

    data:        DataFrame rows from the task's dataset.csv
    tokens:      float16 [N, 101, 768] AST time-step tokens
    valid_steps: int [N] number of non-padded time steps per clip
    pooled:      float16 [N, 768] AST pooled features
    y:           int [N] class IDs; classes: sorted class names
    Rows with an empty label in this scheme are dropped.
    """
    paths = task_paths(task)
    features_dir = paths["features"]

    data = pd.read_csv(paths["dataset"])
    data = data.merge(pd.read_csv(features_dir / "index.csv"), on="uuid")

    label_col = f"label_{scheme}"
    data = data.dropna(subset=[label_col]).reset_index(drop=True)
    classes = sorted(data[label_col].unique())
    y = data[label_col].map({c: i for i, c in enumerate(classes)}).to_numpy()

    # Fill a preallocated array to avoid holding two copies in memory
    tokens = np.empty((len(data), 101, 768), dtype=np.float16)
    for i, u in enumerate(data["uuid"]):
        tokens[i] = np.load(features_dir / "tokens" / f"{u}.npy")
    pooled = np.load(features_dir / "pooled.npy")[data["row"].to_numpy()]
    valid_steps = data["valid_steps"].to_numpy()
    return data, tokens, valid_steps, pooled, y, classes