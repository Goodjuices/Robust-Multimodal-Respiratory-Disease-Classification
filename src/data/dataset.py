# src/data/dataset.py
"""Load dataset.csv together with cached AST features, aligned by uuid."""
import numpy as np
import pandas as pd

from scripts.paths import DATASET_CSV, FEATURES_DIR


def load_multimodal(scheme="4class"):
    """Return (data, tokens, valid_steps, pooled, y, classes).

    data:        DataFrame rows from dataset.csv (clinical fields, fold, uuid, ...)
    tokens:      float16 [N, 101, 768] AST time-step tokens
    valid_steps: int [N] number of non-padded time steps per clip
    pooled:      float16 [N, 768] AST pooled features
    y:           int [N] class IDs; classes: sorted class names
    Rows with an empty label in this scheme are dropped.
    """
    data = pd.read_csv(DATASET_CSV)
    data = data.merge(pd.read_csv(FEATURES_DIR / "index.csv"), on="uuid")

    label_col = f"label_{scheme}"
    data = data.dropna(subset=[label_col]).reset_index(drop=True)
    classes = sorted(data[label_col].unique())
    y = data[label_col].map({c: i for i, c in enumerate(classes)}).to_numpy()

    tokens = np.stack([np.load(FEATURES_DIR / "tokens" / f"{u}.npy") for u in data["uuid"]])
    pooled = np.load(FEATURES_DIR / "pooled.npy")[data["row"].to_numpy()]
    valid_steps = data["valid_steps"].to_numpy()
    return data, tokens, valid_steps, pooled, y, classes