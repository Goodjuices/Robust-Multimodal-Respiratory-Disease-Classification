# scripts/feature_fingerprint.py
"""Print a short summary of the cached features so two machines can compare them."""
import numpy as np
import pandas as pd
from paths import FEATURES_DIR

idx = pd.read_csv(FEATURES_DIR / "index.csv")
pooled = np.load(FEATURES_DIR / "pooled.npy").astype(np.float64)
first = np.load(FEATURES_DIR / "tokens" / f"{idx['uuid'].iloc[0]}.npy").astype(np.float64)

print("Clips:", len(idx))
print("Sum of valid_steps:", idx["valid_steps"].sum())
print("Pooled mean:", round(pooled.mean(), 4))
print("Pooled std:", round(pooled.std(), 4))
print("First clip, first 5 pooled values:", np.round(pooled[0, :5], 3))
print("First clip, token mean:", round(first.mean(), 4))