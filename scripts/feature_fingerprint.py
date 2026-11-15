# scripts/feature_fingerprint.py
"""Print a short summary of a task's cached features so two machines can compare them.

Usage:
    python scripts/feature_fingerprint.py                # main 4-class task
    python scripts/feature_fingerprint.py --task covid   # auxiliary COVID-19 task
"""
import argparse

import numpy as np
import pandas as pd

from paths import task_paths

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="main", help="main or covid")
args = parser.parse_args()

features_dir = task_paths(args.task)["features"]
idx = pd.read_csv(features_dir / "index.csv")
pooled = np.load(features_dir / "pooled.npy").astype(np.float64)
first = np.load(features_dir / "tokens" / f"{idx['uuid'].iloc[0]}.npy").astype(np.float64)

print("Task:", args.task)
print("Clips:", len(idx))
print("Sum of valid_steps:", idx["valid_steps"].sum())
print("Pooled mean:", round(pooled.mean(), 4))
print("Pooled std:", round(pooled.std(), 4))
print("First clip, first 5 pooled values:", np.round(pooled[0, :5], 3))
print("First clip, token mean:", round(first.mean(), 4))