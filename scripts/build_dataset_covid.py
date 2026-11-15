# scripts/build_dataset_covid.py
"""Build the auxiliary COVID-19 vs. healthy dataset.

Labels come from the self-reported `status` field. "symptomatic" is excluded
because it is defined by symptoms that overlap with the clinical inputs.
Quality filter: cough_detected >= 0.8 (most recordings have no expert rating).
Output: data/processed/covid/dataset.csv
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from paths import AUDIO_EXTS, DATASET_CSV, METADATA_CSV, RAW_DIR, task_paths

SEED = 42
N_FOLDS = 5
MIN_COUGH = 0.8
CLINICAL = ["age", "gender", "respiratory_condition", "fever_muscle_pain"]
LABELS = {"healthy": "healthy", "COVID-19": "covid"}


def find_audio(uuid):
    for ext in AUDIO_EXTS:
        if (RAW_DIR / f"{uuid}.{ext}").exists():
            return f"{uuid}.{ext}"
    return None


def to_binary(x):
    if pd.isna(x):
        return float("nan")
    return 1.0 if str(x) == "True" else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_healthy", type=int, default=None,
                        help="Randomly keep at most this many healthy recordings")
    args = parser.parse_args()

    df = pd.read_csv(METADATA_CSV)
    print("Self-reported status, all recordings:")
    print(df["status"].value_counts(dropna=False))

    data = df[df["status"].isin(LABELS) & (df["cough_detected"] >= MIN_COUGH)].copy()
    data["label_covid"] = data["status"].map(LABELS)
    print(f"\nAfter status filter and cough_detected >= {MIN_COUGH}:")
    print(data["label_covid"].value_counts())

    if args.max_healthy is not None:
        healthy = data[data["label_covid"] == "healthy"]
        if len(healthy) > args.max_healthy:
            keep = healthy.sample(n=args.max_healthy, random_state=SEED).index
            data = pd.concat([data[data["label_covid"] != "healthy"], data.loc[keep]])
            print(f"\nHealthy downsampled to {args.max_healthy}")

    data["audio_file"] = data["uuid"].apply(find_audio)
    n_missing_audio = data["audio_file"].isna().sum()
    data = data.dropna(subset=["audio_file"]).copy()

    data["age"] = pd.to_numeric(data["age"], errors="coerce")
    data["respiratory_condition"] = data["respiratory_condition"].apply(to_binary)
    data["fever_muscle_pain"] = data["fever_muscle_pain"].apply(to_binary)
    data["has_clinical"] = data[CLINICAL].notna().any(axis=1)

    data = data.sort_values("uuid").reset_index(drop=True)
    data["fold"] = -1
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for k, (_, idx) in enumerate(skf.split(data, data["label_covid"])):
        data.loc[idx, "fold"] = k

    cols = ["uuid", "audio_file", "fold", "label_covid"] + CLINICAL + ["has_clinical", "cough_detected"]
    out = data[cols]
    out_path = task_paths("covid")["dataset"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    main_uuids = set(pd.read_csv(DATASET_CSV)["uuid"])
    print("\nMissing audio files:", n_missing_audio)
    print("Final samples:", len(out))
    print(out["label_covid"].value_counts())
    print("Samples without any clinical info:", (~out["has_clinical"]).sum())
    print("Also in the 4-class dataset:", out["uuid"].isin(main_uuids).sum())
    print("\nMissing rate per clinical field:")
    print(out[CLINICAL].isna().mean().round(3))
    print("\nfever_muscle_pain by label (row %):")
    print((pd.crosstab(out["label_covid"], out["fever_muscle_pain"], normalize="index") * 100).round(1))
    print("\nrespiratory_condition by label (row %):")
    print((pd.crosstab(out["label_covid"], out["respiratory_condition"], normalize="index") * 100).round(1))
    print("\nLabels per fold:")
    print(pd.crosstab(out["fold"], out["label_covid"]))
    print("\nSaved to:", out_path)


if __name__ == "__main__":
    main()