# scripts/build_dataset.py
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from paths import METADATA_CSV, RAW_DIR, PROCESSED_DIR, AUDIO_EXTS

SEED = 42
N_FOLDS = 5
MAIN_SCHEME = "4class"

diag_cols = [f"diagnosis_{i}" for i in range(1, 5)]
qual_cols = [f"quality_{i}" for i in range(1, 5)]
CLINICAL = ["age", "gender", "respiratory_condition", "fever_muscle_pain"]

SCHEMES = {
    "5class": {
        "healthy_cough": "healthy", "upper_infection": "upper",
        "lower_infection": "lower", "COVID-19": "covid",
        "obstructive_disease": "obstructive",
    },
    "4class": {
        "healthy_cough": "healthy", "upper_infection": "other_infection",
        "lower_infection": "lower", "COVID-19": "other_infection",
        "obstructive_disease": "obstructive",
    },
    "3class": {
        "healthy_cough": "healthy", "upper_infection": "infection",
        "lower_infection": "infection", "COVID-19": "infection",
        "obstructive_disease": "obstructive",
    },
    "binary": {
        "healthy_cough": "healthy", "upper_infection": "abnormal",
        "lower_infection": "abnormal", "COVID-19": "abnormal",
        "obstructive_disease": "abnormal",
    },
}
BAD_QUALITY = {"poor", "no_cough"}


def majority(votes):
    """Return the most common label, or None if empty or tied."""
    if not votes:
        return None
    counts = pd.Series(votes).value_counts()
    if len(counts) > 1 and counts.iloc[0] == counts.iloc[1]:
        return None
    return counts.index[0]


def is_bad_quality(row):
    """True if at least half of the experts rated it poor or no_cough."""
    q = row[qual_cols].dropna().tolist()
    if not q:
        return False
    return sum(v in BAD_QUALITY for v in q) >= len(q) / 2


def find_audio(uuid):
    """Return the audio file name for this recording, or None."""
    for ext in AUDIO_EXTS:
        if (RAW_DIR / f"{uuid}.{ext}").exists():
            return f"{uuid}.{ext}"
    return None


def to_binary(x):
    """Map True/False (bool or string) to 1.0/0.0, keep missing as NaN."""
    if pd.isna(x):
        return float("nan")
    return 1.0 if str(x) == "True" else 0.0


# 1. Keep expert-labeled recordings with acceptable quality
df = pd.read_csv(METADATA_CSV)
df["n_experts"] = df[diag_cols].notna().sum(axis=1)
data = df[df["n_experts"] > 0].copy()
n_labeled = len(data)
data = data[~data.apply(is_bad_quality, axis=1)].copy()
n_after_quality = len(data)

# 2. Compute a majority label for each scheme
for name, mapping in SCHEMES.items():
    data[f"label_{name}"] = data.apply(
        lambda r: majority([mapping[v] for v in r[diag_cols].dropna()]), axis=1
    )

# The main scheme defines the dataset, so drop recordings tied on it
main_col = f"label_{MAIN_SCHEME}"
data = data.dropna(subset=[main_col]).copy()

# 3. Link each recording to its audio file
data["audio_file"] = data["uuid"].apply(find_audio)
n_missing_audio = data["audio_file"].isna().sum()
data = data.dropna(subset=["audio_file"]).copy()

# 4. Clean clinical fields (missing values stay as NaN on purpose)
data["age"] = pd.to_numeric(data["age"], errors="coerce")
data["respiratory_condition"] = data["respiratory_condition"].apply(to_binary)
data["fever_muscle_pain"] = data["fever_muscle_pain"].apply(to_binary)
data["has_clinical"] = data[CLINICAL].notna().any(axis=1)

# 5. Assign stratified cross-validation folds (stratified on the main label)
data = data.reset_index(drop=True)
data["fold"] = -1
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
for k, (_, idx) in enumerate(skf.split(data, data[main_col])):
    data.loc[idx, "fold"] = k

# 6. Save
label_cols = [f"label_{name}" for name in SCHEMES]
cols = (["uuid", "audio_file", "fold"] + label_cols
        + CLINICAL + ["has_clinical", "cough_detected", "n_experts"])
out = data[cols]
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
out_path = PROCESSED_DIR / "dataset.csv"
out.to_csv(out_path, index=False)

# 7. Summary
print("Main scheme:", MAIN_SCHEME)
print("Expert-labeled recordings:", n_labeled)
print("After quality filter:", n_after_quality)
print("Missing audio files:", n_missing_audio)
print("Final samples:", len(out))
print("Samples without any clinical info:", (~out["has_clinical"]).sum())
for col in label_cols:
    print(f"\n{col} (NaN = tie in this scheme):")
    print(out[col].value_counts(dropna=False))
print("\nSamples per fold:\n", out["fold"].value_counts().sort_index())
print(f"\n{main_col} counts per fold:")
print(pd.crosstab(out["fold"], out[main_col]))
print("\nSaved to:", out_path)