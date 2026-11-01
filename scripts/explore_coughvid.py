# scripts/explore_coughvid.py
import pandas as pd
from paths import METADATA_CSV

df = pd.read_csv(METADATA_CSV)

print("=== 1. Basic info ===")
print("Total rows:", len(df))
print("Columns:", df.columns.tolist())

print("\n=== 2. Cough detection filter ===")
print("Rows with cough_detected >= 0.8:", (df["cough_detected"] >= 0.8).sum())

print("\n=== 3. Expert labels ===")
diag_cols = [f"diagnosis_{i}" for i in range(1, 5)]
df["n_experts"] = df[diag_cols].notna().sum(axis=1)
print("Number of experts per recording:\n", df["n_experts"].value_counts().sort_index())

labeled = df[df["n_experts"] > 0].copy()
print("\nRecordings with at least one expert label:", len(labeled))

all_diag = pd.concat([labeled[c] for c in diag_cols]).dropna()
print("\nDiagnosis counts across all experts:\n", all_diag.value_counts())

print("\n=== 4. Agreement between experts ===")
multi = labeled[labeled["n_experts"] >= 2]
def all_agree(row):
    votes = row[diag_cols].dropna().tolist()
    return len(set(votes)) == 1
if len(multi) > 0:
    print("Recordings labeled by 2+ experts:", len(multi))
    print("Share with full agreement on diagnosis:", round(multi.apply(all_agree, axis=1).mean(), 3))

print("\n=== 5. Recording quality (expert ratings) ===")
qual_cols = [f"quality_{i}" for i in range(1, 5)]
print(pd.concat([labeled[c] for c in qual_cols]).dropna().value_counts())

print("\n=== 6. Clinical fields: values and missing rate (expert-labeled only) ===")
for col in ["age", "gender", "respiratory_condition", "fever_muscle_pain", "status"]:
    print(f"\n[{col}] missing rate: {labeled[col].isna().mean():.1%}")
    if col == "age":
        print(labeled[col].describe())
    else:
        print(labeled[col].value_counts(dropna=False))

print("\n=== 7. Self-reported status vs. expert diagnosis ===")
labeled["diag_first"] = labeled[diag_cols].bfill(axis=1).iloc[:, 0]
print(pd.crosstab(labeled["status"], labeled["diag_first"]))

if "status_SSL" in df.columns:
    print("\n=== 8. Semi-supervised label (status_SSL) ===")
    print(df["status_SSL"].value_counts(dropna=False))