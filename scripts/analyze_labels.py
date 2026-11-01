# scripts/analyze_labels.py
import pandas as pd
from itertools import combinations
from paths import METADATA_CSV

df = pd.read_csv(METADATA_CSV)
diag_cols = [f"diagnosis_{i}" for i in range(1, 5)]
qual_cols = [f"quality_{i}" for i in range(1, 5)]
type_cols = [f"cough_type_{i}" for i in range(1, 5)]
wheeze_cols = [f"wheezing_{i}" for i in range(1, 5)]
df["n_experts"] = df[diag_cols].notna().sum(axis=1)
labeled = df[df["n_experts"] > 0].copy()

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


def get_votes(row, mapping):
    return [mapping[v] for v in row[diag_cols].dropna()]


def majority(votes):
    """Return the most common label, or None if empty or tied."""
    if not votes:
        return None
    counts = pd.Series(votes).value_counts()
    if len(counts) > 1 and counts.iloc[0] == counts.iloc[1]:
        return None
    return counts.index[0]


def is_bad_quality(row):
    """Drop if at least half of the experts rated it poor or no_cough."""
    q = row[qual_cols].dropna().tolist()
    if not q:
        return False
    return sum(v in BAD_QUALITY for v in q) >= len(q) / 2


labeled["bad_quality"] = labeled.apply(is_bad_quality, axis=1)
multi = labeled[labeled["n_experts"] >= 2]

print("Recordings with expert labels:", len(labeled))
print("Dropped for bad quality:", labeled["bad_quality"].sum())

# ---------- Part 1: agreement and class counts for each scheme ----------
summary = []
for name, mapping in SCHEMES.items():
    print(f"\n==================== {name} ====================")

    pair_agree, pair_total, all_votes = 0, 0, []
    full_agree = 0
    for _, row in multi.iterrows():
        votes = get_votes(row, mapping)
        all_votes += votes
        if len(set(votes)) == 1:
            full_agree += 1
        for a, b in combinations(votes, 2):
            pair_total += 1
            pair_agree += int(a == b)

    p_obs = pair_agree / pair_total
    # Chance agreement: two random votes from the pooled vote distribution match
    p_chance = (pd.Series(all_votes).value_counts(normalize=True) ** 2).sum()
    kappa = (p_obs - p_chance) / (1 - p_chance)

    print(f"Full agreement:       {full_agree / len(multi):.1%}")
    print(f"Pairwise agreement:   {p_obs:.1%}")
    print(f"Chance agreement:     {p_chance:.1%}")
    print(f"Chance-corrected (kappa-like): {kappa:.3f}")

    kept = labeled[~labeled["bad_quality"]].copy()
    kept["label"] = kept.apply(lambda r: majority(get_votes(r, mapping)), axis=1)
    kept = kept.dropna(subset=["label"])
    print(f"Final samples: {len(kept)}")
    print("Class counts:\n", kept["label"].value_counts())
    summary.append((name, round(p_obs, 3), round(p_chance, 3), round(kappa, 3), len(kept)))

print("\n==================== Summary ====================")
print(pd.DataFrame(summary, columns=["scheme", "pairwise", "chance", "kappa", "samples"]))

# ---------- Part 2: do diagnoses match acoustic labels? ----------
# Pair each expert's diagnosis with the same expert's cough type and wheezing
rows = []
for i in range(1, 5):
    part = labeled[[f"diagnosis_{i}", f"cough_type_{i}", f"wheezing_{i}"]].dropna(
        subset=[f"diagnosis_{i}"])
    part.columns = ["diagnosis", "cough_type", "wheezing"]
    rows.append(part)
votes = pd.concat(rows)

print("\n==================== Diagnosis vs. cough type (row %) ====================")
print((pd.crosstab(votes["diagnosis"], votes["cough_type"], normalize="index") * 100).round(1))

print("\n==================== Diagnosis vs. wheezing (row %) ====================")
votes["wheezing"] = votes["wheezing"].astype(str)
print((pd.crosstab(votes["diagnosis"], votes["wheezing"], normalize="index") * 100).round(1))