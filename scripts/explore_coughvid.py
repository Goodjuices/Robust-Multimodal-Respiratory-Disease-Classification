"""Reproducible, descriptive COUGHVID EDA; no training or automatic exclusions.

Run: python scripts/explore_coughvid.py
Outputs stay under Git-ignored data/processed/eda/. Re-running replaces outputs.
Missing means an empty CSV cell; literal categories such as 'unknown' are retained.
"""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
import platform

from paths import METADATA_CSV, RAW_DIR, PROCESSED_DIR, AUDIO_EXTS

# Keep Matplotlib's cache local too; Agg supports terminals without a display.
OUT = PROCESSED_DIR / "eda"
os.environ.setdefault("MPLCONFIGDIR", str(OUT / ".matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

FIELDS = ["age", "gender", "respiratory_condition", "fever_muscle_pain"]
DIAG = [f"diagnosis_{i}" for i in range(1, 5)]


def save_table(table, name):
    """CSV tables preserve exact counts behind each figure."""
    table.to_csv(OUT / f"{name}.csv", index=True)


def bar(series, name, title, xlabel="Number of recordings"):
    if series.empty:
        return
    fig, ax = plt.subplots(figsize=(9, max(3, len(series) * 0.35)))
    series.plot.barh(ax=ax, color="#287a9f")
    ax.set(title=title, xlabel=xlabel, ylabel="")
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=150)
    plt.close(fig)


def candidate_label(row):
    """Exploratory policy, NOT a finalized training label.

    Retain single ratings with provenance. For multiple ratings, require strictly
    more than half of available votes; 2-1-1 is unresolved, not a majority.
    """
    votes = row.dropna().tolist()
    if not votes:
        return pd.Series([pd.NA, "unlabeled"])
    label, count = Counter(votes).most_common(1)[0]
    if len(votes) == 1:
        return pd.Series([label, "single_rating"])
    if count == len(votes):
        return pd.Series([label, "unanimous"])
    if count > len(votes) / 2:
        return pd.Series([label, "strict_majority"])
    return pd.Series([pd.NA, "unresolved"])


def main():
    if not METADATA_CSV.is_file():
        raise SystemExit(f"Missing metadata: {METADATA_CSV}")
    OUT.mkdir(parents=True, exist_ok=True)
    # Read strings first: False is observed data, never a missing value.
    df = pd.read_csv(METADATA_CSV, dtype="string", keep_default_na=False)
    df = df.apply(lambda col: col.str.strip()).replace("", pd.NA)
    required = ["uuid", "cough_detected", "status", "status_SSL", *FIELDS, *DIAG]
    absent = sorted(set(required) - set(df.columns))
    if absent:
        raise SystemExit(f"Required columns missing: {absent}")
    save_table(pd.DataFrame({"dtype": df.dtypes.astype(str),
                            "missing_n": df.isna().sum(),
                            "unique_observed": df.nunique()}), "column_inventory")
    # Exported CSV indexes are not model features.
    df = df.loc[:, ~df.columns.str.startswith("Unnamed:")].copy()
    df["n_experts"] = df[DIAG].notna().sum(axis=1)
    df[["candidate_label", "label_provenance"]] = df[DIAG].apply(candidate_label, axis=1)
    labeled = df.loc[df.n_experts > 0].copy()

    # Match identifiers, not merely totals. Do not decode or modify audio here.
    audio = sorted(p for p in RAW_DIR.iterdir() if p.suffix.lower().lstrip(".") in AUDIO_EXTS)
    audio_ids = Counter(p.stem for p in audio)
    json_ids = {p.stem for p in RAW_DIR.glob("*.json")}
    metadata_ids = set(df.uuid.dropna())
    issues = []
    for uid in sorted(metadata_ids):
        for condition, issue in [(uid not in audio_ids, "missing_audio"),
                                 (uid not in json_ids, "missing_json"),
                                 (audio_ids[uid] > 1, "multiple_audio_files")]:
            if condition:
                issues.append((uid, issue))
    issues += [(uid, "audio_without_metadata") for uid in sorted(set(audio_ids) - metadata_ids)]
    issues += [(uid, "json_without_metadata") for uid in sorted(json_ids - metadata_ids)]
    save_table(pd.DataFrame(issues, columns=["uuid", "issue"]), "file_matching_issues")

    score = pd.to_numeric(df.cough_detected, errors="coerce")
    # Thresholds are descriptive sensitivity checks; none is applied automatically.
    thresholds = pd.DataFrame([
        {"threshold": t, "all_retained": int((score >= t).sum()),
         "expert_labeled_retained": int(((score >= t) & (df.n_experts > 0)).sum())}
        for t in [0, .5, .7, .8, .9, 1.0]
    ]).set_index("threshold")
    save_table(thresholds, "cough_threshold_counts")

    for name, cohort in [("all", df), ("expert_labeled", labeled)]:
        missing = cohort[FIELDS].isna()
        summary = pd.DataFrame({"missing_n": missing.sum(),
                                "total_n": len(cohort),
                                "missing_percent": missing.mean() * 100})
        save_table(summary, f"{name}_missingness")
        bar(summary.missing_percent, f"{name}_missingness", f"{name}: missing inputs", "Percent of cohort")
        save_table(missing.value_counts().rename("recordings").to_frame(), f"{name}_missing_patterns")
        counts = missing.sum(axis=1).value_counts().reindex(range(5), fill_value=0)
        save_table(counts.rename("recordings").to_frame(), f"{name}_missing_field_counts")
        bar(counts, f"{name}_missing_field_counts", f"{name}: number of missing fields")
        for field in [*FIELDS[1:], "status", "status_SSL"]:
            counts = cohort[field].fillna("<missing>").value_counts()
            save_table(counts.rename("recordings").to_frame(), f"{name}_{field}")
            bar(counts, f"{name}_{field}", f"{name}: {field}")
        for field in ["age", "cough_detected"]:
            values = pd.to_numeric(cohort[field], errors="coerce")
            save_table(values.describe().to_frame("value"), f"{name}_{field}_summary")
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.hist(values.dropna(), bins=30, color="#287a9f")
            ax.set(title=f"{name}: observed {field}", xlabel=field, ylabel="Recordings")
            fig.tight_layout()
            fig.savefig(OUT / f"{name}_{field}_histogram.png", dpi=150)
            plt.close(fig)

    # Save parse/range flags without silently removing or imputing observations.
    age = pd.to_numeric(df.age, errors="coerce")
    flagged = df[["uuid"]].copy()
    flagged["age_parse_failure"] = df.age.notna() & age.isna()
    flagged["age_outside_0_120"] = (age < 0) | (age > 120)
    flagged["score_parse_failure"] = df.cough_detected.notna() & score.isna()
    flagged["score_outside_0_1"] = (score < 0) | (score > 1)
    for field in ["respiratory_condition", "fever_muscle_pain"]:
        flagged[f"{field}_unexpected"] = df[field].notna() & ~df[field].str.lower().isin(["true", "false"])
    save_table(flagged.loc[flagged.drop(columns="uuid").any(axis=1)], "value_flags")

    counts = df.n_experts.value_counts().reindex(range(5), fill_value=0)
    save_table(counts.rename("recordings").to_frame(), "expert_count_distribution")
    bar(counts, "expert_count_distribution", "Available expert diagnoses per recording")
    # Separate annotators: pooled votes are not independent recording counts.
    for prefix in ["diagnosis", "quality"]:
        columns = [f"{prefix}_{i}" for i in range(1, 5) if f"{prefix}_{i}" in df]
        table = pd.DataFrame({c: df[c].value_counts() for c in columns}).fillna(0).astype(int)
        save_table(table, f"{prefix}_by_annotator")
        fig, ax = plt.subplots(figsize=(10, 5))
        table.plot.bar(ax=ax)
        ax.set(title=f"{prefix}: counts by annotation column", ylabel="Annotations", xlabel="Category")
        plt.xticks(rotation=30, ha="right")
        fig.tight_layout()
        fig.savefig(OUT / f"{prefix}_by_annotator.png", dpi=150)
        plt.close(fig)

    save_table(df[["uuid", "n_experts", "candidate_label", "label_provenance"]], "provisional_labels")
    save_table(df.label_provenance.value_counts().rename("recordings").to_frame(), "label_provenance")
    classes = df.candidate_label.dropna().value_counts()
    save_table(classes.rename("recordings").to_frame(), "provisional_class_counts")
    bar(classes, "provisional_class_counts", "Provisional labels: single rating or strict majority")
    assigned = df.loc[df.candidate_label.notna()]
    if not assigned.empty:
        by_class = assigned[FIELDS].isna().groupby(assigned.candidate_label).mean() * 100
        save_table(by_class, "missingness_by_provisional_class")
        fig, ax = plt.subplots(figsize=(9, 5))
        im = ax.imshow(by_class, vmin=0, vmax=100, cmap="Blues", aspect="auto")
        ax.set_xticks(range(len(FIELDS)), FIELDS, rotation=20, ha="right")
        ax.set_yticks(range(len(by_class)), by_class.index)
        for i in range(len(by_class)):
            for j in range(len(FIELDS)):
                ax.text(j, i, f"{by_class.iloc[i, j]:.1f}%", ha="center", va="center")
        ax.set_title("Missingness by provisional class (see class counts for denominators)")
        fig.colorbar(im, ax=ax, label="Missing percent")
        fig.tight_layout()
        fig.savefig(OUT / "missingness_by_provisional_class.png", dpi=150)
        plt.close(fig)
    save_table(pd.crosstab(assigned.status.fillna("<missing>"), assigned.candidate_label), "status_vs_provisional_label")

    info = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "metadata_sha256": hashlib.sha256(METADATA_CSV.read_bytes()).hexdigest(),
        "python": platform.python_version(), "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__, "recordings": len(df),
        "expert_labeled": len(labeled), "multiple_ratings": int((df.n_experts > 1).sum()),
        "unanimous_multiple_ratings": int((df.label_provenance == "unanimous").sum()),
        "missing_uuid": int(df.uuid.isna().sum()),
        "duplicate_uuid_rows": int(df.uuid.dropna().duplicated(keep=False).sum()),
        "file_matching_issues": len(issues),
        "audio_counts": dict(Counter(p.suffix.lower() for p in audio)),
        "policy": "Exploratory only: single rating or strict majority; unresolved omitted; no quality filter",
    }
    (OUT / "run_summary.json").write_text(json.dumps(info, indent=2) + "\n")
    (OUT / "README.md").write_text(
        "# Local COUGHVID EDA outputs\n\n"
        "All reports are descriptive; raw data was not changed. No model was trained.\n\n"
        "Start with run_summary.json, expert_count_distribution.csv, label_provenance.csv, "
        "provisional_class_counts.png, and the missingness figures. Compare all vs expert_labeled cohorts.\n\n"
        "Provisional labels retain single ratings, require >50% agreement for multiple ratings, "
        "and leave unresolved cases unassigned. This is not an approved training target. "
        "status and status_SSL remain separate from expert diagnosis.\n\n"
        "Missingness uses empty cells; False and unknown categories are retained. "
        "No cough threshold is applied. Range flags are review prompts, not exclusions.\n\n"
        "File matching does not validate decoding, duration, silence, clipping, duplicate content, "
        "or participant independence. Those require a separate audio audit. "
        "No split, imputation, scaling, or training has been performed.\n"
    )
    print(json.dumps(info, indent=2))
    print(f"\nTables and figures saved locally: {OUT}")


if __name__ == "__main__":
    main()
