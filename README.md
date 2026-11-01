# Robust Multimodal Respiratory Disease Classification

COUGHVID cough-audio and metadata research project. Current stage: descriptive EDA;
the final prediction target and eligibility rules have not been fixed.

## Local setup (macOS/Linux)

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Each collaborator downloads COUGHVID v3 independently from
https://zenodo.org/records/7024894 and extracts it into:

```text
data/raw/coughvid_20211012/
    metadata_compiled.csv
    <uuid>.json
    <uuid>.webm (or .ogg / .wav)
```

The archive MD5 is `7c6cdf184748a2600538c331ba0ba718`.
`scripts/paths.py` resolves paths relative to this repository, so personal absolute
paths must not be hard-coded. Keep the original data unchanged.

## Run the checks and EDA

```bash
python scripts/check_data.py
python scripts/explore_coughvid.py
```

EDA writes CSV tables, PNG figures, a run summary with versions and a metadata
checksum, and interpretation notes to `data/processed/eda/`. Rerunning replaces
these generated reports. The entire `data/` directory is ignored by Git.
No checkpoints, model training, commits, or pushes are performed by these scripts.

Review outputs in this order:

1. `run_summary.json` and `file_matching_issues.csv`: row counts, UUID integrity,
   and audio/JSON-to-metadata matching.
2. `expert_count_distribution.csv`, `diagnosis_by_annotator.png`, and
   `label_provenance.csv`: coverage and disagreement.
3. `provisional_class_counts.png`: candidate class sizes, not finalized targets.
4. `all_missingness.png` versus `expert_labeled_missingness.png`: different cohorts.
5. `*_missing_patterns.csv` and `*_missing_field_counts.png`: joint missingness.
6. `*_age_histogram.png`, categorical plots, and `value_flags.csv`: distributions
   and values requiring review.
7. `missingness_by_provisional_class.png`: whether missingness differs by label.
8. `cough_threshold_counts.csv`: sensitivity to possible thresholds; no threshold
   is applied automatically.

Provisional labels retain single expert diagnoses with provenance. Multiple
ratings require a strict majority (>50%); unresolved cases remain unassigned.
This exploratory policy must be reviewed before training. Annotation counts are
not independent recording counts. Self-reported status and generated status_SSL
labels are analyzed separately. Missing values are never replaced with False.

## Remaining work

Audio decoding, duration/sample-rate checks, listening, silence/clipping checks,
and content-duplicate detection are not covered by metadata EDA. Complete these
before selecting eligibility rules and freezing splits. A recording UUID does
not establish participant identity. Fit any later imputation/scaling on training
data only. Use local computers; no Rice GPU is required by this workflow.

Share code and instructions through reviewed commits. Keep raw data, row-level
reports, features, and checkpoints local. Neither script uploads any files.

## Label analysis and dataset construction

The repository also retains `scripts/analyze_labels.py` and
`scripts/build_dataset.py`. Run them after inspecting the EDA:

```bash
python scripts/analyze_labels.py
python scripts/build_dataset.py
```

The builder writes the local, Git-ignored `data/processed/dataset.csv`
using its configured four-class scheme and five stratified recording-level folds.
Its quality filtering and unique-most-common voting policy differ from the
EDA strict-majority policy, so cohort sizes are not expected to match. In
particular, a 2-1-1 vote is accepted by the builder and unresolved in EDA.
These rules are preserved for review, not silently harmonized. Review label
mappings and participant independence before treating this as a final study split.
