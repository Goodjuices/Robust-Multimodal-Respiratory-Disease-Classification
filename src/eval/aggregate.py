"""Aggregate out-of-fold (OOF) predictions into the baseline comparison table.

Run from the repository root:
    .venv/bin/python -m src.eval.aggregate

For every model and seed this script
1. assembles one OOF prediction per recording (five outer test folds),
2. checks that every dataset.csv UUID appears exactly once, that the fold and
   label in each prediction file match dataset.csv, and maps probability
   columns BY CLASS NAME (the AST files use alphabetical column order, the
   tabular files use CLASSES order),
3. checks run metadata (no smoke runs, one device, one protocol, one dataset
   hash and one code hash per model),
4. computes OOF metrics with compute_metrics on all recordings and on the
   clinical-missing / clinical-observed subsets.

Two kinds of variability are reported separately:
* seed SD: standard deviation of the OOF metric across seeds 0, 1, 2. Seeds
  change initialisation and the inner validation split, not the test data.
* 95% CI: stratified bootstrap over recordings of the seed-averaged metric
  (evaluation-sample uncertainty). Differences versus the reference model use
  the same resamples (paired bootstrap).
Neither is a test of generalisation to new participants or recording sites.

Outputs: results/baseline_comparison.md, .json and per-seed .csv.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.eval.metrics import compute_metrics
from src.eval.protocol import PROTOCOL_NAME

CLASSES = ["healthy", "lower", "other_infection", "obstructive"]
SEEDS = [0, 1, 2]
FOLDS = range(5)
# subset name -> rows of dataset.csv (boolean mask)
SUBSETS = {
    "all": lambda t: np.ones(len(t), bool),
    "clinical_missing": lambda t: ~t.has_clinical.astype(str).str.lower().eq("true").to_numpy(),
    "clinical_observed": lambda t: t.has_clinical.astype(str).str.lower().eq("true").to_numpy(),
    "multi_expert": lambda t: t.n_experts.to_numpy() > 1,   # labeled by all four physicians
}
SAVED_AST = "AST head (saved results)"
REFERENCE = "Audio MLP (local rerun)"
# display name -> (run root: "tabular" | "fusion", directory prefix, suffix, input)
RUNS = {
    REFERENCE: ("fusion", "early-none", "", "Audio (pooled AST)"),
    "Dummy (class prior)": ("tabular", "dummy", "", "Clinical"),
    "XGBoost": ("tabular", "xgboost", "_cw-balanced", "Clinical"),
    "TabM": ("tabular", "tabm", "_cw-balanced", "Clinical"),
    "TabPFN": ("tabular", "tabpfn", "_cw-balanced", "Clinical"),
    "Early fusion": ("fusion", "early-all", "", "Audio + clinical values + missing flags"),
    "Early fusion, values only": ("fusion", "early-values", "", "Audio + clinical values"),
    "Early fusion, flags only": ("fusion", "early-missing", "", "Audio + missing flags"),
    "Late fusion (TabM)": ("fusion", "late-tabm", "", "Audio probs + TabM probs"),
    # src/train.py runs in the shared results/<tag>/ layout; missing tags are listed as skipped
    "Cross-modal, audio only": ("shared", "cm_audio_only", "", "Audio (AST tokens)"),
    "Cross-modal (simple encoder)": ("shared", "cross_modal", "", "Audio tokens + clinical (cross-attention)"),
    "Cross-modal (FT-Transformer)": ("shared", "cross_modal_ft", "", "Audio tokens + clinical (cross-attention)"),
}
# Keys of a src/train.py config that may differ between runs of one model without changing it
RUN_ONLY_KEYS = {"seeds", "folds", "verbose", "device", "tag"}
MODALITY = {SAVED_AST: "Audio (pooled AST)", **{k: v[3] for k, v in RUNS.items()}}


# ---------------------------------------------------------------- loading
def load_truth(path):
    df = pd.read_csv(path)
    if df.uuid.duplicated().any() or not df.label_4class.isin(CLASSES).all():
        raise ValueError("dataset.csv must have unique UUIDs and valid 4-class labels")
    return df.set_index("uuid")


def align(pred, truth, source):
    """Return [N,4] probabilities in truth order and CLASSES column order."""
    columns = {c for c in pred.columns if c.startswith("prob_")}
    if columns != {f"prob_{c}" for c in CLASSES}:
        raise ValueError(f"{source}: probability columns {sorted(columns)} do not match {CLASSES}")
    if pred.uuid.duplicated().any():
        raise ValueError(f"{source}: duplicated UUIDs {pred.uuid[pred.uuid.duplicated()].tolist()[:3]}")
    missing, extra = set(truth.index) - set(pred.uuid), set(pred.uuid) - set(truth.index)
    if missing or extra:
        raise ValueError(f"{source}: {len(missing)} UUIDs missing, {len(extra)} unexpected")
    pred = pred.set_index("uuid").loc[truth.index]
    if (pred.fold.to_numpy() != truth.fold.to_numpy()).any():
        raise ValueError(f"{source}: prediction folds disagree with dataset.csv")
    if (pred.label.to_numpy() != truth.label_4class.to_numpy()).any():
        raise ValueError(f"{source}: labels disagree with dataset.csv")
    prob = pred[[f"prob_{c}" for c in CLASSES]].to_numpy(np.float64)
    sums = prob.sum(1)
    if not np.isfinite(prob).all() or np.abs(sums - 1).max() > 1e-4:
        raise ValueError(f"{source}: probabilities are not normalised")
    return prob / sums[:, None]  # Remove float32 rounding only.


def load_shared(results_dir, truth, name="AST head", script="src/train_ast_head.py"):
    """Runs saved as results/<tag>/4class_seed<s>_oof.csv plus one JSON per fold.

    Used for src/train_ast_head.py and src/train.py, which both draw the inner
    validation split with the shared rule (train_test_split, random_state=seed).
    """
    runs, meta = {}, []
    for seed in SEEDS:
        oof = results_dir/f"4class_seed{seed}_oof.csv"
        if not oof.is_file():
            return None, f"missing {results_dir.name}/{oof.name}"
        for fold in FOLDS:
            path = results_dir/f"4class_seed{seed}_fold{fold}.json"
            if not path.is_file():
                return None, f"missing {results_dir.name}/{path.name}"
            record = json.loads(path.read_text())
            if record["fold"] != fold or record["seed"] != seed:
                raise ValueError(f"{path}: seed/fold fields do not match the file name")
            if record["config"].get("drop_all_clinical", 0) >= 1 and float(record.get("main_mask_rate", 0.0)) != 1.0:
                # Before Nov 22, src/train.py saved audio-only test predictions at mask rate 0, where
                # real answers reach never-trained value embeddings. Newer runs record main_mask_rate.
                return None, ("audio-only run from the old src/train.py: the saved test predictions are from "
                              "mask rate 0, where real clinical answers are visible to a model trained without "
                              "them; rerun with the current train.py")
            config = {k: v for k, v in record["config"].items() if k not in RUN_ONLY_KEYS}
            meta.append({"device": record["device"], "config": json.dumps(config, sort_keys=True)})
        runs[seed] = align(pd.read_csv(oof), truth, f"{results_dir.name}/{oof.name}")
    check_single(meta, name, ["device", "config"])
    return runs, {"device": meta[0]["device"], "protocol": f"{PROTOCOL_NAME} ({script})",
                  "config": json.loads(meta[0]["config"])}


def load_tabular(run_root, prefix, suffix, truth):
    runs, meta = {}, []
    for seed in SEEDS:
        parts = []
        for fold in FOLDS:
            directory = run_root/f"{prefix}_fold{fold}_seed{seed}_{PROTOCOL_NAME}{suffix}"
            if not (directory/"predictions.csv").is_file():
                return None, f"missing {directory.name}"
            report = json.loads((directory/"metrics.json").read_text())
            if report["smoke"] or report.get("protocol") != "shared" or report["fold"] != fold:
                raise ValueError(f"{directory.name}: not a full shared-protocol run of fold {fold}")
            if report["class_names"] != CLASSES:
                raise ValueError(f"{directory.name}: unexpected class order")
            meta.append({k: report[k] for k in ["device", "dataset_sha256", "code_sha256"]})
            part = pd.read_csv(directory/"predictions.csv")
            part["fold"] = fold
            part["label"] = np.asarray(CLASSES)[part.y_true.to_numpy()]
            parts.append(part)
        runs[seed] = align(pd.concat(parts, ignore_index=True), truth, f"{prefix} seed {seed}")
    check_single(meta, prefix, ["device", "dataset_sha256", "code_sha256"])
    return runs, {"device": meta[0]["device"], "protocol": PROTOCOL_NAME, "code_sha256": meta[0]["code_sha256"][:12]}


def check_single(meta, name, keys):
    for key in keys:
        values = {m[key] for m in meta}
        if len(values) != 1:
            raise ValueError(f"{name}: runs disagree on {key}: {sorted(values)[:3]}")


# ---------------------------------------------------------------- metrics
def fast_scores(y, prob):
    """Macro-F1, macro AUROC and obstructive F1 for bootstrap replicates."""
    pred = prob.argmax(1)
    f1 = []
    for j in range(len(CLASSES)):
        tp = np.sum((pred == j) & (y == j))
        denominator = np.sum(pred == j) + np.sum(y == j)
        f1.append(2 * tp / denominator if denominator else 0.0)
    auc = np.mean([roc_auc_score(y == j, prob[:, j]) for j in range(len(CLASSES))])
    return np.array([np.mean(f1), auc, f1[CLASSES.index("obstructive")]])


BOOT_KEYS = ["macro_f1", "macro_auroc", "obstructive_f1"]


def bootstrap(y, runs_by_model, reference, n_boot, seed=0):
    """Seed-averaged stratified bootstrap CIs, plus paired differences vs reference."""
    rng = np.random.default_rng(seed)
    by_class = [np.flatnonzero(y == j) for j in range(len(CLASSES))]
    draws = {m: [] for m in runs_by_model}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(rows, len(rows)) for rows in by_class])
        for model, runs in runs_by_model.items():
            draws[model].append(np.mean([fast_scores(y[idx], p[idx]) for p in runs.values()], axis=0))
    out = {}
    for model, values in draws.items():
        values = np.array(values)
        out[model] = {k: np.percentile(values[:, i], [2.5, 97.5]).tolist() for i, k in enumerate(BOOT_KEYS)}
        if reference in draws and model != reference:
            diff = values - np.array(draws[reference])
            out[model]["diff_vs_reference"] = {
                k: {"ci": np.percentile(diff[:, i], [2.5, 97.5]).tolist(),
                    "fraction_above_zero": float((diff[:, i] > 0).mean())}
                for i, k in enumerate(BOOT_KEYS)}
    return out


def flatten(metrics):
    row = {k: metrics[k] for k in ["macro_f1", "macro_auroc", "balanced_accuracy", "accuracy",
                                   "macro_average_precision", "brier_multiclass", "log_loss"]}
    for c in CLASSES:
        for k in ["recall", "f1", "auroc", "average_precision"]:
            row[f"{c}_{k}"] = metrics["per_class"][c][k]
    return row


def mean_sd(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def fmt(pair, digits=3):
    mean, sd = pair
    return "n/a" if mean is None else f"{mean:.{digits}f} ± {sd:.{digits}f}"


# ---------------------------------------------------------------- report
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=ROOT/"data/processed/dataset.csv")
    parser.add_argument("--ast-dir", type=Path, default=ROOT/"results/ast_head")
    parser.add_argument("--tabular-dir", type=Path, default=ROOT/"data/processed/tabular/full")
    parser.add_argument("--fusion-dir", type=Path, default=ROOT/"data/processed/fusion/full")
    parser.add_argument("--results-dir", type=Path, default=ROOT/"results",
                        help="Shared layout results/<tag>/ for src/train.py runs")
    parser.add_argument("--output", type=Path, default=ROOT/"results/baseline_comparison")
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()

    truth = load_truth(args.dataset)
    y = truth.label_4class.map({c: j for j, c in enumerate(CLASSES)}).to_numpy()
    observed = SUBSETS["clinical_observed"](truth)

    runs, meta, skipped = {}, {}, {}
    roots = {"tabular": args.tabular_dir, "fusion": args.fusion_dir}
    loaded = [(SAVED_AST, *load_shared(args.ast_dir, truth))]
    for name, (root, prefix, suffix, _) in RUNS.items():
        if root == "shared":
            loaded.append((name, *load_shared(args.results_dir/prefix, truth, name, "src/train.py")))
        else:
            loaded.append((name, *load_tabular(roots[root], prefix, suffix, truth)))
    for name, model_runs, info in loaded:
        if model_runs is None:
            skipped[name] = info
        else:
            runs[name], meta[name] = model_runs, info
    devices = {m["device"] for m in meta.values()}
    if len(devices) != 1:
        raise ValueError(f"Models were run on different devices {devices}; README rule 7")

    rows, summary = [], {}
    for name, model_runs in runs.items():
        summary[name] = {"meta": meta[name], "subsets": {}}
        for subset, select in SUBSETS.items():
            mask = select(truth)
            per_seed = []
            for seed, prob in model_runs.items():
                row = flatten(compute_metrics(y[mask], prob[mask], CLASSES))
                rows.append({"model": name, "subset": subset, "seed": seed, "n": int(mask.sum()), **row})
                per_seed.append(row)
            summary[name]["subsets"][subset] = {
                "n": int(mask.sum()),
                "seed_mean_sd": {k: mean_sd([r[k] for r in per_seed]) for k in per_seed[0]}}
        # Fold-level spread of macro-F1 (each fold's test set, averaged over seeds).
        fold_f1 = [np.mean([compute_metrics(y[truth.fold.to_numpy() == k], p[truth.fold.to_numpy() == k],
                                            CLASSES)["macro_f1"] for p in model_runs.values()]) for k in FOLDS]
        summary[name]["fold_macro_f1"] = [float(v) for v in fold_f1]
    print(f"Bootstrapping {args.bootstrap} replicates...", flush=True)
    boot = bootstrap(y, runs, REFERENCE, args.bootstrap)
    for name in runs:
        summary[name]["bootstrap_95ci"] = boot[name]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output.with_suffix(".per_seed.csv"), index=False)
    args.output.with_suffix(".json").write_text(json.dumps(
        {"classes": CLASSES, "seeds": SEEDS, "protocol": PROTOCOL_NAME, "n_bootstrap": args.bootstrap,
         "skipped": skipped, "models": summary}, indent=2) + "\n")
    args.output.with_suffix(".md").write_text(render(summary, skipped, args.bootstrap, len(y), int((~observed).sum()),
                                                     float((y == CLASSES.index("obstructive")).mean()),
                                                     int(SUBSETS["multi_expert"](truth).sum())))
    print(args.output.with_suffix(".md").read_text())


def render(summary, skipped, n_boot, n, n_missing, obstructive_prevalence, n_multi):
    def s(name, subset, key):
        return summary[name]["subsets"][subset]["seed_mean_sd"][key]

    def ci(name, key):
        low, high = summary[name]["bootstrap_95ci"][key]
        return f"[{low:.3f}, {high:.3f}]"

    lines = ["# Baseline comparison (4-class, pooled out-of-fold; supplementary)", "",
             "Generated by `python -m src.eval.aggregate`; do not edit by hand.", "",
             "> **Supplementary.** Paper tables follow the team rule (metric per fold, mean over folds, then over "
             "seeds; `python -m src.eval.summarize_results`). This file pools the five test folds before scoring, "
             "which gives slightly different values; use it only for the bootstrap CIs and paired differences.", "",
             f"All {n} recordings, 5 outer folds from `dataset.csv`, seeds 0–2, inner validation = "
             f"`{PROTOCOL_NAME}` (stratified 10% of outer-training rows, split seeded by the model seed; "
             "`src/eval/protocol.py`). Values are mean ± SD across seeds of the pooled OOF metric. "
             f"Brackets: 95% stratified bootstrap CI over recordings of the seed-averaged metric ({n_boot} replicates).",
             "", "## Main table", "",
             "| Model | Input | Macro-F1 | 95% CI | Macro AUROC | 95% CI | Balanced acc | Fold SD (F1) |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name in summary:
        modality = MODALITY[name]
        lines.append(f"| {name} | {modality} | {fmt(s(name, 'all', 'macro_f1'))} | {ci(name, 'macro_f1')} | "
                     f"{fmt(s(name, 'all', 'macro_auroc'))} | {ci(name, 'macro_auroc')} | "
                     f"{fmt(s(name, 'all', 'balanced_accuracy'))} | {np.std(summary[name]['fold_macro_f1'], ddof=1):.3f} |")
    lines += ["", "## Per-class results (mean ± SD across seeds)", "",
              "| Model | " + " | ".join(f"{c} recall" for c in CLASSES) + " | obstructive F1 | obstructive AUROC | obstructive AP |",
              "| --- " * (len(CLASSES) + 4) + "|"]
    for name in summary:
        lines.append(f"| {name} | " + " | ".join(fmt(s(name, 'all', f'{c}_recall')) for c in CLASSES) +
                     f" | {fmt(s(name, 'all', 'obstructive_f1'))} | {fmt(s(name, 'all', 'obstructive_auroc'))} | "
                     f"{fmt(s(name, 'all', 'obstructive_average_precision'))} |")
    lines += ["", f"Obstructive prevalence is {obstructive_prevalence:.3f}; that is the AP of a random ranking.", "",
              f"## Difference versus {REFERENCE} (paired bootstrap, seed-averaged)", "",
              "| Model | Δ Macro-F1 95% CI | P(Δ>0) | Δ Macro AUROC 95% CI | P(Δ>0) |", "| --- | --- | --- | --- | --- |"]
    for name in summary:
        diff = summary[name]["bootstrap_95ci"].get("diff_vs_reference")
        if diff:
            lines.append(f"| {name} | [{diff['macro_f1']['ci'][0]:+.3f}, {diff['macro_f1']['ci'][1]:+.3f}] | "
                         f"{diff['macro_f1']['fraction_above_zero']:.3f} | "
                         f"[{diff['macro_auroc']['ci'][0]:+.3f}, {diff['macro_auroc']['ci'][1]:+.3f}] | "
                         f"{diff['macro_auroc']['fraction_above_zero']:.3f} |")
    lines += ["", "## Natural clinical missingness (descriptive, not a controlled masking experiment)", "",
              f"`clinical_missing` = all four clinical fields empty (n = {n_missing}). This subgroup may differ from the "
              "rest in more than missingness, so gaps below are not causal effects of missing data.", "",
              "| Model | Macro-F1, clinical observed | Macro-F1, clinical missing | AUROC, observed | AUROC, missing |",
              "| --- | --- | --- | --- | --- |"]
    for name in summary:
        lines.append(f"| {name} | {fmt(s(name, 'clinical_observed', 'macro_f1'))} | {fmt(s(name, 'clinical_missing', 'macro_f1'))} | "
                     f"{fmt(s(name, 'clinical_observed', 'macro_auroc'))} | {fmt(s(name, 'clinical_missing', 'macro_auroc'))} |")
    lines += ["", "## Higher-agreement subset (recordings labeled by all four physicians)", "",
              f"n = {n_multi} (majority label; only 3 obstructive). 96% of the other recordings have one physician's "
              "label, and physicians differ strongly in how they use the classes (`results/annotator.md`). "
              "The CI over recordings is wide at this size; see `results/annotator.md` for a comparison with "
              "random subsets of the same size.", "",
              "| Model | Macro-F1 | Macro AUROC | Balanced acc |", "| --- | --- | --- | --- |"]
    for name in summary:
        lines.append(f"| {name} | {fmt(s(name, 'multi_expert', 'macro_f1'))} | "
                     f"{fmt(s(name, 'multi_expert', 'macro_auroc'))} | {fmt(s(name, 'multi_expert', 'balanced_accuracy'))} |")
    lines += ["", "## Notes", "",
              f"- **Reference:** `{REFERENCE}` is the AST-head recipe retrained on this machine through "
              "`src/models/fusion_baselines.py --clinical-features none`, with the same code path as the fusion "
              f"models. `{SAVED_AST}` are the committed files from `src/train_ast_head.py`; they agree on predicted "
              "class for all recordings in 13/15 folds, but floating-point drift changed the early-stopping epoch "
              "in seed 1 fold 0 (25 vs 40), so the local rerun is the fair comparison.",
              "- Early-fusion rows differ from the reference only in the input columns (same MLP, split, seeds). "
              "Late fusion averages reference and TabM probabilities with a weight chosen by validation log loss.",
              "- Seed SD reflects initialisation and inner-split choice only; the CI reflects which recordings were "
              "evaluated. Neither establishes generalisation to new participants (folds are recording-level).",
              "- Labels are expert judgements from listening to coughs, and clinical fields are self-reported; results "
              "measure prediction of those labels, not clinical diagnosis.",
              "- Cross-modal rows are `src/train.py` runs (results/<tag>/), AST tokens with clinical field tokens "
              "fused by bidirectional cross-attention, focal loss + SupCon, early stopping on validation macro-F1, "
              "and the default modality dropout (0.3 per field, 0.1 whole record). `audio only` hides every clinical "
              "field in training and test. They use the same outer folds and the same inner validation rule.",
              "- Tabular models share one 11-column encoding (scaled age, one-hot gender, two binary fields, four "
              "missingness indicators) and balanced class weights (XGBoost, TabM)."]
    for name, info in skipped.items():
        lines.append(f"- **{name} not included:** {info}.")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
