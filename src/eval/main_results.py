"""One results summary for both tasks, computed the same way for every model.

Run from the repository root:
    .venv/bin/python -m src.eval.main_results

Reads the shared layout results/<model>/<scheme>_seed<s>_oof.csv (+ one JSON per
fold) that src/train.py, src/train_ast_head.py, src/train_resnet.py and
baselines/export_results.py all write, and reports for every model:

* pooled out-of-fold (OOF) metrics: one prediction per recording from the five
  outer test folds, scored together; mean ± SD over seeds 0-2;
* a 95% stratified bootstrap CI over recordings of the seed-averaged metric;
* paired bootstrap differences against a reference model per task.

results/summary.md (src/eval/summarize_results.py) averages metrics over
folds instead, so its numbers differ slightly (e.g. AST AUROC 0.662 there,
0.646 here). Use this file for tables that compare models across scripts.
Detailed 4-class tables stay in results/baseline_comparison.md
(src/eval/aggregate.py); masking experiments in results/missingness.md.

Outputs: results/main_results.md and results/main_results.json.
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

SEEDS = [0, 1, 2]
FOLDS = range(5)

# (results dir, display name, input). The dir prefix "{p}" is "" for 4-class and "covid_" for COVID
# cross-modal runs, which src/train.py saves under their own tag.
MAIN_MODELS = [
    ("dummy", "Dummy (class prior)", "None"),
    ("xgboost", "XGBoost", "Clinical"),
    ("tabm", "TabM", "Clinical"),
    ("tabpfn", "TabPFN v2", "Clinical"),
    ("ast_head", "AST head", "Audio (pooled AST)"),
    ("resnet50", "ResNet-50", "Audio (spectrogram)"),
    ("{p}cm_audio_only", "Cross-modal, audio only", "Audio (AST tokens)"),
    ("early_fusion", "Early fusion", "Audio + clinical"),
    ("late_fusion", "Late fusion (cross-fitted)", "Audio + clinical"),
    ("{p}cross_modal", "Cross-modal (simple encoder)", "Audio + clinical"),
    ("{p}cross_modal_ft", "Cross-modal (FT-Transformer)", "Audio + clinical"),
]
VARIANTS = [
    ("{p}cm_no_dropout", "No modality dropout"),
    ("{p}cm_dropout0.1", "Dropout 0.1 per field"),
    ("{p}cross_modal", "Dropout 0.3 per field + 10% whole record (default)"),
    ("{p}cm_dropout0.5", "Dropout 0.5 per field"),
]
TASKS = {
    "4class": {
        "title": "Main task: 4-class expert diagnosis",
        "dataset": ROOT / "data/processed/dataset.csv", "label": "label_4class",
        "classes": ["healthy", "lower", "other_infection", "obstructive"], "focus": "obstructive",
        "prefix": "", "reference": "ast_head", "not_evaluated": {},
        "reference_why": "the audio-only model that every fusion model extends",
    },
    "covid": {
        "title": "Auxiliary task: self-reported COVID-19 vs healthy",
        "dataset": ROOT / "data/processed/covid/dataset.csv", "label": "label_covid",
        "classes": ["covid", "healthy"], "focus": "covid",
        "prefix": "covid_", "reference": "tabm",
        # models deliberately not run on this task -> reason (shown as a dash row, not as "skipped")
        "not_evaluated": {"resnet50": "main task only (8-17 h on CPU; audio carries little COVID signal)"},
        "reference_why": "the best clinical-only model; on this task clinical answers carry most of the signal",
    },
}


# ---------------------------------------------------------------- loading
def load_truth(task):
    df = pd.read_csv(task["dataset"])
    if df.uuid.duplicated().any() or not df[task["label"]].isin(task["classes"]).all():
        raise ValueError(f"{task['dataset']}: duplicated UUIDs or unexpected labels")
    return df.set_index("uuid")


def load_run(directory, scheme, truth, task):
    """Return ({seed: prob [N, C] in truth row order and task class order}, info) or (None, reason)."""
    if not directory.is_dir():
        return None, "not run yet"
    runs, devices = {}, set()
    for seed in SEEDS:
        oof = directory / f"{scheme}_seed{seed}_oof.csv"
        if not oof.is_file():
            return None, f"missing {oof.name}"
        for fold in FOLDS:
            path = directory / f"{scheme}_seed{seed}_fold{fold}.json"
            if not path.is_file():
                return None, f"missing {path.name}"
            record = json.loads(path.read_text())
            devices.add(record["device"])
            if not audio_only_ok(record):
                return None, ("audio-only run from the old src/train.py: its saved test predictions are from "
                              "mask rate 0, where the real clinical answers are visible; rerun with the current "
                              "train.py, which evaluates audio-only runs at 100% masking")
        runs[seed] = align(pd.read_csv(oof), truth, task, f"{directory.name}/{oof.name}")
    if len(devices) != 1:
        raise ValueError(f"{directory.name}: folds were run on different devices {sorted(devices)}")
    return runs, {"device": devices.pop()}


def audio_only_ok(record):
    """Audio-only runs (all clinical fields hidden in training) must be evaluated at 100% masking.

    src/train.py records this as main_mask_rate = 1.0 since Nov 22; older runs lack the field and
    were evaluated at rate 0, so their saved predictions saw clinical answers the model never learned.
    """
    if record.get("config", {}).get("drop_all_clinical", 0) < 1:
        return True
    return float(record.get("main_mask_rate", 0.0)) == 1.0


def align(pred, truth, task, source):
    classes = task["classes"]
    columns = {c for c in pred.columns if c.startswith("prob_")}
    if columns != {f"prob_{c}" for c in classes}:
        raise ValueError(f"{source}: probability columns {sorted(columns)} do not match {classes}")
    if pred.uuid.duplicated().any() or set(pred.uuid) != set(truth.index):
        raise ValueError(f"{source}: UUIDs do not match the dataset one-to-one")
    pred = pred.set_index("uuid").loc[truth.index]
    if (pred.fold.to_numpy() != truth.fold.to_numpy()).any():
        raise ValueError(f"{source}: folds disagree with the dataset")
    if (pred.label.to_numpy() != truth[task["label"]].to_numpy()).any():
        raise ValueError(f"{source}: labels disagree with the dataset")
    prob = pred[[f"prob_{c}" for c in classes]].to_numpy(np.float64)   # by class name
    sums = prob.sum(1)
    if not np.isfinite(prob).all() or np.abs(sums - 1).max() > 1e-4:
        raise ValueError(f"{source}: probabilities are not normalised")
    return prob / sums[:, None]


# ---------------------------------------------------------------- metrics
def scores(y, prob, task):
    m = compute_metrics(y, prob, task["classes"])
    focus = m["per_class"][task["focus"]]
    return {"macro_f1": m["macro_f1"], "macro_auroc": m["macro_auroc"],
            "balanced_accuracy": m["balanced_accuracy"],
            "focus_recall": focus["recall"], "focus_ap": focus["average_precision"]}


def fast_scores(y, prob):
    """Macro-F1 and macro AUROC for bootstrap replicates (y: integer IDs)."""
    pred = prob.argmax(1)
    n_classes = prob.shape[1]
    f1 = []
    for j in range(n_classes):
        tp = np.sum((pred == j) & (y == j))
        denominator = np.sum(pred == j) + np.sum(y == j)
        f1.append(2 * tp / denominator if denominator else 0.0)
    if n_classes == 2:   # both one-vs-rest AUROCs are equal
        auc = roc_auc_score(y == 1, prob[:, 1])
    else:
        auc = np.mean([roc_auc_score(y == j, prob[:, j]) for j in range(n_classes)])
    return np.array([np.mean(f1), auc])


BOOT_KEYS = ["macro_f1", "macro_auroc"]


def bootstrap(y, runs_by_model, reference, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    by_class = [np.flatnonzero(y == j) for j in np.unique(y)]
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


def mean_sd(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def summarize_task(scheme, task, results_dir, n_boot):
    truth = load_truth(task)
    y_names = truth[task["label"]].to_numpy()
    y = np.array([task["classes"].index(v) for v in y_names])
    dirs = {d.format(p=task["prefix"]) for d, _, _ in MAIN_MODELS} - set(task["not_evaluated"]) | {d.format(p=task["prefix"]) for d, _ in VARIANTS}
    loaded, skipped = {}, {}
    for d in sorted(dirs):
        runs, info = load_run(results_dir / d, scheme, truth, task)
        if runs is None:
            skipped[d] = info
        else:
            loaded[d] = (runs, info)

    models = {}
    for d, (runs, info) in loaded.items():
        per_seed = [scores(y_names, p, task) for p in runs.values()]
        models[d] = {"device": info["device"],
                     "seed_mean_sd": {k: mean_sd([r[k] for r in per_seed]) for k in per_seed[0]}}
    reference = task["reference"] if task["reference"] in loaded else None
    print(f"{scheme}: bootstrapping {n_boot} replicates over {len(loaded)} models...", flush=True)
    boot = bootstrap(y, {d: r for d, (r, _) in loaded.items()}, reference, n_boot)
    for d in models:
        models[d]["bootstrap_95ci"] = boot[d]
    return {"n": int(len(y)), "class_counts": {c: int((y_names == c).sum()) for c in task["classes"]},
            "reference": reference, "models": models, "skipped": skipped}


# ---------------------------------------------------------------- report
def fmt(pair):
    mean, sd = pair
    return "–" if mean is None else f"{mean:.3f} ± {sd:.3f}"


def ci(pair):
    return f"[{pair[0]:.3f}, {pair[1]:.3f}]"


def render(results, n_boot, tasks=TASKS):
    L = ["# Supplementary results: pooled out-of-fold, both tasks", "",
         "Generated by `python -m src.eval.main_results`; do not edit by hand.", "",
         "> **Supplementary.** Paper tables follow the team rule (metric per fold, mean over folds, then over "
             "seeds; `python -m src.eval.summarize_results`). This file pools the five test folds before scoring, "
             "which gives slightly different values; use it only for the bootstrap CIs and paired differences.", "",
         "Every number is computed the same way: pooled out-of-fold predictions (one per recording, from the five "
         "outer test folds of the dataset), the metric computed once over all recordings, then mean ± SD over seeds "
         f"0–2. Brackets: 95% stratified bootstrap CI over recordings of the seed-averaged metric ({n_boot} "
         "replicates). All models use the same outer folds and the same inner validation rule "
         "(`src/eval/protocol.py`).", ""]
    for scheme, task in tasks.items():
        r = results[scheme]
        p = task["prefix"]
        focus = task["focus"]
        counts = ", ".join(f"{c} {n}" for c, n in r["class_counts"].items())
        L += [f"## {task['title']}", "", f"n = {r['n']} ({counts}).", "",
              f"| Model | Input | Macro-F1 | 95% CI | Macro AUROC | 95% CI | Balanced acc | {focus} recall | {focus} AP | Device |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for d, name, modality in MAIN_MODELS:
            d = d.format(p=p)
            m = r["models"].get(d)
            if d in task["not_evaluated"]:
                L.append(f"| {name} | {modality} | — | | — | | — | — | — | |")
                continue
            if m is None:
                continue
            s, b = m["seed_mean_sd"], m["bootstrap_95ci"]
            L.append(f"| {name} | {modality} | {fmt(s['macro_f1'])} | {ci(b['macro_f1'])} | {fmt(s['macro_auroc'])} | "
                     f"{ci(b['macro_auroc'])} | {fmt(s['balanced_accuracy'])} | {fmt(s['focus_recall'])} | "
                     f"{fmt(s['focus_ap'])} | {m['device']} |")
        prevalence = r["class_counts"][focus] / r["n"]
        L += ["", f"{focus} prevalence is {prevalence:.3f}, the AP of a random ranking."]
        L += [f"— {next(n for d2, n, _ in MAIN_MODELS if d2 == d)}: not evaluated, {why}."
              for d, why in task["not_evaluated"].items()]
        L.append("")

        ref = r["reference"]
        if ref:
            ref_name = next(n for d, n, _ in MAIN_MODELS if d.format(p=p) == ref)
            L += [f"### Difference versus {ref_name} (paired bootstrap)", "",
                  f"Reference: {task['reference_why']}. P(Δ>0) is the share of bootstrap replicates where the "
                  "model beats the reference.", "",
                  "| Model | Δ Macro-F1 95% CI | P(Δ>0) | Δ Macro AUROC 95% CI | P(Δ>0) |", "| --- | --- | --- | --- | --- |"]
            for d, name, _ in MAIN_MODELS:
                d = d.format(p=p)
                diff = r["models"].get(d, {}).get("bootstrap_95ci", {}).get("diff_vs_reference")
                if diff:
                    L.append(f"| {name} | [{diff['macro_f1']['ci'][0]:+.3f}, {diff['macro_f1']['ci'][1]:+.3f}] | "
                             f"{diff['macro_f1']['fraction_above_zero']:.3f} | "
                             f"[{diff['macro_auroc']['ci'][0]:+.3f}, {diff['macro_auroc']['ci'][1]:+.3f}] | "
                             f"{diff['macro_auroc']['fraction_above_zero']:.3f} |")
            L.append("")

        variants = [(d.format(p=p), label) for d, label in VARIANTS]
        if any(d in r["models"] for d, _ in variants):
            L += ["### Cross-modal training-time modality dropout (simple encoder, unmasked test data)", "",
                  "| Setting | Macro-F1 | Macro AUROC | Balanced acc | " + f"{focus} recall |", "| --- | --- | --- | --- | --- |"]
            for d, label in variants:
                m = r["models"].get(d)
                if m is None:
                    L.append(f"| {label} | not run | | | |")
                    continue
                s = m["seed_mean_sd"]
                L.append(f"| {label} | {fmt(s['macro_f1'])} | {fmt(s['macro_auroc'])} | "
                         f"{fmt(s['balanced_accuracy'])} | {fmt(s['focus_recall'])} |")
            L.append("")
        if r["skipped"]:
            L += ["Not in these tables:", ""]
            L += [f"- `results/{d}`: {why}." for d, why in sorted(r["skipped"].items())]
            L.append("")

    L += ["## Notes", "",
          "- Late fusion here is the cross-fitted rule (`results/late_fusion`; weight chosen on the other four "
          "folds' OOF predictions). `results/baseline_comparison.md` reports the validation-weighted version.",
          "- README rule 7 asks for one device type per table. ResNet-50 was run on `mps`, everything else on `cpu`; "
          "the Device column shows this. It is not being rerun, so the paper should state that ResNet-50 was "
          "trained on a different device type.",
          "- The 4-class labels are mostly one physician's opinion, and physicians use the classes very differently; "
          "see `results/annotator.md`. A higher-agreement subset (n = 91) is in `results/baseline_comparison.md`.",
          "- The COVID label is self-reported status, and the clinical inputs come from the same questionnaire.",
          "- Seed SD covers initialisation and inner-split choice; the CI covers which recordings were evaluated. "
          "Folds are split by recording, not by participant (COUGHVID has no participant IDs).",
          "- Robustness to missing clinical data is not in this file: see `results/missingness.md`. Cross-modal "
          "masking results from `src/train.py` use one mask per rate and per-field masking only, so they are not "
          "directly comparable with that file yet.",
          "- Detailed 4-class tables (per-class results, natural missingness, subsets): `results/baseline_comparison.md`."]
    return "\n".join(L) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "main_results")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    args = parser.parse_args()

    results = {s: summarize_task(s, TASKS[s], args.results_dir, args.bootstrap) for s in args.tasks}
    text = render(results, args.bootstrap, {s: TASKS[s] for s in args.tasks})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".md").write_text(text)
    args.output.with_suffix(".json").write_text(json.dumps(
        {"seeds": SEEDS, "n_bootstrap": args.bootstrap, "tasks": results}, indent=2) + "\n")
    print(text)


if __name__ == "__main__":
    main()
