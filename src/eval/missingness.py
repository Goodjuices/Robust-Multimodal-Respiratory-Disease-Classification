"""Controlled clinical-missingness experiments (artificial masking at test time).

Run from the repository root:
    .venv/bin/python -m src.eval.missingness            # about 6 minutes on CPU
    .venv/bin/python -m src.eval.missingness --seeds 0 --repeats 2   # quick check

What is masked (clinical fields only; audio is never masked here):
* field  : every OBSERVED clinical cell (age, gender, respiratory_condition,
           fever_muscle_pain) of a test recording is removed independently with
           probability r.
* record : the whole clinical questionnaire of a test recording is removed
           with probability r (the "entire clinical modality missing" case).
Rates r = 0, 0.1, ..., 0.5. Masked cells become NaN in a copy of dataset.csv,
so they are encoded exactly like naturally missing answers (placeholder +
missing flag). Naturally missing cells stay missing at every rate.

Masks depend only on (mask type, rate, repeat), never on model or seed, so all
models see identical masks (paired comparison). Masking touches outer-test
rows only; training and validation are untouched. Every model is retrained
here with the shared protocol and the same code as its saved run; the rate-0
predictions are compared with the saved runs as a check.

Models:
  TabM, XGBoost              clinical only (baselines/tabular.py)
  Audio only                 early-none control; unaffected by masking (flat reference)
  Early fusion               early-all (values + flags)
  Early fusion, values only  early-values (no flags; a masked field looks like 0 / mean)
  Early fusion + dropout     early-all trained with clinical field dropout
                             (p_record = 0.2, p_field = 0.2, fixed a priori)
  Late fusion (TabM)         w from unmasked validation; TabM sees the masked
                             input. No special fallback for missing records.

Reported per model (team reporting rule, src/eval/protocol.py): the metric is
computed on each outer test fold, averaged over the 5 folds and the masks, then
mean ± SD over seeds; degradation = metric(r) - metric(0) for the same model and
seed. Outputs: results/missingness.{md,json,csv} (the CSV has one row per
model, seed, fold, mask type, rate and mask).
"""
import argparse
import json
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from baselines.tabular import CLASSES, design_matrix, fit_model, split_rows
from src.data.clinical import ClinicalPreprocessor
from src.eval.metrics import compute_metrics
from src.eval.protocol import PROTOCOL_NAME, REPORTING_RULE, SEED_SD_DDOF
from src.models.fusion_baselines import CLINICAL_COLUMNS, CLINICAL_FIELDS, choose_weight, fit_early, load_inputs

RATES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
MASK_TYPES = ["field", "record"]
DROPOUT = (0.2, 0.2)  # (p_record, p_field) for the dropout-trained model; not tuned.
MODELS = ["TabM", "XGBoost", "Audio only", "Early fusion", "Early fusion, values only",
          "Early fusion + dropout", "Late fusion (TabM)"]
SAVED = {  # model -> saved run directory prefix (for the rate-0 check)
    "TabM": ("tabular", "tabm", "_cw-balanced"), "XGBoost": ("tabular", "xgboost", "_cw-balanced"),
    "Audio only": ("fusion", "early-none", ""), "Early fusion": ("fusion", "early-all", ""),
    "Early fusion, values only": ("fusion", "early-values", ""), "Late fusion (TabM)": ("fusion", "late-tabm", ""),
}
KEYS = ["macro_f1", "macro_auroc", "balanced_accuracy", "obstructive_recall", "obstructive_auroc"]


def make_mask(observed, mask_type, rate, repeat):
    """Boolean [N,4]: cells to remove. Seeded by (type, rate, repeat) only."""
    rng = np.random.default_rng([MASK_TYPES.index(mask_type), int(round(rate * 100)), repeat])
    if mask_type == "field":
        return observed & (rng.random(observed.shape) < rate)
    return observed & (rng.random(len(observed)) < rate)[:, None]


def masked_frame(df, mask):
    frame = df.copy()
    for j, field in enumerate(CLINICAL_FIELDS):
        frame[field] = frame[field].astype(object)
        frame.loc[mask[:, j], field] = np.nan
    return frame


def tabular_predictor(df, model, fold, seed):
    """Retrain a tabular model exactly as baselines/tabular.py does."""
    train, valid, test = split_rows(df, fold, seed, protocol="shared")
    pre = ClinicalPreprocessor().fit(df.iloc[train])
    y = df.label_4class.map({c: j for j, c in enumerate(CLASSES)}).to_numpy()
    args = SimpleNamespace(model=model, seed=seed, smoke=False, threads=2, epochs=100, device="cpu",
                           class_weight="balanced", tabpfn_checkpoint=None)
    random.seed(seed)
    np.random.seed(seed)
    predict, _ = fit_model(args, design_matrix(pre, df.iloc[train])[0], y[train],
                           design_matrix(pre, df.iloc[valid])[0], y[valid])
    return valid, test, lambda frame, rows: predict(design_matrix(pre, frame.iloc[rows])[0])


def saved_predictions(roots, model, fold, seed):
    root, prefix, suffix = SAVED[model]
    path = roots[root]/f"{prefix}_fold{fold}_seed{seed}_{PROTOCOL_NAME}{suffix}"/"predictions.csv"
    if not path.is_file():
        return None
    return pd.read_csv(path).set_index("uuid")[[f"prob_{c}" for c in CLASSES]]


def summarize(y, probs):
    m = compute_metrics(y, probs, CLASSES)
    return {"macro_f1": m["macro_f1"], "macro_auroc": m["macro_auroc"],
            "balanced_accuracy": m["balanced_accuracy"],
            "obstructive_recall": m["per_class"]["obstructive"]["recall"],
            "obstructive_auroc": m["per_class"]["obstructive"]["auroc"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--dataset", type=Path, default=ROOT/"data/processed/dataset.csv")
    parser.add_argument("--features-dir", type=Path, default=ROOT/"data/processed/features")
    parser.add_argument("--tabular-dir", type=Path, default=ROOT/"data/processed/tabular/full")
    parser.add_argument("--fusion-dir", type=Path, default=ROOT/"data/processed/fusion/full")
    parser.add_argument("--output", type=Path, default=ROOT/"results/missingness")
    args = parser.parse_args()

    df, audio = load_inputs(args.dataset, args.features_dir)
    n = len(df)
    y = df.label_4class.map({c: j for j, c in enumerate(CLASSES)}).to_numpy()
    observed = ~df[CLINICAL_FIELDS].isna().to_numpy()
    masks = {(t, r, k): make_mask(observed, t, r, k) for t in MASK_TYPES for r in RATES for k in range(args.repeats)}
    frames = {key: masked_frame(df, mask) for key, mask in masks.items()}
    roots = {"tabular": args.tabular_dir, "fusion": args.fusion_dir}

    rows, checks, weights = [], [], []
    for seed in args.seeds:
        oof = {(m, key): np.zeros((n, 4)) for m in MODELS for key in masks}
        for fold in range(5):
            start = time.perf_counter()
            predictors = {}
            for model, name in [("TabM", "tabm"), ("XGBoost", "xgboost")]:
                valid, test, predictors[model] = tabular_predictor(df, name, fold, seed)
            for model, columns, dropout in [("Audio only", "none", None), ("Early fusion", "all", None),
                                            ("Early fusion, values only", "values", None),
                                            ("Early fusion + dropout", "all", DROPOUT)]:
                valid_e, test_e, predictors[model], _ = fit_early(df, audio, fold, seed, CLINICAL_COLUMNS[columns],
                                                                   "cpu", dropout)
            assert set(valid_e) == set(valid) and set(test_e) == set(test)
            w, _ = choose_weight(y[valid], predictors["Audio only"](df, valid), predictors["TabM"](df, valid))
            weights.append({"seed": seed, "fold": fold, "audio_weight": w})
            audio_test = predictors["Audio only"](df, test)
            fold_probs = {}
            for key, frame in frames.items():
                tabm = predictors["TabM"](frame, test)
                for model in MODELS:
                    if model == "Audio only":
                        prob = audio_test
                    elif model == "TabM":
                        prob = tabm
                    elif model == "Late fusion (TabM)":
                        prob = w * audio_test + (1 - w) * tabm
                    else:
                        prob = predictors[model](frame, test)
                    oof[(model, key)][test] = prob
                    fold_probs[(model, key)] = prob
            # Metrics on this outer test fold (reporting rule: per fold, then averaged).
            for (model, (mask_type, rate, repeat)), prob in fold_probs.items():
                removed = masks[(mask_type, rate, repeat)][test]
                missing = (~observed[test]) | removed
                rows.append({"model": model, "seed": seed, "fold": fold, "mask_type": mask_type, "rate": rate,
                             "repeat": repeat, "cells_missing": float(missing.mean()),
                             "records_all_missing": float(missing.all(1).mean()),
                             **summarize(y[test], prob)})
            # Check: unmasked predictions must match the saved runs.
            for model in SAVED:
                saved = saved_predictions(roots, model, fold, seed)
                if saved is not None:
                    ours = oof[(model, ("field", 0.0, 0))][test]
                    diff = np.abs(ours - saved.loc[df.uuid.iloc[test]].to_numpy()).max()
                    checks.append({"model": model, "seed": seed, "fold": fold, "max_abs_diff": float(diff)})
            print(f"seed {seed} fold {fold}: {time.perf_counter() - start:.0f}s, late-fusion w={w:.2f}", flush=True)

    table = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output.with_suffix(".csv"), index=False)
    check = pd.DataFrame(checks).groupby("model").max_abs_diff.max().to_dict()
    summary = aggregate(table)
    args.output.with_suffix(".json").write_text(json.dumps(
        {"rates": RATES, "mask_types": MASK_TYPES, "repeats": args.repeats, "seeds": args.seeds,
         "dropout": {"p_record": DROPOUT[0], "p_field": DROPOUT[1]},
         "rate0_max_abs_diff_vs_saved_runs": check, "late_fusion_weights": weights,
         "summary": summary}, indent=2) + "\n")
    args.output.with_suffix(".md").write_text(render(summary, check, args, table))
    print(args.output.with_suffix(".md").read_text())


def aggregate(table):
    """Mean over folds and repeats per seed, then mean/SD over seeds, for value and drop."""
    per_seed = table.groupby(["model", "mask_type", "rate", "seed"])[KEYS + ["cells_missing", "records_all_missing"]].mean()
    base = per_seed.xs(0.0, level="rate")
    out = {}
    for (model, mask_type, rate), group in per_seed.groupby(level=["model", "mask_type", "rate"]):
        drop = group[KEYS].droplevel(["model", "mask_type", "rate"]) - base.xs((model, mask_type))[KEYS]
        entry = {"cells_missing": float(group.cells_missing.mean()),
                 "records_all_missing": float(group.records_all_missing.mean())}
        for key in KEYS:
            entry[key] = [float(group[key].mean()), float(group[key].std(ddof=SEED_SD_DDOF)) if len(group) > 1 else 0.0]
            entry[f"{key}_drop"] = [float(drop[key].mean()),
                                    float(drop[key].std(ddof=SEED_SD_DDOF)) if len(drop) > 1 else 0.0]
        out.setdefault(model, {}).setdefault(mask_type, {})[str(rate)] = entry
    return out


def render(summary, check, args, table):
    def cell(entry, key):
        mean, sd = entry[key]
        return f"{mean:.3f} ± {sd:.3f}"

    def dcell(entry, key):
        mean, sd = entry[f"{key}_drop"]
        return f"{mean:+.3f} ± {sd:.3f}"

    lines = ["# Clinical missingness experiments (4-class)", "",
             "Generated by `python -m src.eval.missingness`; do not edit by hand. Design: `docs/missingness_Nov21.md`.", "",
             f"Seeds {args.seeds}, {args.repeats} masks per (type, rate), shared across models. Values: "
             f"{REPORTING_RULE}; each fold's value is first averaged over the masks. Δ = metric(rate) − metric(0) "
             "for the same model and seed. Audio is never masked, so the audio-only row is a constant reference.", ""]
    for mask_type, title in [("field", "Field masking: each observed clinical answer removed with probability r"),
                             ("record", "Record masking: whole clinical questionnaire removed with probability r")]:
        rates = [str(r) for r in RATES]
        example = summary[MODELS[0]][mask_type]
        lines += [f"## {title}", "",
                  "Actual missingness (natural + masked): cells " +
                  ", ".join(f"r={float(r):.1f}: {example[r]['cells_missing']:.2f}" for r in rates) +
                  "; records with no clinical data " +
                  ", ".join(f"{example[r]['records_all_missing']:.2f}" for r in rates) + ".", ""]
        for key, label in [("macro_auroc", "Macro AUROC"), ("macro_f1", "Macro-F1")]:
            lines += [f"### {label}", "", "| Model | " + " | ".join(f"r={float(r):.1f}" for r in rates) +
                      " | Δ at r=0.5 |", "| --- " * (len(rates) + 2) + "|"]
            for model in MODELS:
                e = summary[model][mask_type]
                lines.append(f"| {model} | " + " | ".join(cell(e[r], key) for r in rates) +
                             f" | {dcell(e['0.5'], key)} |")
            lines.append("")
        lines += ["### Obstructive recall", "", "| Model | r=0.0 | r=0.5 | Δ |", "| --- | --- | --- | --- |"]
        for model in MODELS:
            e = summary[model][mask_type]
            lines.append(f"| {model} | {cell(e['0.0'], 'obstructive_recall')} | "
                         f"{cell(e['0.5'], 'obstructive_recall')} | {dcell(e['0.5'], 'obstructive_recall')} |")
        lines.append("")
    lines += ["## Checks", "",
              "Maximum absolute probability difference between the retrained unmasked models and the saved runs "
              "(values up to ~1e-5 are rounding in the saved CSV files, i.e. the same models):", ""]
    lines += [f"- {model}: {value:.1e}" for model, value in check.items()]
    lines += ["- Early fusion + dropout has no saved run; its r=0 row is its unmasked result.", "",
              "## Notes", "",
              "- Only outer-test clinical answers are masked; models are trained on the real data (except the "
              "dropout model, which sees random training-time dropout).",
              "- Seed SD covers training randomness; mask-to-mask variation is averaged out. No CI over recordings "
              "is given here; see `results/baseline_comparison.md` for the unmasked uncertainty.",
              "- Naturally missing records are reported separately in `results/baseline_comparison.md`; that "
              "subgroup is not a controlled experiment."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
