"""Annotator (expert) bias analysis for the 4-class task.

Run from the repository root:
    .venv/bin/python -m src.eval.annotator

96% of recordings in dataset.csv were labeled by a single physician, so the
4-class label is mostly one expert's judgement. This script measures how much
that matters, using only saved out-of-fold (OOF) predictions and cached
features (no deep model is retrained):

1. Cohort: label mix per expert (single-expert recordings), chi-square test,
   and agreement on the recordings that all experts labeled.
2. Assignment check: can the expert be predicted from audio or clinical
   inputs? Chance-level AUROC means recordings were assigned to experts at
   random, so label differences between experts reflect labeling habits, not
   different patients.
3. Per-expert performance of every saved model, plus the multi-expert subset.
4. Oracle prior correction: p'(c|x) ∝ p(c|x) · π_e(c) / π(c), with the
   expert's label prior π_e and the overall prior π estimated on the other
   four folds. The expert is unknown at deployment, so this is an upper
   bound on what label-prior shift between experts costs, not a usable model.

Outputs: results/annotator.md and results/annotator.json.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.paths import DATASET_CSV, FEATURES_DIR, METADATA_CSV
from src.data.clinical import encode_clinical
from src.eval.metrics import compute_metrics

CLASSES = ["healthy", "lower", "other_infection", "obstructive"]
SEEDS = [0, 1, 2]
EXPERTS = [1, 2, 3, 4]
DIAG_TO_4CLASS = {"healthy_cough": "healthy", "upper_infection": "other_infection",
                  "lower_infection": "lower", "COVID-19": "other_infection",
                  "obstructive_disease": "obstructive"}
# results/<dir> -> display name (shared layout written by train.py / export_results.py)
MODELS = {
    "ast_head": "AST head (audio)",
    "cm_audio_only": "Cross-modal, audio only",
    "cross_modal": "Cross-modal",
    "early_fusion": "Early fusion",
    "late_fusion": "Late fusion (cross-fitted)",
    "tabm": "TabM (clinical)",
    "xgboost": "XGBoost (clinical)",
    "dummy": "Dummy (class prior)",
}


# ---------------------------------------------------------------- cohort
def load_cohort(dataset_csv=DATASET_CSV, metadata_csv=METADATA_CSV):
    """dataset.csv plus `expert` (1-4, or 0 if several experts) and each expert's 4-class label."""
    data = pd.read_csv(dataset_csv)
    diag = [f"diagnosis_{e}" for e in EXPERTS]
    meta = pd.read_csv(metadata_csv, usecols=["uuid"] + diag)
    data = data.merge(meta, on="uuid", how="left", validate="one_to_one")
    labeled = data[diag].notna()
    if (labeled.sum(axis=1) != data["n_experts"]).any():
        raise ValueError("n_experts in dataset.csv disagrees with the raw diagnosis columns")
    data["expert"] = np.where(labeled.sum(axis=1) == 1, labeled.values.argmax(axis=1) + 1, 0)
    for e in EXPERTS:
        data[f"label_e{e}"] = data[f"diagnosis_{e}"].map(DIAG_TO_4CLASS)
    return data.drop(columns=diag)


def expert_label_mix(data):
    single = data[data.expert > 0]
    counts = pd.crosstab(single.expert, single.label_4class).reindex(columns=CLASSES, fill_value=0)
    chi2, p, dof, _ = chi2_contingency(counts.values)
    n = counts.values.sum()
    cramers_v = float(np.sqrt(chi2 / (n * (min(counts.shape) - 1))))
    return counts, {"chi2": float(chi2), "dof": int(dof), "p": float(p), "cramers_v": cramers_v}


def multi_expert_agreement(data):
    """Pairwise raw agreement and Fleiss' kappa on recordings labeled by every expert."""
    multi = data[data.expert == 0]
    labels = multi[[f"label_e{e}" for e in EXPERTS]].to_numpy()
    if labels.size == 0:
        return {"n": 0}
    pairs = [(i, j) for i in range(len(EXPERTS)) for j in range(i + 1, len(EXPERTS))]
    pairwise = {f"{EXPERTS[i]}-{EXPERTS[j]}": float(np.mean(labels[:, i] == labels[:, j])) for i, j in pairs}
    # Fleiss' kappa (all raters label every item)
    counts = np.stack([(labels == c).sum(axis=1) for c in CLASSES], axis=1).astype(float)
    k = labels.shape[1]
    p_item = ((counts ** 2).sum(axis=1) - k) / (k * (k - 1))
    p_class = counts.sum(axis=0) / counts.sum()
    p_e = (p_class ** 2).sum()
    kappa = float((p_item.mean() - p_e) / (1 - p_e))
    unanimous = float(np.mean((labels == labels[:, :1]).all(axis=1)))
    per_expert_mix = {e: pd.Series(labels[:, i]).value_counts(normalize=True).reindex(CLASSES, fill_value=0)
                      .round(3).to_dict() for i, e in enumerate(EXPERTS)}
    return {"n": int(len(multi)), "fleiss_kappa": kappa, "unanimous": unanimous,
            "pairwise_agreement": pairwise, "label_mix_on_shared": per_expert_mix}


# ---------------------------------------------------------------- assignment check
def expert_predictability(data, pooled):
    """OOF AUROC (one-vs-rest, macro) for predicting the expert from each input set."""
    single = data[data.expert > 0].reset_index(drop=True)
    y = single.expert.to_numpy()
    values, missing = encode_clinical(single)
    gender = np.eye(4)[values[:, 1].astype(int)] * ~missing[:, 1:2]
    clinical = np.column_stack([np.where(missing[:, 0], 0, values[:, 0]), gender,
                                values[:, 2:], missing.astype(float)])
    inputs = {
        "Audio (pooled AST)": pooled[single.row.to_numpy()],
        "Clinical (11 columns)": clinical,
        "Recording length + cough score": single[["orig_seconds", "cough_detected"]].to_numpy(),
    }
    out = {}
    for name, x in inputs.items():
        prob = np.zeros((len(y), len(EXPERTS)))
        for fold in sorted(single.fold.unique()):
            test = single.fold.to_numpy() == fold
            model = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000))
            model.fit(x[~test], y[~test])
            prob[test] = model.predict_proba(x[test])
        out[name] = float(roc_auc_score(y, prob, multi_class="ovr", average="macro"))
    return out


# ---------------------------------------------------------------- per-expert performance
def load_oof(model, seed, data, results_dir):
    path = results_dir / model / f"4class_seed{seed}_oof.csv"
    if not path.exists():
        return None
    pred = pd.read_csv(path).set_index("uuid")
    if set(pred.index) != set(data.uuid) or pred.index.duplicated().any():
        raise ValueError(f"{path}: UUIDs do not match dataset.csv one-to-one")
    pred = pred.loc[data.uuid]
    if (pred["label"].to_numpy() != data.label_4class.to_numpy()).any():
        raise ValueError(f"{path}: labels disagree with dataset.csv")
    prob = pred[[f"prob_{c}" for c in CLASSES]].to_numpy(dtype=float)  # map columns by name
    return prob / prob.sum(axis=1, keepdims=True)


def prior_correct(prob, data):
    """Oracle prior correction for single-expert rows; priors from the other folds only."""
    out = prob.copy()
    y = data.label_4class.to_numpy()
    for fold in sorted(data.fold.unique()):
        train = data.fold.to_numpy() != fold
        overall = np.array([(y[train] == c).mean() for c in CLASSES])
        for e in EXPERTS:
            sel_train = train & (data.expert.to_numpy() == e)
            # add-one smoothing keeps rare classes (expert 1 obstructive) from going to zero
            prior_e = np.array([(y[sel_train] == c).sum() + 1 for c in CLASSES], dtype=float)
            prior_e /= prior_e.sum()
            rows = (data.fold.to_numpy() == fold) & (data.expert.to_numpy() == e)
            out[rows] = prob[rows] * prior_e / overall
    return out / out.sum(axis=1, keepdims=True)


def multi_vs_random(y, prob, data, n_draws=2000, seed=0):
    """Is the multi-expert subset easier than a random single-expert subset of the same size?

    Draws subsets of single-expert recordings with the multi-expert subset's class counts and
    returns the seed-averaged macro AUROC on the multi-expert subset, the draws' mean and 95%
    range, and the share of draws at or above the observed value.
    """
    multi = np.where(data.expert.to_numpy() == 0)[0]
    single = data.expert.to_numpy() > 0
    rng = np.random.default_rng(seed)
    pools = {c: np.where(single & (y == c))[0] for c in CLASSES}
    need = {c: int((y[multi] == c).sum()) for c in CLASSES}
    onehot = np.stack([y == c for c in CLASSES], axis=1)

    def auroc(rows):
        return float(np.mean([roc_auc_score(onehot[rows, k], prob[rows, k]) for k in range(len(CLASSES))]))

    observed = auroc(multi)
    draws = np.array([auroc(np.concatenate([rng.choice(pools[c], need[c], replace=False) for c in CLASSES]))
                      for _ in range(n_draws)])
    return {"observed": observed, "random_mean": float(draws.mean()),
            "random_lo": float(np.quantile(draws, 0.025)), "random_hi": float(np.quantile(draws, 0.975)),
            "p_at_least": float((draws >= observed).mean())}


def scores(y, prob):
    m = compute_metrics(y, prob, CLASSES)
    return {"macro_f1": m["macro_f1"], "macro_auroc": m["macro_auroc"],
            "balanced_accuracy": m["balanced_accuracy"],
            "obstructive_recall": m["per_class"]["obstructive"]["recall"]}


def groups(data):
    g = {"All": np.ones(len(data), bool)}
    for e in EXPERTS:
        g[f"Expert {e}"] = data.expert.to_numpy() == e
    g["Multi-expert (all 4)"] = data.expert.to_numpy() == 0
    return g


def per_expert_results(data, results_dir):
    y = data.label_4class.to_numpy()
    out, skipped = {}, []
    for model, name in MODELS.items():
        probs = {s: load_oof(model, s, data, results_dir) for s in SEEDS}
        probs = {s: p for s, p in probs.items() if p is not None}
        if not probs:
            skipped.append(model)
            continue
        rows = {}
        for gname, sel in groups(data).items():
            per_seed = [scores(y[sel], p[sel]) for p in probs.values()]
            rows[gname] = per_seed
        corrected = [scores(y, prior_correct(p, data)) for p in probs.values()]
        corrected_single = [scores(y[data.expert > 0], prior_correct(p, data)[data.expert > 0])
                            for p in probs.values()]
        plain_single = [scores(y[data.expert > 0], p[data.expert > 0]) for p in probs.values()]
        out[name] = {"seeds": sorted(probs), "groups": rows, "oracle_prior": corrected,
                     "multi_vs_random": multi_vs_random(y, np.mean(list(probs.values()), axis=0), data),
                     "oracle_prior_single": corrected_single, "plain_single": plain_single}
    return out, skipped


# ---------------------------------------------------------------- report
def ms(values, key, digits=3):
    v = [r[key] for r in values if r[key] is not None]
    if not v:
        return "–"
    if len(v) == 1:
        return f"{v[0]:.{digits}f}"
    return f"{np.mean(v):.{digits}f} ± {np.std(v, ddof=1):.{digits}f}"


def mean_of(values, key):
    v = [r[key] for r in values if r[key] is not None]
    return float(np.mean(v)) if v else None


def render(mix, mix_test, agreement, predictability, perf, skipped, data):
    pct = mix.div(mix.sum(axis=1), axis=0)
    L = ["# Annotator bias analysis (4-class)", "",
         "Generated by `python -m src.eval.annotator`; do not edit by hand. "
         "Design and interpretation: `docs/annotator_bias_Nov19.md`.", ""]
    n_single = int((data.expert > 0).sum())
    L += [f"{n_single} of {len(data)} recordings ({n_single / len(data):.0%}) were labeled by one expert; "
          f"{agreement['n']} were labeled by all four. No recording has 2 or 3 experts.", ""]

    L += ["## 1. Label mix per expert (single-expert recordings)", "",
          "| Expert | n | " + " | ".join(CLASSES) + " |", "| --- | --- | " + " | ".join(["---"] * 4) + " |"]
    for e, row in pct.iterrows():
        L.append(f"| {e} | {int(mix.loc[e].sum())} | " + " | ".join(f"{row[c]:.0%} ({mix.loc[e, c]})" for c in CLASSES) + " |")
    total = mix.sum()
    L.append("| All single | " + str(int(total.sum())) + " | " +
             " | ".join(f"{total[c] / total.sum():.0%} ({total[c]})" for c in CLASSES) + " |")
    L += ["", f"Chi-square test of independence (expert × label): χ² = {mix_test['chi2']:.1f}, "
          f"df = {mix_test['dof']}, p = {mix_test['p']:.1e}, Cramér's V = {mix_test['cramers_v']:.2f}.", ""]

    L += ["## 2. Agreement on the recordings all four experts labeled", "",
          f"n = {agreement['n']}. Fleiss' κ = {agreement['fleiss_kappa']:.2f}; "
          f"all four agree on {agreement['unanimous']:.0%} of recordings.", "",
          "| Pair | " + " | ".join(agreement["pairwise_agreement"]) + " |",
          "| --- | " + " | ".join(["---"] * len(agreement["pairwise_agreement"])) + " |",
          "| Raw agreement | " + " | ".join(f"{v:.0%}" for v in agreement["pairwise_agreement"].values()) + " |", "",
          "Label mix each expert gave to these same recordings:", "",
          "| Expert | " + " | ".join(CLASSES) + " |", "| --- | " + " | ".join(["---"] * 4) + " |"]
    for e, m in agreement["label_mix_on_shared"].items():
        L.append(f"| {e} | " + " | ".join(f"{m[c]:.0%}" for c in CLASSES) + " |")
    L += ["", "On identical recordings the experts still differ in the same direction as in Section 1, "
          "so the differences are labeling habits, not different patients.", ""]

    L += ["## 3. Was assignment to experts random?", "",
          "Logistic regression predicting the expert (single-expert recordings, dataset.csv folds), "
          "OOF macro one-vs-rest AUROC. 0.5 = no information.", "",
          "| Input | AUROC |", "| --- | --- |"]
    L += [f"| {k} | {v:.3f} |" for k, v in predictability.items()]
    L += [""]

    L += ["## 4. Model performance per expert", "",
          "Pooled OOF metric within each group, mean ± SD over seeds. "
          "Each group has about 550–650 recordings (multi-expert: 91), so differences of a few points are noise.", ""]
    for key, title in [("macro_f1", "Macro-F1"), ("macro_auroc", "Macro AUROC"),
                       ("obstructive_recall", "Obstructive recall")]:
        gnames = list(groups(data))
        L += [f"### {title}", "", "| Model | " + " | ".join(gnames) + " |",
              "| --- | " + " | ".join(["---"] * len(gnames)) + " |"]
        for name, r in perf.items():
            L.append(f"| {name} | " + " | ".join(ms(r["groups"][g], key) for g in gnames) + " |")
        L.append("")
    y = data.label_4class.to_numpy()
    L += ["Obstructive positives per group: " + ", ".join(
        f"{g} {int((y[sel] == 'obstructive').sum())}" for g, sel in groups(data).items())
        + ". Obstructive recall in the small groups (Expert 1, Multi-expert) rests on a handful of recordings.", ""]
    L += ["### Is the multi-expert subset easier than chance would give?", "",
          f"Seed-averaged probabilities. Random draws: {agreement['n']} single-expert recordings with the same "
          "class counts as the multi-expert subset (2000 draws). p = share of draws with AUROC at or above the observed value.", "",
          "| Model | Multi-expert AUROC | Random subsets, mean [95% range] | p |", "| --- | --- | --- | --- |"]
    for name, r in perf.items():
        m = r["multi_vs_random"]
        L.append(f"| {name} | {m['observed']:.3f} | {m['random_mean']:.3f} [{m['random_lo']:.3f}, {m['random_hi']:.3f}] | {m['p_at_least']:.3f} |")
    L.append("")

    L += ["## 5. Oracle prior correction (upper bound, not a deployable model)", "",
          "Probabilities reweighted by the labeling expert's class prior "
          "(estimated on the other four folds, add-one smoothing). Single-expert recordings only; "
          "the 91 multi-expert recordings are left out because they have no single expert.", "",
          "| Model | Macro-F1 | → corrected | Macro AUROC | → corrected | Obstructive recall | → corrected |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for name, r in perf.items():
        a, b = r["plain_single"], r["oracle_prior_single"]
        L.append(f"| {name} | {ms(a, 'macro_f1')} | {ms(b, 'macro_f1')} | {ms(a, 'macro_auroc')} | "
                 f"{ms(b, 'macro_auroc')} | {ms(a, 'obstructive_recall')} | {ms(b, 'obstructive_recall')} |")
    L += ["", "The Dummy row is the gain from knowing the expert alone, with no audio or clinical input.", ""]
    if skipped:
        L += [f"Skipped (no OOF files): {', '.join(skipped)}.", ""]
    L += ["## Notes", "",
          "- Expert identity is taken from which `diagnosis_<k>` column is filled in `metadata_compiled.csv`; "
          "COUGHVID keeps each physician in the same column.",
          "- All metrics reuse `compute_metrics`; OOF files are matched to dataset.csv by UUID and by class-name columns.",
          "- Exception to the team reporting rule (per fold, then averaged): metrics here pool the five test folds "
          "within each expert group, because per-fold expert groups are too small (about 110-145 recordings, "
          "2-16 obstructive). The `All` column therefore differs slightly from the paper tables.",
          "- Section 3 uses a strongly regularized linear model (C = 0.01). A higher AUROC with a more flexible model "
          "would still not mean the expert is knowable at test time."]
    return "\n".join(L) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "annotator")
    args = parser.parse_args()

    data = load_cohort()
    feat_index = pd.read_csv(FEATURES_DIR / "index.csv")
    data = data.merge(feat_index[["uuid", "row"]], on="uuid", validate="one_to_one")
    audio_index = pd.read_csv(ROOT / "data" / "processed" / "audio_index.csv")
    data = data.merge(audio_index[["uuid", "orig_seconds"]], on="uuid", validate="one_to_one")
    pooled = np.load(FEATURES_DIR / "pooled.npy").astype(np.float32)

    mix, mix_test = expert_label_mix(data)
    agreement = multi_expert_agreement(data)
    predictability = expert_predictability(data, pooled)
    perf, skipped = per_expert_results(data, args.results_dir)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".md").write_text(
        render(mix, mix_test, agreement, predictability, perf, skipped, data))
    summary = {
        "label_mix_counts": {int(e): row.to_dict() for e, row in mix.iterrows()},
        "label_mix_test": mix_test, "multi_expert_agreement": agreement,
        "expert_predictability_auroc": predictability,
        "per_expert": {name: {"seeds": r["seeds"],
                              "groups": {g: {k: mean_of(v, k) for k in v[0]} for g, v in r["groups"].items()},
                              "multi_vs_random": r["multi_vs_random"],
                              "single_plain": {k: mean_of(r["plain_single"], k) for k in r["plain_single"][0]},
                              "single_oracle_prior": {k: mean_of(r["oracle_prior_single"], k)
                                                      for k in r["oracle_prior_single"][0]}}
                       for name, r in perf.items()},
        "skipped": skipped,
    }
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"Wrote {args.output.with_suffix('.md')} and .json")


if __name__ == "__main__":
    main()
