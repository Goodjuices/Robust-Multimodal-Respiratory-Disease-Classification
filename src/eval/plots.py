"""Paper figures from the shared results/ files.

    .venv/bin/python -m src.eval.plots            # every figure whose inputs exist

Writes PNG (300 dpi) and PDF to results/figures/:
1. robustness_<scheme>.*   Macro-F1 and macro AUROC vs. share of clinical fields
                           hidden at test time, one line per training setting
                           (src/train.py runs; metrics_by_mask_rate).
2. roc_<scheme>.*          ROC curves from out-of-fold predictions, one line per
                           model. 4-class: macro-average of one-vs-rest curves;
                           COVID: the "covid" class. The AUROC in each legend is
                           the table value (per fold, mean over folds, then over
                           seeds), not the area under the drawn curve.
   robustness_summary.*    Core figure: macro-F1 vs. share hidden for both tasks
                           on one 0-based scale, with dummy and audio-only lines.
3. confusion_4class.*      Row-normalized confusion matrices (summed over folds
                           and seeds) for the AST head and the cross-modal model.

Every number follows the team reporting rule (src/eval/protocol.py): metric per
outer fold, mean over the 5 folds, then mean ± SD over seeds. Bands are ± 1 SD
over seeds (training variability), not a confidence interval over recordings. Missing inputs are
skipped with a message, so the script can be rerun as results arrive.
"""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.eval.protocol import SEED_SD_DDOF, seed_mean_sd
RESULTS = ROOT/"results"
FIGURES = RESULTS/"figures"
SEEDS = [0, 1, 2]

# Validated categorical palette (light): fixed order, never cycled.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1)), (0, (1, 1)), (0, (8, 2))]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUES = ["#f0f5fc", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

# results/<tag> -> display name. Order = colour order, so a model keeps its colour.
ROBUSTNESS_RUNS = {
    "4class": {"cm_no_dropout": "No modality dropout", "cm_dropout0.1": "Dropout 0.1",
               "cross_modal": "Dropout 0.3 + 10% all (default)", "cm_dropout0.5": "Dropout 0.5"},
    "covid": {"covid_cm_no_dropout": "No modality dropout", "covid_cm_dropout0.1": "Dropout 0.1",
              "covid_cross_modal": "Dropout 0.3 + 10% all (default)", "covid_cm_dropout0.5": "Dropout 0.5"},
}
ROC_MODELS = {"cross_modal": "Cross-modal", "ast_head": "AST head (audio)", "early_fusion": "Early fusion",
              "late_fusion": "Late fusion", "tabm": "TabM (clinical)", "xgboost": "XGBoost (clinical)"}
COVID_ROC_TAGS = {"cross_modal": "covid_cross_modal"}  # COVID runs that live under another tag


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
        "savefig.dpi": 300, "savefig.bbox": "tight", "figure.facecolor": "white",
    })


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "pdf"]:
        fig.savefig(FIGURES/f"{name}.{ext}")
    plt.close(fig)
    print("saved", FIGURES/f"{name}.png")


def fold_records(tag, scheme):
    files = sorted((RESULTS/tag).glob(f"{scheme}_seed*_fold*.json"))
    return [json.loads(f.read_text()) for f in files]


# ---------------------------------------------------------------- 1. robustness
def robustness(scheme):
    rows = []
    for tag, label in ROBUSTNESS_RUNS[scheme].items():
        for r in fold_records(tag, scheme):
            for rate, m in r.get("metrics_by_mask_rate", {}).items():
                rows.append({"tag": tag, "label": label, "seed": r["seed"], "fold": r["fold"],
                             "rate": float(rate), "macro_f1": m["macro_f1"], "macro_auroc": m["macro_auroc"]})
    if not rows:
        print(f"robustness {scheme}: no src/train.py runs with metrics_by_mask_rate yet, skipped")
        return
    df = pd.DataFrame(rows)
    complete = df.groupby("tag").apply(lambda g: g[["seed", "fold"]].drop_duplicates().shape[0], include_groups=False)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharex=True, layout="constrained")
    for ax, metric, title in [(axes[0], "macro_f1", "Macro-F1"), (axes[1], "macro_auroc", "Macro AUROC")]:
        for i, (tag, label) in enumerate(ROBUSTNESS_RUNS[scheme].items()):
            g = df[df.tag == tag]
            if g.empty:
                continue
            per_seed = g.groupby(["seed", "rate"])[metric].mean().unstack("seed")  # mean over folds
            mean, sd = per_seed.mean(axis=1), per_seed.std(axis=1, ddof=SEED_SD_DDOF).fillna(0)
            ax.plot(mean.index, mean.values, color=SERIES[i], linestyle=LINESTYLES[i], marker=MARKERS[i],
                    markersize=4, linewidth=2, label=f"{label} (n={complete[tag]} runs)")
            ax.fill_between(mean.index, mean - sd, mean + sd, color=SERIES[i], alpha=0.15, linewidth=0)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Clinical fields hidden at test time")
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[0].set_ylabel("Score (mean ± SD over seeds)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2)
    task = "4-class" if scheme == "4class" else "COVID-19"
    fig.suptitle(f"Robustness to missing clinical fields ({task} task)", x=0.01, ha="left", fontsize=10)
    save(fig, f"robustness_{scheme}")


def fold_mean(tag, scheme, key="macro_f1"):
    """Table value of a run's main metric (per fold, mean over folds, then over seeds)."""
    per_seed = {}
    for r in fold_records(tag, scheme):
        per_seed.setdefault(r["seed"], []).append(r["metrics"][key])
    return seed_mean_sd([np.mean(v) for _, v in sorted(per_seed.items()) if len(v) == 5])[0]


def robustness_summary():
    """Both tasks side by side, macro-F1 on a shared 0-based axis: the dropout result at a glance."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True, layout="constrained")
    drawn = False
    for ax, scheme, task in [(axes[0], "covid", "COVID-19 vs healthy"), (axes[1], "4class", "4-class diagnosis")]:
        for i, (tag, label) in enumerate(ROBUSTNESS_RUNS[scheme].items()):
            rows = [(r["seed"], float(rate), m["macro_f1"]) for r in fold_records(tag, scheme)
                    for rate, m in r.get("metrics_by_mask_rate", {}).items()]
            if not rows:
                continue
            per_seed = pd.DataFrame(rows, columns=["seed", "rate", "f1"]).groupby(["seed", "rate"]).f1.mean().unstack("seed")
            mean, sd = per_seed.mean(axis=1), per_seed.std(axis=1, ddof=SEED_SD_DDOF).fillna(0)
            ax.plot(mean.index, mean.values, color=SERIES[i], linestyle=LINESTYLES[i], marker=MARKERS[i],
                    markersize=4, linewidth=2, label=label)
            ax.fill_between(mean.index, mean - sd, mean + sd, color=SERIES[i], alpha=0.15, linewidth=0)
            drawn = True
        audio_tag = "covid_cm_audio_only" if scheme == "covid" else "cm_audio_only"
        # Reference lines are named in the shared legend (values are in the tables).
        for value, text, style_ in [(fold_mean(audio_tag, scheme), "Audio-only model", "--"),
                                    (fold_mean("dummy", scheme), "Dummy (class prior)", ":")]:
            if value is not None:
                ax.axhline(value, color=MUTED, linestyle=style_, linewidth=1, label=text)
        ax.set_title(task, loc="left")
        ax.set_xlabel("Clinical fields hidden at test time")
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    if not drawn:
        plt.close(fig)
        return
    axes[0].set_ylim(0, 0.65)
    axes[0].set_ylabel("Macro-F1 (mean ± SD over seeds)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3,
               title="Cross-modal model, training-time modality dropout; grey: reference models")
    fig.suptitle("Modality dropout prevents collapse when clinical data are missing", x=0.01, ha="left", fontsize=10)
    save(fig, "robustness_summary")


# ---------------------------------------------------------------- 2. ROC
def oof(tag, scheme, seed):
    path = RESULTS/tag/f"{scheme}_seed{seed}_oof.csv"
    return pd.read_csv(path) if path.is_file() else None


def roc_points(frame, scheme, grid):
    classes = sorted(c[5:] for c in frame.columns if c.startswith("prob_"))
    targets = ["covid"] if scheme == "covid" else classes
    curves = []
    for c in targets:
        fpr, tpr, _ = roc_curve(frame.label == c, frame[f"prob_{c}"])
        curves.append(np.interp(grid, fpr, tpr, left=0))
    return np.mean(curves, axis=0)  # macro-average over classes (one curve if binary)


def fold_mean_auroc(tag, scheme):
    """Table value: macro AUROC per fold, mean over folds per seed, then mean over seeds."""
    records = fold_records(tag, scheme)
    per_seed = {}
    for r in records:
        per_seed.setdefault(r["seed"], []).append(r["metrics"]["macro_auroc"])
    complete = [np.mean(v) for s, v in sorted(per_seed.items()) if len(v) == 5]
    return seed_mean_sd(complete)[0] if complete else None


def roc(scheme):
    grid = np.linspace(0, 1, 201)
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=":", label="Chance")
    drawn = 0
    for i, (tag, label) in enumerate(ROC_MODELS.items()):
        source = COVID_ROC_TAGS.get(tag, tag) if scheme == "covid" else tag
        frames = [f for f in (oof(source, scheme, s) for s in SEEDS) if f is not None]
        if not frames:
            print(f"roc {scheme}: no OOF files for {source}, skipped")
            continue
        curves = np.array([roc_points(f, scheme, grid) for f in frames])
        mean = curves.mean(0)
        mean[0] = 0
        auroc = fold_mean_auroc(source, scheme)
        text = "n/a" if auroc is None else f"{auroc:.3f}"
        ax.plot(grid, mean, color=SERIES[i], linestyle=LINESTYLES[i], linewidth=2,
                label=f"{label}  AUROC {text}" + ("" if len(frames) == 3 else f" ({len(frames)} seed)"))
        drawn += 1
    if not drawn:
        plt.close(fig)
        return
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    what = "COVID-19 vs healthy" if scheme == "covid" else "4-class, macro-average one-vs-rest"
    ax.set_title(f"ROC, out-of-fold ({what})\nlegend: AUROC per fold, mean over folds and seeds", loc="left")
    ax.legend(loc="lower right", fontsize=8)
    save(fig, f"roc_{scheme}")


# ---------------------------------------------------------------- 3. confusion matrices
def confusion(scheme="4class", tags=(("ast_head", "AST head (audio)"), ("cross_modal", "Cross-modal"))):
    panels = []
    for tag, label in tags:
        records = fold_records(tag, scheme)
        if records:
            total = np.sum([r["metrics"]["confusion_matrix"] for r in records], axis=0)
            panels.append((label, records[0]["classes"], total, len(records)))
        else:
            print(f"confusion {scheme}: no results for {tag}, skipped")
    if not panels:
        return
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blues", BLUES)
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.6), squeeze=False,
                             sharey=True, layout="constrained")
    for i, (ax, (label, classes, total, n)) in enumerate(zip(axes[0], panels)):
        rates = total / total.sum(1, keepdims=True)
        ax.imshow(rates, cmap=cmap, vmin=0, vmax=1)
        for (r, c), v in np.ndenumerate(rates):
            ax.text(c, r, f"{v:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.55 else TEXT)
        names = [c.replace("other_infection", "other inf.") for c in classes]
        ax.set_xticks(range(len(classes)), names, rotation=30, ha="right")
        ax.set_yticks(range(len(classes)), names)
        ax.set_xlabel("Predicted")
        if i == 0:
            ax.set_ylabel("True")
        ax.grid(False)
        ax.set_title(f"{label}\n(row %, {n} fold runs pooled)", loc="left", fontsize=9)
    save(fig, f"confusion_{scheme}")


def main():
    style()
    for scheme in ["4class", "covid"]:
        robustness(scheme)
        roc(scheme)
    robustness_summary()
    confusion("4class")


if __name__ == "__main__":
    sys.exit(main())
