# src/eval/summarize_results.py
"""Build one results table from results/<tag>/<scheme>_seed<s>_fold<k>.json.

For each run: mean over the 5 folds per seed, then mean ± std over seeds.
Usage:
    python -m src.eval.summarize_results --scheme 4class
    python -m src.eval.summarize_results --scheme covid --positive covid \
        --use_rate cm_audio_only=1.0 covid_cm_audio_only=1.0
"""
import argparse
import json
import re
from collections import defaultdict

import numpy as np

from scripts.paths import PROJECT_ROOT

N_FOLDS = 5


def get_metrics(record, rate):
    if rate is not None and "metrics_by_mask_rate" in record:
        return record["metrics_by_mask_rate"][rate]
    return record["metrics"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheme", default="4class")
    parser.add_argument("--positive", default=None,
                        help="Class for average precision (e.g. covid); default: macro AP")
    parser.add_argument("--use_rate", nargs="*", default=[],
                        help="TAG=RATE pairs, e.g. covid_cm_audio_only=1.0")
    args = parser.parse_args()
    rates = dict(item.split("=") for item in args.use_rate)

    pattern = re.compile(rf"^{re.escape(args.scheme)}_seed(\d+)_fold(\d+)\.json$")
    rows = []
    for tag_dir in sorted((PROJECT_ROOT / "results").iterdir()):
        if not tag_dir.is_dir():
            continue
        by_seed = defaultdict(dict)
        for f in tag_dir.iterdir():
            m = pattern.match(f.name)
            if m:
                by_seed[int(m.group(1))][int(m.group(2))] = f
        seeds = [s for s, folds in by_seed.items() if len(folds) == N_FOLDS]
        if not seeds:
            continue

        per_seed = defaultdict(list)
        for s in sorted(seeds):
            fold_vals = defaultdict(list)
            for f in by_seed[s].values():
                met = get_metrics(json.load(open(f)), rates.get(tag_dir.name))
                fold_vals["F1"].append(met["macro_f1"])
                fold_vals["AUROC"].append(met["macro_auroc"])
                fold_vals["BalAcc"].append(met["balanced_accuracy"])
                ap = (met["per_class"][args.positive]["average_precision"]
                      if args.positive else met["macro_average_precision"])
                fold_vals["AP"].append(ap)
            for k, v in fold_vals.items():
                v = [x for x in v if x is not None]
                per_seed[k].append(np.mean(v))

        name = tag_dir.name + (f" (mask {rates[tag_dir.name]})" if tag_dir.name in rates else "")
        rows.append((name, len(seeds), {k: (np.mean(v), np.std(v)) for k, v in per_seed.items()}))

    ap_label = f"AP({args.positive})" if args.positive else "macro AP"
    print(f"| Model | Seeds | Macro-F1 | Macro AUROC | Balanced acc | {ap_label} |")
    print("| --- | --- | --- | --- | --- | --- |")
    for name, n, s in rows:
        cells = [f"{s[k][0]:.3f} ± {s[k][1]:.3f}" for k in ["F1", "AUROC", "BalAcc", "AP"]]
        print(f"| {name} | {n} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()