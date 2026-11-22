# src/eval/paired_test.py
"""Paired comparison of two runs over matching (seed, fold) pairs.

Uses the Wilcoxon signed-rank test on per-fold differences (A minus B).
Usage:
    python -m src.eval.paired_test --scheme covid --a covid_cross_modal --b tabm \
        --metric macro_auroc
    python -m src.eval.paired_test --scheme covid --a covid_cross_modal --b late_fusion \
        --metric ap --positive covid
"""
import argparse
import json
import re

import numpy as np
from scipy.stats import wilcoxon

from scripts.paths import PROJECT_ROOT


def load(tag, scheme, metric, positive, rate):
    pattern = re.compile(rf"^{re.escape(scheme)}_seed(\d+)_fold(\d+)\.json$")
    values = {}
    for f in (PROJECT_ROOT / "results" / tag).iterdir():
        m = pattern.match(f.name)
        if not m:
            continue
        r = json.load(open(f))
        met = r["metrics_by_mask_rate"][rate] if rate else r["metrics"]
        if metric == "ap":
            v = (met["per_class"][positive]["average_precision"]
                 if positive else met["macro_average_precision"])
        else:
            v = met[metric]
        values[(int(m.group(1)), int(m.group(2)))] = v
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheme", default="4class")
    parser.add_argument("--a", required=True, help="Results folder of model A")
    parser.add_argument("--b", required=True, help="Results folder of model B")
    parser.add_argument("--metric", default="macro_auroc",
                        choices=["macro_f1", "macro_auroc", "balanced_accuracy", "ap"])
    parser.add_argument("--positive", default=None, help="Class for AP, e.g. covid")
    parser.add_argument("--rate_a", default=None, help="Mask rate for A, e.g. 1.0")
    parser.add_argument("--rate_b", default=None, help="Mask rate for B, e.g. 1.0")
    args = parser.parse_args()

    a = load(args.a, args.scheme, args.metric, args.positive, args.rate_a)
    b = load(args.b, args.scheme, args.metric, args.positive, args.rate_b)
    keys = sorted(set(a) & set(b))
    diffs = np.array([a[k] - b[k] for k in keys])

    stat, p = wilcoxon(diffs)
    print(f"{args.a} vs {args.b} | {args.scheme} | {args.metric}")
    print(f"Pairs: {len(keys)} | mean A {np.mean([a[k] for k in keys]):.3f} | "
          f"mean B {np.mean([b[k] for k in keys]):.3f}")
    print(f"Mean difference (A - B): {diffs.mean():+.4f} | A better in {(diffs > 0).sum()}/{len(keys)}")
    print(f"Wilcoxon signed-rank: statistic {stat:.1f}, p = {p:.4f}")


if __name__ == "__main__":
    main()