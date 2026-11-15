"""Copy finished tabular runs into the shared results/ layout used by Hengyu's code.

    .venv/bin/python baselines/export_results.py            # both tasks, all models with complete runs

For every model, task and seed with all five folds present, writes
    results/<model>/<scheme>_seed<s>_fold<k>.json
    results/<model>/<scheme>_seed<s>_oof.csv
with scheme "4class" (main task) or "covid". Class columns and compute_metrics
use ALPHABETICAL class order, matching src/train.py and results/ast_head:
    4class: healthy, lower, obstructive, other_infection
    covid:  covid, healthy
Metrics are recomputed from the saved predictions in that order (the runs
themselves store the main task in CLASSES order). Nothing is retrained.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from baselines.tabular import TASKS
from src.eval.metrics import compute_metrics
from src.eval.protocol import PROTOCOL_NAME

# results/<name> -> (run folder under data/processed[/covid]/, run prefix, suffix)
MODELS = {"dummy": ("tabular", "dummy", ""), "xgboost": ("tabular", "xgboost", "_cw-balanced"),
          "tabm": ("tabular", "tabm", "_cw-balanced"), "tabpfn": ("tabular", "tabpfn", "_cw-balanced"),
          "early_fusion": ("fusion", "early-all", "")}
SCHEMES = {"main": "4class", "covid": "covid"}


def export(task, model, kind, prefix, suffix, seeds=(0, 1, 2)):
    label, run_classes = TASKS[task]
    classes = sorted(run_classes)
    scheme = SCHEMES[task]
    run_root = ROOT/"data/processed"/("" if task == "main" else "covid")/kind/"full"
    data = pd.read_csv(ROOT/"data/processed"/("dataset.csv" if task == "main" else "covid/dataset.csv"))
    truth = data.set_index("uuid")
    out_dir = ROOT/"results"/model
    written = []
    for seed in seeds:
        dirs = [run_root/f"{prefix}_fold{k}_seed{seed}_{PROTOCOL_NAME}{suffix}" for k in range(5)]
        if not all((d/"predictions.csv").is_file() for d in dirs):
            continue
        parts = []
        for fold, directory in enumerate(dirs):
            report = json.loads((directory/"metrics.json").read_text())
            if report.get("task", "main") != task:
                raise ValueError(f"{directory.name}: run is for task {report.get('task')}")
            if report["smoke"] or report["fold"] != fold or report["class_names"] != run_classes:
                raise ValueError(f"{directory.name}: unexpected run metadata")
            pred = pd.read_csv(directory/"predictions.csv")
            names = np.asarray(run_classes)[pred.y_true.to_numpy()]
            if (truth.loc[pred.uuid, label].to_numpy() != names).any():
                raise ValueError(f"{directory.name}: labels disagree with dataset.csv")
            if (truth.loc[pred.uuid, "fold"].to_numpy() != fold).any():
                raise ValueError(f"{directory.name}: rows are not fold {fold}")
            prob = pred[[f"prob_{c}" for c in classes]].to_numpy(np.float64)
            prob /= prob.sum(1, keepdims=True)  # Remove CSV rounding only.
            record = {"best_epoch": report["model_details"].get("best_epoch"),
                "experiment": model, "scheme": scheme, "seed": seed, "fold": fold,
                "device": report["device"], "classes": classes,
                "metrics": compute_metrics(names, prob, classes),
                "config": {"model": model, "task": task, "protocol": report["protocol"],
                           "validation_fraction": report.get("validation_fraction", 0.1),
                           "features": report.get("feature_names", report["model_details"].get("clinical_columns")),
                           "class_weight": report["model_details"].get("class_weight", "balanced"),
                           "model_details": {k: v for k, v in report["model_details"].items()
                                             if k not in ("history", "trials", "preprocessing")},
                           "source_run": directory.name, "code_sha256": report["code_sha256"]},
            }
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir/f"{scheme}_seed{seed}_fold{fold}.json").write_text(json.dumps(record, indent=2) + "\n")
            parts.append(pd.DataFrame({"uuid": pred.uuid, "fold": fold, "label": names,
                                       **{f"prob_{c}": prob[:, j] for j, c in enumerate(classes)}}))
        oof = pd.concat(parts).sort_values("uuid")
        if len(oof) != len(data) or set(oof.uuid) != set(data.uuid):
            raise ValueError(f"{model} {task} seed {seed}: OOF does not cover dataset.csv exactly once")
        oof.to_csv(out_dir/f"{scheme}_seed{seed}_oof.csv", index=False)
        written.append(seed)
    return written


def main():
    for task in SCHEMES:
        for model, (kind, prefix, suffix) in MODELS.items():
            seeds = export(task, model, kind, prefix, suffix)
            print(f"{task:5s} {model:8s} seeds exported: {seeds or 'none (runs incomplete)'}")


if __name__ == "__main__":
    main()
