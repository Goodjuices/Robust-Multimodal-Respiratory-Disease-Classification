"""Run every clinical-only baseline for folds 0-4 and seeds 0-2 (shared protocol).

Existing output directories are skipped, so the sweep can be resumed. TabPFN is
run only when --tabpfn-checkpoint is given. Example:

    .venv/bin/python baselines/run_tabular_sweep.py
    .venv/bin/python baselines/run_tabular_sweep.py --models tabpfn --tabpfn-checkpoint data/models/X.ckpt
"""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.eval.protocol import PROTOCOL_NAME


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["dummy", "xgboost", "tabm", "tabpfn"],
                        choices=["dummy", "xgboost", "tabm", "tabpfn"])
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--class-weight", choices=["balanced", "none"], default="balanced")
    parser.add_argument("--tabpfn-checkpoint", type=Path)
    parser.add_argument("--task", choices=["main", "covid"], default="main")
    parser.add_argument("--output-root", type=Path,
                        help="Default: data/processed/tabular (main) or data/processed/covid/tabular")
    args = parser.parse_args()

    if args.output_root is None:
        args.output_root = ROOT/"data/processed"/("tabular" if args.task == "main" else "covid/tabular")
    failures = []
    for model in args.models:
        if model == "tabpfn" and args.tabpfn_checkpoint is None:
            print("Skipping TabPFN: no --tabpfn-checkpoint given (see docs/03_tabular_baselines_Nov12.md).")
            continue
        for seed in args.seeds:
            for fold in args.folds:
                name = f"{model}_fold{fold}_seed{seed}_{PROTOCOL_NAME}"
                if model in ["xgboost", "tabm", "tabpfn"]:
                    name += f"_cw-{args.class_weight}"
                if (args.output_root/"full"/name).exists():
                    print(f"exists, skipping: {name}")
                    continue
                command = [sys.executable, str(ROOT/"baselines/tabular.py"), "--model", model,
                           "--fold", str(fold), "--seed", str(seed), "--protocol", "shared", "--task", args.task,
                           "--class-weight", args.class_weight, "--output-root", str(args.output_root)]
                if model == "tabpfn":
                    command += ["--tabpfn-checkpoint", str(args.tabpfn_checkpoint)]
                print("running:", name, flush=True)
                if subprocess.run(command, cwd=ROOT).returncode != 0:
                    failures.append(name)
    if failures:
        sys.exit(f"Failed runs: {failures}")


if __name__ == "__main__":
    main()
