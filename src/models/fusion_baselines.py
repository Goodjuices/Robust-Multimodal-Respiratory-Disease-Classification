"""Early and late fusion baselines (audio pooled AST features + clinical fields).

Run from the repository root (one seed, all five outer folds per call):

    .venv/bin/python -m src.models.fusion_baselines --method early --clinical-features all --seed 0
    .venv/bin/python -m src.models.fusion_baselines --method late --clinical-model tabm --seed 0

Early fusion
    Concatenate the 768-d pooled AST feature with the 11-column clinical design
    matrix from baselines/tabular.py and train the SAME MLP recipe as the AST
    head (src/train_ast_head.py: hidden 256, dropout 0.3, AdamW 1e-3, weight
    decay 1e-4, batch 64, class-weighted loss, early stopping on validation
    macro-F1, patience 20). Only the input differs, so the comparison with the
    AST head isolates the added clinical columns.
    --clinical-features selects the ablation:
        all      11 columns: clinical values + missingness indicators
        values    7 columns: clinical values only (missing = 0 placeholder)
        missing   4 columns: missingness indicators only
        none      audio only; must reproduce the saved AST head OOF exactly
                  (checked by --check-ast). Its validation predictions are the
                  audio input to late fusion.

Late fusion
    p = w * p_audio + (1 - w) * p_clinical, with w chosen on a 0.05 grid by
    validation log loss (a proper scoring rule; macro-F1 on ~200 validation
    recordings is too coarse). The audio model is the `early --clinical-features
    none` run; the clinical model is a tabular run (TabM by default). Both were
    early-stopped on the same validation rows, so w is tuned on slightly
    optimistic probabilities; outer-test labels are never used.

All runs use the shared inner split (src/eval/protocol.py). Outputs mirror the
tabular runner: data/processed/fusion/full/<name>_fold<k>_seed<s>_val10-seedsplit/
with metrics.json, predictions.csv and validation_predictions.csv.
"""
import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from baselines.tabular import CLASSES, FEATURES, TASKS, design_matrix, file_hash, load_dataset
from src.data.clinical import ClinicalPreprocessor
from src.eval.metrics import compute_metrics
from src.eval.protocol import PROTOCOL_NAME, inner_split
from src.models.audio_baselines import ASTHead
from src.utils import set_seed

# The AST head is trained with alphabetical class IDs. Training with the same IDs
# keeps the audio-only control bit-identical; outputs are reordered to CLASSES.
TRAIN_CLASSES = sorted(CLASSES)
TO_CLASSES = [TRAIN_CLASSES.index(c) for c in CLASSES]
TASK, LABEL, SCHEME = "main", "label_4class", "4class"


def set_task(task):
    """Switch the module to a task ("main" or "covid"); main is the default."""
    global TASK, LABEL, SCHEME, CLASSES, TRAIN_CLASSES, TO_CLASSES
    TASK, SCHEME = task, ("4class" if task == "main" else task)
    LABEL, CLASSES = TASKS[task]
    TRAIN_CLASSES = sorted(CLASSES)
    TO_CLASSES = [TRAIN_CLASSES.index(c) for c in CLASSES]


def task_dir(task):
    return ROOT/"data/processed" if task == "main" else ROOT/"data/processed"/task
CLINICAL_COLUMNS = {
    "all": list(range(11)),
    "values": list(range(7)),
    "missing": list(range(7, 11)),
    "none": [],
}
assert FEATURES[7:] == ["missing_age", "missing_gender", "missing_respiratory_condition",
                        "missing_fever_muscle_pain"]
CLINICAL_FIELDS = ["age", "gender", "respiratory_condition", "fever_muscle_pain"]
# Design-matrix columns (value(s) + missing flag) that belong to each clinical field.
FIELD_COLUMNS = {f: [j for j, n in enumerate(FEATURES) if f in n] for f in CLINICAL_FIELDS}
assert sorted(sum(FIELD_COLUMNS.values(), [])) == list(range(11))
MLP = dict(hidden=256, dropout=0.3, lr=1e-3, weight_decay=1e-4, epochs=200, patience=20, batch_size=64)
WEIGHT_GRID = np.round(np.arange(0, 1.0001, 0.05), 2)


# ---------------------------------------------------------------- data
def load_inputs(dataset_path, features_dir):
    df = load_dataset(dataset_path, LABEL, CLASSES)
    index = pd.read_csv(features_dir/"index.csv")
    merged = df[["uuid"]].merge(index, on="uuid", how="left", validate="one_to_one")
    if merged.row.isna().any():
        raise ValueError(f"{int(merged.row.isna().sum())} recordings have no cached AST features")
    pooled = np.load(features_dir/"pooled.npy").astype(np.float32)
    return df, pooled[merged.row.to_numpy(int)]


# ---------------------------------------------------------------- early fusion
def train_mlp(x_fit, y_fit, x_val, y_val, seed, device, field_dropout=None):
    """Same procedure as src/train_ast_head.train_one, for any input width.

    field_dropout (optional, training batches only): {"groups": per-field lists
    of input columns, "fill": raw input vector of a fully missing record,
    "p_record", "p_field"}. Each training example loses ALL clinical fields
    with probability p_record, otherwise each field independently with
    probability p_field; a dropped field is replaced by its missing encoding
    (placeholder + flag), exactly as if the questionnaire answer were absent.
    Uses its own random generator, so field_dropout=None is unchanged.
    """
    mean = x_fit.mean(axis=0)
    std = x_fit.std(axis=0) + 1e-6

    def to_tensor(a):
        return torch.tensor((a - mean) / std, dtype=torch.float32, device=device)

    x_fit_t, x_val_t = to_tensor(x_fit), to_tensor(x_val)
    y_fit_t = torch.tensor(y_fit, dtype=torch.long, device=device)
    n_classes = len(TRAIN_CLASSES)
    counts = np.bincount(y_fit, minlength=n_classes)
    weights = torch.tensor(len(y_fit) / (n_classes * counts), dtype=torch.float32, device=device)
    model = ASTHead(n_classes, in_dim=x_fit.shape[1], hidden=MLP["hidden"], dropout=MLP["dropout"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=MLP["lr"], weight_decay=MLP["weight_decay"])
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    generator = torch.Generator().manual_seed(seed)
    if field_dropout is not None:
        drop_generator = torch.Generator().manual_seed(10_000 + seed)
        fill = torch.tensor((np.asarray(field_dropout["fill"]) - mean) / std, dtype=torch.float32, device=device)
        groups = [torch.tensor(g, dtype=torch.long, device=device) for g in field_dropout["groups"]]

    best_f1, best_epoch, best_state, wait = -1.0, 0, None, 0
    for epoch in range(MLP["epochs"]):
        model.train()
        order = torch.randperm(len(x_fit_t), generator=generator)
        for start in range(0, len(order), MLP["batch_size"]):
            idx = order[start:start + MLP["batch_size"]].to(device)
            optimizer.zero_grad()
            batch = x_fit_t[idx]
            if field_dropout is not None:
                batch = batch.clone()
                whole = torch.rand(len(idx), generator=drop_generator) < field_dropout["p_record"]
                for cols in groups:
                    drop = whole | (torch.rand(len(idx), generator=drop_generator) < field_dropout["p_field"])
                    rows = drop.nonzero().squeeze(1).to(device)
                    batch[rows[:, None], cols] = fill[cols]
            loss = loss_fn(model(batch), y_fit_t[idx])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_pred = model(x_val_t).argmax(dim=1).cpu().numpy()
        val_f1 = f1_score(y_val, val_pred, average="macro", zero_division=0)
        if val_f1 > best_f1:
            best_f1, best_epoch, wait = val_f1, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= MLP["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()

    def predict(x):
        with torch.no_grad():
            prob = torch.softmax(model(to_tensor(x)), dim=1).cpu().numpy().astype(np.float64)
        return prob[:, TO_CLASSES]
    return predict, {"best_epoch": best_epoch, "best_validation_macro_f1": float(best_f1)}


def fit_early(df, audio, fold, seed, columns, device, dropout_rates=None):
    """Train one early-fusion fold. Returns (valid, test, predict_rows, details).

    predict_rows(frame, rows) predicts for positions `rows`, reading clinical
    fields from `frame` (df or a copy with masked fields) and audio from cache.
    dropout_rates: optional (p_record, p_field) for clinical field dropout.
    """
    y_train = df[LABEL].map({c: j for j, c in enumerate(TRAIN_CLASSES)}).to_numpy()
    fit, valid, test = inner_split(df.fold.to_numpy(), df[LABEL].to_numpy(), fold, seed, sort=False)
    pre = ClinicalPreprocessor().fit(df.iloc[fit])  # Fit rows only.

    def inputs(frame, rows):
        clinical, missing = design_matrix(pre, frame.iloc[rows])
        return np.column_stack([audio[rows], clinical[:, columns]]).astype(np.float32), missing

    x_fit, _ = inputs(df, fit)
    x_valid, _ = inputs(df, valid)
    field_dropout = None
    if dropout_rates is not None and columns:
        empty = pd.DataFrame({f: [np.nan] for f in CLINICAL_FIELDS})
        fill_clinical, _ = design_matrix(pre, empty)
        offset = audio.shape[1]
        fill = np.concatenate([np.zeros(offset, np.float32), fill_clinical[0, columns]])
        groups = [[offset + columns.index(j) for j in FIELD_COLUMNS[f] if j in columns] for f in CLINICAL_FIELDS]
        field_dropout = {"groups": [g for g in groups if g], "fill": fill,
                         "p_record": dropout_rates[0], "p_field": dropout_rates[1]}
    set_seed(seed)  # As in train_ast_head: reset before every fold.
    predict, details = train_mlp(x_fit, y_train[fit], x_valid, y_train[valid], seed, torch.device(device),
                                 field_dropout)
    details.update({"input_width": int(x_fit.shape[1]), "clinical_columns": [FEATURES[j] for j in columns],
                    "mlp": MLP, "preprocessing": pre.state_dict(),
                    "clinical_dropout": None if field_dropout is None else
                    {"p_record": dropout_rates[0], "p_field": dropout_rates[1]}})

    def predict_rows(frame, rows):
        return predict(inputs(frame, rows)[0])
    return valid, test, predict_rows, details


def run_early(df, audio, fold, seed, columns, device):
    valid, test, predict_rows, details = fit_early(df, audio, fold, seed, columns, device)
    _, missing = ClinicalPreprocessor().fit(df.iloc[valid]).transform(df.iloc[test])
    return valid, test, predict_rows(df, valid), predict_rows(df, test), missing, details


# ---------------------------------------------------------------- late fusion
def read_run(directory, rows_uuid, filename):
    """Probabilities from a saved run, reordered to the given UUIDs."""
    frame = pd.read_csv(directory/filename).set_index("uuid")
    if set(frame.index) != set(rows_uuid) or frame.index.duplicated().any():
        raise ValueError(f"{directory.name}/{filename}: rows differ from the shared split")
    return frame.loc[rows_uuid, [f"prob_{c}" for c in CLASSES]].to_numpy(np.float64)


def log_loss(y, prob):
    return float(-np.log(np.clip(prob[np.arange(len(y)), y], 1e-15, 1)).mean())


def choose_weight(y_valid, audio_valid, clinical_valid):
    """Return (w, trials). Ties keep the larger audio weight (simpler model)."""
    trials = [{"audio_weight": float(w), "validation_log_loss": log_loss(y_valid, w*audio_valid + (1-w)*clinical_valid)}
              for w in WEIGHT_GRID]
    best = min(trials, key=lambda t: (round(t["validation_log_loss"], 12), -t["audio_weight"]))
    return best["audio_weight"], trials


def run_late(df, fold, seed, audio_dir, clinical_dir):
    _, valid, test = inner_split(df.fold.to_numpy(), df[LABEL].to_numpy(), fold, seed)
    y = df[LABEL].map({c: j for j, c in enumerate(CLASSES)}).to_numpy()
    uv, ut = df.uuid.iloc[valid].to_numpy(), df.uuid.iloc[test].to_numpy()
    av, at = read_run(audio_dir, uv, "validation_predictions.csv"), read_run(audio_dir, ut, "predictions.csv")
    cv, ct = read_run(clinical_dir, uv, "validation_predictions.csv"), read_run(clinical_dir, ut, "predictions.csv")
    w, trials = choose_weight(y[valid], av, cv)
    # Missingness flags for the test subsets, from a preprocessor (no fitting needed for flags).
    _, missing = ClinicalPreprocessor().fit(df.iloc[valid]).transform(df.iloc[test])
    details = {"audio_weight": w, "selection": "validation_log_loss", "grid": WEIGHT_GRID.tolist(),
               "trials": trials, "audio_run": audio_dir.name, "clinical_run": clinical_dir.name}
    return valid, test, w*av + (1-w)*cv, w*at + (1-w)*ct, missing, details


# ---------------------------------------------------------------- saving
def save(output, df, valid, test, valid_prob, prob, missing, report):
    y = df[LABEL].map({c: j for j, c in enumerate(CLASSES)}).to_numpy()
    report["validation_metrics"] = compute_metrics(y[valid], valid_prob, CLASSES)
    report["test_metrics"] = compute_metrics(y[test], prob, CLASSES)
    report["test_subsets"] = {
        name: compute_metrics(y[test][mask], prob[mask], CLASSES) if mask.any() else None
        for name, mask in {"all_clinical_missing": missing.all(1),
                           "any_clinical_observed": ~missing.all(1)}.items()}
    output.mkdir(parents=True, exist_ok=False)
    (output/"metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for filename, rows, p in [("predictions.csv", test, prob), ("validation_predictions.csv", valid, valid_prob)]:
        frame = pd.DataFrame({"uuid": df.uuid.iloc[rows].to_numpy(), "y_true": y[rows]})
        for j, c in enumerate(CLASSES):
            frame[f"prob_{c}"] = p[:, j]
        frame.sort_values("uuid").to_csv(output/filename, index=False)


def run_name(args):
    return f"early-{args.clinical_features}" if args.method == "early" else f"late-{args.clinical_model}"


def check_ast(run_root, seed, ast_dir):
    """Report how closely the audio-only control reproduces the saved AST head.

    The code path is the same, but floating-point drift between machines/BLAS
    builds (median probability difference ~1e-5) can flip which epoch has the
    best validation macro-F1, giving a different early-stopped model (seen in
    1 of 15 folds). Fusion is therefore compared with this LOCAL audio-only
    rerun, not the saved files. This check is diagnostic, not a gate.
    """
    saved = pd.read_csv(ast_dir/f"{SCHEME}_seed{seed}_oof.csv").set_index("uuid")
    columns = [f"prob_{c}" for c in CLASSES]
    agree, max_diff, mismatched = [], 0.0, []
    for fold in range(5):
        directory = run_root/f"early-none_fold{fold}_seed{seed}_{PROTOCOL_NAME}"
        ours = pd.read_csv(directory/"predictions.csv").set_index("uuid")
        ref = saved.loc[ours.index, columns].to_numpy()
        mine = ours[columns].to_numpy()
        agree.append((ref.argmax(1) == mine.argmax(1)).mean())
        max_diff = max(max_diff, float(np.abs(mine - ref).max()))
        ours_epoch = json.loads((directory/"metrics.json").read_text())["model_details"]["best_epoch"]
        saved_epoch = json.loads((ast_dir/f"{SCHEME}_seed{seed}_fold{fold}.json").read_text())["best_epoch"]
        if ours_epoch != saved_epoch:
            mismatched.append(f"fold {fold}: epoch {ours_epoch} vs saved {saved_epoch}")
    print(f"seed {seed}: predicted-class agreement per fold {np.round(agree, 3).tolist()}, "
          f"max probability difference {max_diff:.1e}, best-epoch mismatches: {mismatched or 'none'}")


# ---------------------------------------------------------------- cross-fitted late fusion
CROSSFIT_GRID = np.round(np.arange(0, 1.0001, 0.1), 1)


def best_clinical_model(task, tabular_root, models=("xgboost", "tabm", "tabpfn")):
    """Pick the tabular model with the best mean VALIDATION macro-F1 (never test)."""
    scores = {}
    for model in models:
        files = sorted(tabular_root.glob(f"{model}_fold*_seed*_{PROTOCOL_NAME}_cw-balanced/metrics.json"))
        if len(files) == 15:
            scores[model] = float(np.mean([json.loads(f.read_text())["validation_metrics"]["macro_f1"]
                                           for f in files]))
    if not scores:
        raise SystemExit(f"No complete tabular runs for task {task}")
    return max(scores, key=scores.get), scores


def crossfit_weight(y, audio, clinical):
    """w maximizing macro-F1 on the given (non-test) rows; ties keep more audio."""
    trials = []
    for w in CROSSFIT_GRID:
        pred = (w * audio + (1 - w) * clinical).argmax(1)
        trials.append({"audio_weight": float(w),
                       "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0))})
    best = max(trials, key=lambda t: (round(t["macro_f1"], 12), t["audio_weight"]))
    return best["audio_weight"], trials


def run_late_crossfit(args):
    """Hengyu's late-fusion rule on the shared results/ OOF files.

    For test fold k: w is chosen on the OOF predictions of the other four folds
    (macro-F1, grid 0, 0.1, ..., 1), then applied to fold k. Fold k's labels are
    never used for its own weight. Writes results/<tag>/<scheme>_seed<s>_fold<k>.json
    and <scheme>_seed<s>_oof.csv in alphabetical class order.
    """
    classes = sorted(CLASSES)
    clinical = args.clinical_model
    if clinical == "auto":
        clinical, scores = best_clinical_model(args.task, args.tabular_root)
        print("Validation macro-F1 per clinical model:", {k: round(v, 3) for k, v in scores.items()},
              "->", clinical)
    out_dir = ROOT/"results"/args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    columns = [f"prob_{c}" for c in classes]
    for seed in args.seeds:
        audio = pd.read_csv(args.ast_dir/f"{SCHEME}_seed{seed}_oof.csv").set_index("uuid").sort_index()
        clin = pd.read_csv(ROOT/"results"/clinical/f"{SCHEME}_seed{seed}_oof.csv").set_index("uuid").sort_index()
        if not audio.index.equals(clin.index) or (audio.fold != clin.fold).any() or (audio.label != clin.label).any():
            raise ValueError(f"seed {seed}: audio and clinical OOF files do not align by uuid/fold/label")
        y = audio.label.map({c: j for j, c in enumerate(classes)}).to_numpy()
        pa, pc, folds = audio[columns].to_numpy(), clin[columns].to_numpy(), audio.fold.to_numpy()
        oof = np.zeros_like(pa)
        for fold in range(5):
            test, other = folds == fold, folds != fold
            w, trials = crossfit_weight(y[other], pa[other], pc[other])
            oof[test] = w * pa[test] + (1 - w) * pc[test]
            record = {"experiment": args.tag, "scheme": SCHEME, "seed": seed, "fold": fold,
                      "device": "cpu", "classes": classes, "audio_weight": w,
                      "metrics": compute_metrics(y[test], oof[test], classes),
                      "config": {"method": "late fusion, cross-fitted weight",
                                 "audio": f"results/{args.ast_dir.name}", "clinical": f"results/{clinical}",
                                 "selection": "macro-F1 on the other four folds' OOF predictions",
                                 "grid": CROSSFIT_GRID.tolist(), "trials": trials}}
            (out_dir/f"{SCHEME}_seed{seed}_fold{fold}.json").write_text(json.dumps(record, indent=2) + "\n")
            print(f"seed {seed} fold {fold}: w_audio={w:.1f} macro-F1 {record['metrics']['macro_f1']:.3f}")
        frame = pd.DataFrame(oof, columns=columns, index=audio.index)
        frame.insert(0, "label", audio.label)
        frame.insert(0, "fold", audio.fold)
        frame.reset_index().to_csv(out_dir/f"{SCHEME}_seed{seed}_oof.csv", index=False)


def main():
    if "--method" in sys.argv and sys.argv[sys.argv.index("--method") + 1] == "late-crossfit":
        parser = argparse.ArgumentParser(description="Cross-fitted late fusion on results/ OOF files")
        parser.add_argument("--method", choices=["late-crossfit"])
        parser.add_argument("--task", choices=list(TASKS), default="main")
        parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
        parser.add_argument("--clinical-model", default="auto", choices=["auto", "tabm", "xgboost", "tabpfn"],
                            help="auto: best mean validation macro-F1 among complete tabular runs")
        parser.add_argument("--ast-dir", type=Path, default=ROOT/"results/ast_head")
        parser.add_argument("--tag", default="late_fusion")
        args = parser.parse_args()
        set_task(args.task)
        args.tabular_root = task_dir(args.task)/"tabular/full"
        return run_late_crossfit(args)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=list(TASKS), default="main")
    parser.add_argument("--method", required=True, choices=["early", "late"])
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--clinical-features", choices=list(CLINICAL_COLUMNS), default="all")
    parser.add_argument("--clinical-model", default="tabm", choices=["tabm", "xgboost", "tabpfn"])
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--check-ast", action="store_true", help="With early/none: compare to results/ast_head")
    parser.add_argument("--dataset", type=Path, help="Default: the task's dataset.csv")
    parser.add_argument("--features-dir", type=Path, help="Default: the task's features/")
    parser.add_argument("--tabular-root", type=Path, help="Default: the task's tabular/full")
    parser.add_argument("--output-root", type=Path, help="Default: the task's fusion/full")
    parser.add_argument("--ast-dir", type=Path, default=ROOT/"results/ast_head")
    args = parser.parse_args()
    set_task(args.task)
    base = task_dir(args.task)
    args.dataset = args.dataset or base/"dataset.csv"
    args.features_dir = args.features_dir or base/"features"
    args.tabular_root = args.tabular_root or base/"tabular/full"
    args.output_root = args.output_root or base/"fusion/full"

    df, audio = load_inputs(args.dataset, args.features_dir)
    versions = {p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scikit-learn", "torch"]}
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    name = run_name(args)
    for fold in args.folds:
        output = args.output_root/f"{name}_fold{fold}_seed{args.seed}_{PROTOCOL_NAME}"
        if output.exists():
            print(f"exists, skipping: {output.name}")
            continue
        start = time.perf_counter()
        if args.method == "early":
            result = run_early(df, audio, fold, args.seed, CLINICAL_COLUMNS[args.clinical_features], args.device)
        else:
            suffix = "_cw-balanced"  # All tabular clinical models use balanced runs.
            clinical_dir = args.tabular_root/f"{args.clinical_model}_fold{fold}_seed{args.seed}_{PROTOCOL_NAME}{suffix}"
            audio_dir = args.output_root/f"early-none_fold{fold}_seed{args.seed}_{PROTOCOL_NAME}"
            for directory in [clinical_dir, audio_dir]:
                if not directory.is_dir():
                    raise SystemExit(f"Run {directory.name} first (late fusion reads its saved predictions)")
            result = run_late(df, fold, args.seed, audio_dir, clinical_dir)
        valid, test, valid_prob, prob, missing, details = result
        report = {"model": name, "method": args.method, "fold": fold, "seed": args.seed,
                  "split_seed": args.seed, "protocol": "shared", "smoke": False,
                  "device": args.device, "task": args.task, "class_names": CLASSES,
                  "dataset_sha256": file_hash(args.dataset), "code_sha256": file_hash(Path(__file__)),
                  "git_revision": revision, "versions": versions,
                  "elapsed_seconds": time.perf_counter() - start,
                  "partition_sizes": {"train": int(len(df) - len(valid) - len(test)),
                                      "validation": int(len(valid)), "test": int(len(test))},
                  "model_details": details}
        save(output, df, valid, test, valid_prob, prob, missing, report)
        print(f"{output.name}: test macro-F1 {report['test_metrics']['macro_f1']:.3f}"
              + (f", audio weight {details['audio_weight']:.2f}" if args.method == "late" else ""), flush=True)
    if args.check_ast and args.method == "early" and args.clinical_features == "none":
        check_ast(args.output_root, args.seed, args.ast_dir)


if __name__ == "__main__":
    main()
