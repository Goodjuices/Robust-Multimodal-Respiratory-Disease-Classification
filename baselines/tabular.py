"""Clinical-only baselines. Run with --help; see docs/tabular_baselines.md.

Numbered sections correspond to the guide. Imports of optional models are lazy,
so the dummy reference and tests do not require model downloads or a GPU.
"""
import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

# 1. Resolve imports from the file, not VS Code's current terminal directory.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from src.data.clinical import ClinicalPreprocessor
from src.eval.metrics import compute_metrics
from src.eval.protocol import PROTOCOL_NAME, VAL_FRACTION, inner_split

CLASSES = ["healthy", "lower", "other_infection", "obstructive"]
# task -> (label column, class order used for model outputs and saved files)
TASKS = {"main": ("label_4class", CLASSES), "covid": ("label_covid", ["covid", "healthy"])}
FEATURES = ["age_scaled", "gender_female", "gender_male", "gender_other",
            "gender_unknown", "respiratory_condition", "fever_muscle_pain",
            "missing_age", "missing_gender", "missing_respiratory_condition",
            "missing_fever_muscle_pain"]


def load_dataset(path, label="label_4class", classes=CLASSES):
    df = pd.read_csv(path)
    required = {"uuid", "fold", label, "age", "gender",
                "respiratory_condition", "fever_muscle_pain"}
    if not required.issubset(df):
        raise ValueError(f"Missing columns: {sorted(required-set(df))}")
    if df.uuid.isna().any() or df.uuid.duplicated().any():
        raise ValueError("UUIDs must be nonmissing and unique")
    if not df[label].isin(classes).all():
        raise ValueError(f"Invalid or missing target in {label}")
    if not df.fold.isin(range(5)).all() or set(df.fold) != set(range(5)):
        raise ValueError("Expected existing folds 0 through 4")
    # Stable order makes inner splits independent of CSV row ordering.
    return df.sort_values("uuid").reset_index(drop=True)


def split_rows(df, fold, split_seed=42, smoke=False, protocol="legacy",
               label="label_4class", classes=CLASSES):
    """2. Outer test is untouched; validation comes from outer training only.

    protocol="shared" (used for all reported runs) calls src.eval.protocol:
    10% validation drawn with split_seed = model seed, exactly like the AST
    head, so every modality is tuned on the same validation rows.
    protocol="legacy" is the original fixed 20% split (split_seed 42), kept
    only to reproduce the first fold-0 runs. Smoke runs subsample each
    partition separately.
    """
    if protocol == "shared":
        parts = list(inner_split(df.fold.to_numpy(), df[label].to_numpy(), fold, split_seed))
    elif protocol == "legacy":
        outer = np.flatnonzero(df.fold.to_numpy() != fold)
        test = np.flatnonzero(df.fold.to_numpy() == fold)
        train, valid = train_test_split(outer, test_size=.2, random_state=split_seed,
                                        stratify=df.iloc[outer][label])
        parts = [np.sort(train), np.sort(valid), np.sort(test)]
    else:
        raise ValueError(f"Unknown protocol {protocol}")
    if smoke:
        rng = np.random.default_rng(split_seed)
        reduced = []
        for rows in parts:
            picked = []
            for name in classes:
                candidates = rows[df.iloc[rows][label].to_numpy() == name]
                picked.extend(rng.choice(candidates, min(12, len(candidates)), replace=False))
            reduced.append(np.sort(picked))
        parts = reduced
    for rows in parts:
        if set(df.iloc[rows][label]) != set(classes):
            raise ValueError("Each partition must contain all classes")
    return parts


def design_matrix(preprocessor, df):
    """3. Fixed schema, with training-only age statistics and explicit masks."""
    values, missing = preprocessor.transform(df)
    gender = np.eye(4, dtype=np.float32)[values[:, 1].astype(int)]
    gender[missing[:, 1]] = 0  # Missing gender must not look like female.
    x = np.column_stack([values[:, 0], gender, values[:, 2:], missing]).astype(np.float32)
    assert x.shape[1] == len(FEATURES) and np.isfinite(x).all()
    return x, missing


def macro_f1(y, p):
    return float(f1_score(y, p.argmax(axis=1), labels=range(p.shape[1]), average="macro", zero_division=0))


def balanced_class_weights(y, n_classes=4):
    """Inverse-frequency weights n/(C*count), from inner-training labels only."""
    counts = np.bincount(y, minlength=n_classes)
    if (counts == 0).any():
        raise ValueError("Every class needs training examples for balanced weights")
    return len(y) / (n_classes * counts)


def ordered_probabilities(model, x, n_classes=4):
    """Never assume an sklearn estimator's class-column order."""
    p = model.predict_proba(x)
    classes = list(model.classes_)
    return p[:, [classes.index(j) for j in range(n_classes)]]


def fit_model(args, xtrain, ytrain, xvalid, yvalid):
    """4. Fit/select with training and validation only; no test argument exists."""
    # Without weights, XGBoost/TabM collapse to the majority class on these
    # weak features. The same training weights also weight validation losses.
    n = getattr(args, "n_classes", 4)
    weights = balanced_class_weights(ytrain, n) if args.class_weight == "balanced" else np.ones(n)
    if args.model == "dummy":
        prior = np.bincount(ytrain, minlength=n) / len(ytrain)
        return lambda x: np.tile(prior, (len(x), 1)), {"class_prior": prior.tolist()}
    if args.model == "xgboost":
        # On macOS the project torch wheel supplies an OpenMP runtime. Loading
        # it first also makes that runtime available to the XGBoost wheel.
        if sys.platform == "darwin":
            import torch
        from xgboost import XGBClassifier
        # Small declared search; compare candidates by validation macro-F1.
        trials, winner, best = [], None, -1
        for depth in ([2] if args.smoke else [2, 3, 4]):
            config = dict(n_estimators=10 if args.smoke else 400, max_depth=depth,
                          learning_rate=.05, subsample=.8, colsample_bytree=.8,
                          objective="multi:softprob", num_class=n, tree_method="hist",
                          n_jobs=args.threads, random_state=args.seed,
                          eval_metric="mlogloss", early_stopping_rounds=20)
            model = XGBClassifier(**config)
            model.fit(xtrain, ytrain, sample_weight=weights[ytrain],
                      eval_set=[(xvalid, yvalid)], sample_weight_eval_set=[weights[yvalid]],
                      verbose=False)
            score = macro_f1(yvalid, ordered_probabilities(model, xvalid, n))
            trials.append({"parameters": config, "validation_macro_f1": score,
                           "best_iteration": int(model.best_iteration)})
            if score > best:
                best, winner = score, model
        return lambda x: ordered_probabilities(winner, x, n), {
            "trials": trials, "selection": "validation_macro_f1",
            "early_stopping": "validation_mlogloss (class-weighted)" if args.class_weight == "balanced" else "validation_mlogloss",
            "class_weight": args.class_weight, "class_weights": weights.tolist()}
    if args.model == "tabpfn":
        # Local package, NOT tabpfn-client: no dataset is sent to a hosted API.
        # Requiring a checkpoint avoids an unrecorded change of default model.
        if args.tabpfn_checkpoint is None or not args.tabpfn_checkpoint.is_file():
            raise ValueError("Supply --tabpfn-checkpoint /path/to/authorized/classifier.ckpt. See guide.")
        os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
        # TabPFN refuses >1000 training rows on CPU by default (a speed guard).
        # ~2000 rows x 11 columns is fast enough; this lifts only the CPU guard,
        # not TabPFN's pretraining limits (ignore_pretraining_limits stays False).
        if args.device == "cpu":
            os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "1")
        from tabpfn import TabPFNClassifier
        # balance_probabilities rescales outputs by inner-training class
        # frequencies: TabPFN's counterpart of balanced class weights. Without
        # it TabPFN predicts only the majority class (like unweighted XGBoost/TabM).
        balanced = args.class_weight == "balanced"
        model = TabPFNClassifier(device=args.device, random_state=args.seed,
                                 n_estimators=1 if args.smoke else 4,
                                 balance_probabilities=balanced,
                                 model_path=str(args.tabpfn_checkpoint))
        model.fit(xtrain, ytrain)
        return lambda x: ordered_probabilities(model, x, n), {
            "n_estimators": 1 if args.smoke else 4,
            "checkpoint_sha256": file_hash(args.tabpfn_checkpoint),
            "checkpoint_name": args.tabpfn_checkpoint.name, "selection": "fixed configuration",
            "class_weight": args.class_weight, "balance_probabilities": balanced}
    if args.model == "tabm":
        import torch
        from tabm import TabM
        torch.manual_seed(args.seed)
        torch.set_num_threads(args.threads)
        device = torch.device(args.device)
        config = dict(n_num_features=xtrain.shape[1], d_out=n, k=8,
                      d_block=64, n_blocks=2, dropout=.1)
        model = TabM.make(**config).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        loss_weight = torch.as_tensor(weights, dtype=torch.float32, device=device)
        xt = torch.as_tensor(xtrain, device=device)
        yt = torch.as_tensor(ytrain, dtype=torch.long, device=device)

        def predict(x):
            model.eval()
            pieces = []
            with torch.inference_mode():
                for start in range(0, len(x), 128):
                    logits = model(torch.as_tensor(x[start:start+128], device=device))
                    pieces.append(logits.softmax(-1).mean(1).cpu().numpy())
            return np.concatenate(pieces)

        best, best_state, stale, history, best_epoch = -1, None, 0, [], 0
        for epoch in range(1, (2 if args.smoke else args.epochs) + 1):
            model.train()
            for batch in torch.randperm(len(xt), device=device).split(128):
                optimizer.zero_grad()
                logits = model(xt[batch])  # [batch, ensemble members, classes]
                # Train each member separately; average probabilities only at inference.
                targets = yt[batch, None].expand(-1, model.k).reshape(-1)
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, n), targets, weight=loss_weight)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite TabM loss")
                loss.backward()
                optimizer.step()
            score = macro_f1(yvalid, predict(xvalid))
            history.append({"epoch": epoch, "validation_macro_f1": score})
            if score > best:
                best, best_epoch, stale = score, epoch, 0
                best_state = copy.deepcopy(model.state_dict())  # In-memory only.
            else:
                stale += 1
            if stale >= 15:
                break
        model.load_state_dict(best_state)
        return predict, {"parameters": config, "learning_rate": .001,
                         "weight_decay": .0001, "patience": 15,
                         "class_weight": args.class_weight, "class_weights": weights.tolist(),
                         "best_epoch": best_epoch, "history": history}
    raise ValueError(f"Unknown model {args.model}")


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    # 5. Explicit CLI prevents accidentally starting a model with the Run button.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["dummy", "xgboost", "tabpfn", "tabm"])
    parser.add_argument("--fold", required=True, type=int, choices=range(5))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--protocol", choices=["shared", "legacy"], default="shared",
                        help="shared: 10%% validation split seeded by --seed (same as AST head); "
                             "legacy: fixed 20%% split with --split-seed")
    parser.add_argument("--split-seed", type=int, default=42, help="legacy protocol only")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--class-weight", choices=["balanced", "none"], default="balanced",
                        help="XGBoost/TabM: loss weights; TabPFN: balance_probabilities; dummy ignores it")
    parser.add_argument("--smoke", action="store_true", help="Small pipeline check, NOT a reportable experiment")
    parser.add_argument("--task", choices=list(TASKS), default="main",
                        help="main: label_4class; covid: label_covid (data/processed/covid/)")
    parser.add_argument("--dataset", type=Path, help="Default: the task's dataset.csv")
    parser.add_argument("--output-root", type=Path,
                        help="Default: data/processed/tabular (main) or data/processed/covid/tabular")
    parser.add_argument("--tabpfn-checkpoint", type=Path)
    args = parser.parse_args()
    if args.threads < 1 or args.epochs < 1:
        parser.error("threads and epochs must be positive")
    if args.model in ["xgboost", "dummy"] and args.device != "cpu":
        parser.error("This XGBoost/dummy implementation runs on CPU; use --device cpu")
    if args.protocol == "shared":
        args.split_seed = args.seed  # The shared rule ties the split to the model seed.
    label, classes = TASKS[args.task]
    args.n_classes = len(classes)
    task_dir = ROOT/"data/processed" if args.task == "main" else ROOT/"data/processed"/args.task
    args.dataset = args.dataset or task_dir/"dataset.csv"
    args.output_root = args.output_root or task_dir/"tabular"
    random.seed(args.seed)
    np.random.seed(args.seed)
    df = load_dataset(args.dataset, label, classes)
    train, valid, test = split_rows(df, args.fold, args.split_seed, args.smoke, args.protocol, label, classes)
    pre = ClinicalPreprocessor().fit(df.iloc[train])
    xtrain, _ = design_matrix(pre, df.iloc[train])
    xvalid, _ = design_matrix(pre, df.iloc[valid])
    y = df[label].map({name: j for j, name in enumerate(classes)}).to_numpy()
    mode = "smoke" if args.smoke else "full"
    split_tag = PROTOCOL_NAME if args.protocol == "shared" else f"split{args.split_seed}"
    name = f"{args.model}_fold{args.fold}_seed{args.seed}_{split_tag}"
    if args.model in ["xgboost", "tabm", "tabpfn"]:
        name += f"_cw-{args.class_weight}"  # Keeps weighted and unweighted runs apart.
    output = args.output_root/mode/name
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}; choose another --output-root")
    start = time.perf_counter()
    predict, details = fit_model(args, xtrain, y[train], xvalid, y[valid])
    valid_prob = predict(xvalid)
    valid_metrics = compute_metrics(y[valid], valid_prob, classes)
    # 6. Only now access outer-test inputs/predictions. No tuning happens below.
    xtest, missing = design_matrix(pre, df.iloc[test])
    prob = predict(xtest)
    metrics = compute_metrics(y[test], prob, classes)
    subsets = {}
    for name, mask in {"all_clinical_missing": missing.all(1), "any_clinical_observed": ~missing.all(1)}.items():
        subsets[name] = compute_metrics(y[test][mask], prob[mask], classes) if mask.any() else None
    versions = {}
    for package in ["numpy", "pandas", "scikit-learn", "torch", "xgboost", "tabm", "tabpfn"]:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    report = {"model": args.model, "fold": args.fold, "seed": args.seed, "split_seed": args.split_seed,
              "protocol": args.protocol,
              "validation_fraction": VAL_FRACTION if args.protocol == "shared" else .2,
              "device": args.device, "smoke": args.smoke, "task": args.task, "class_names": classes,
              "feature_names": FEATURES, "preprocessing": pre.state_dict(),
              "dataset_sha256": file_hash(args.dataset), "code_sha256": file_hash(Path(__file__)),
              "git_revision": revision.stdout.strip(), "versions": versions,
              "elapsed_seconds": time.perf_counter()-start,
              "partition_sizes": {"train":len(train), "validation":len(valid), "test":len(test)},
              "model_details": details, "validation_metrics": valid_metrics,
              "test_metrics": metrics, "test_subsets": subsets}
    # 7. Write only after success, keep UUID predictions and split provenance local.
    output.mkdir(parents=True, exist_ok=False)
    (output/"metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    predictions = pd.DataFrame({"uuid":df.iloc[test].uuid.to_numpy(), "y_true":y[test]})
    for j, name in enumerate(classes):
        predictions[f"prob_{name}"] = prob[:, j]
    predictions.to_csv(output/"predictions.csv", index=False)
    # Validation-set probabilities, for tuning late-fusion weights without test labels.
    valid_out = pd.DataFrame({"uuid":df.iloc[valid].uuid.to_numpy(), "y_true":y[valid]})
    for j, name in enumerate(classes):
        valid_out[f"prob_{name}"] = valid_prob[:, j]
    valid_out.to_csv(output/"validation_predictions.csv", index=False)
    pd.concat([pd.DataFrame({"uuid":df.iloc[rows].uuid, "partition":name})
               for name, rows in [("train",train),("validation",valid),("test",test)]]).to_csv(output/"split.csv",index=False)
    print(json.dumps({"saved":str(output), "smoke":args.smoke,
                      "test_macro_f1":metrics["macro_f1"], "seconds":report["elapsed_seconds"]},indent=2))


if __name__ == "__main__":
    main()
