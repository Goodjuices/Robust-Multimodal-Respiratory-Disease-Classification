# src/train_ast_head.py
"""AST classification head baseline: an MLP on frozen AST pooled features.

Runs 5-fold cross-validation for each seed. Saves per-fold metrics and
out-of-fold predicted probabilities (used later for late fusion).

Run from the repository root:
    python -m src.train_ast_head
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from scripts.paths import PROJECT_ROOT, task_paths
from src.eval.metrics import compute_metrics          # CHANGED: shared metrics
from src.models.audio_baselines import ASTHead
from src.utils import get_device, set_seed

N_FOLDS = 5
SUMMARY_KEYS = ["macro_f1", "macro_auroc", "balanced_accuracy"]  # CHANGED: key names


def fmt(value):
    """Format a metric that may be None."""
    return "n/a" if value is None else f"{value:.3f}"


def load_data(scheme, task="main"):
    """Return the dataset rows, pooled features, integer labels and class names."""
    paths = task_paths(task)
    data = pd.read_csv(paths["dataset"])
    feat_index = pd.read_csv(paths["features"] / "index.csv")
    data = data.merge(feat_index, on="uuid")

    label_col = f"label_{scheme}"
    data = data.dropna(subset=[label_col]).reset_index(drop=True)
    classes = sorted(data[label_col].unique())
    y = data[label_col].map({c: i for i, c in enumerate(classes)}).to_numpy()

    pooled = np.load(paths["features"] / "pooled.npy").astype(np.float32)
    X = pooled[data["row"].to_numpy()]
    return data, X, y, classes


def train_one(X_fit, y_fit, X_val, y_val, n_classes, args, seed, device):
    """Train one model and keep the epoch with the best validation macro-F1."""
    # Standardize with statistics from the training part only
    mean = X_fit.mean(axis=0)
    std = X_fit.std(axis=0) + 1e-6

    def to_tensor(a):
        return torch.tensor((a - mean) / std, dtype=torch.float32, device=device)

    X_fit_t, X_val_t = to_tensor(X_fit), to_tensor(X_val)
    y_fit_t = torch.tensor(y_fit, dtype=torch.long, device=device)

    # Class weights: rarer classes count more in the loss
    counts = np.bincount(y_fit, minlength=n_classes)
    weights = torch.tensor(len(y_fit) / (n_classes * counts),
                           dtype=torch.float32, device=device)

    model = ASTHead(n_classes, hidden=args.hidden, dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    generator = torch.Generator().manual_seed(seed)

    best_f1, best_epoch, best_state, wait = -1.0, 0, None, 0
    for epoch in range(args.epochs):
        model.train()
        order = torch.randperm(len(X_fit_t), generator=generator)
        for start in range(0, len(order), args.batch_size):
            idx = order[start:start + args.batch_size].to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(X_fit_t[idx]), y_fit_t[idx])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t).argmax(dim=1).cpu().numpy()
        # zero_division=0 matches compute_metrics
        val_f1 = f1_score(y_val, val_pred, average="macro", zero_division=0)

        if val_f1 > best_f1:
            best_f1, best_epoch, wait = val_f1, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= args.patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, to_tensor, best_epoch, best_f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="main", help="main or covid")
    parser.add_argument("--scheme", default="4class",
                        choices=["4class", "5class", "3class", "binary", "covid"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--hidden", type=int, default=256, help="0 = linear probe")
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", default="cpu", help="cpu, mps, cuda or auto")
    args = parser.parse_args()

    if args.task == "covid":
        args.scheme = "covid"
    device = get_device(args.device)
    data, X, y, classes = load_data(args.scheme, args.task)
    n_classes = len(classes)
    folds = data["fold"].to_numpy()

    out_dir = PROJECT_ROOT / "results" / "ast_head"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Scheme: {args.scheme} | classes: {classes} | samples: {len(y)} | device: {device}")

    seed_summaries = []
    for seed in args.seeds:
        oof = np.zeros((len(y), n_classes), dtype=np.float32)
        fold_metrics = []

        for fold in range(N_FOLDS):
            set_seed(seed)
            train_idx = np.where(folds != fold)[0]
            test_idx = np.where(folds == fold)[0]
            fit_idx, val_idx = train_test_split(
                train_idx, test_size=0.1, stratify=y[train_idx], random_state=seed)

            model, to_tensor, best_epoch, best_val_f1 = train_one(
                X[fit_idx], y[fit_idx], X[val_idx], y[val_idx],
                n_classes, args, seed, device)

            with torch.no_grad():
                prob = torch.softmax(model(to_tensor(X[test_idx])), dim=1).cpu().numpy()
            oof[test_idx] = prob

            metrics = compute_metrics(y[test_idx], prob, classes)  # CHANGED
            fold_metrics.append(metrics)
            record = {
                "experiment": "ast_head", "scheme": args.scheme,
                "seed": seed, "fold": fold, "device": str(device),
                "classes": classes, "best_epoch": best_epoch,
                "best_val_macro_f1": float(best_val_f1),
                "metrics": metrics, "config": vars(args),
            }
            with open(out_dir / f"{args.scheme}_seed{seed}_fold{fold}.json", "w") as f:
                json.dump(record, f, indent=2)
            print(f"  seed {seed} fold {fold}: macro-F1 {fmt(metrics['macro_f1'])} | "
                  f"AUROC {fmt(metrics['macro_auroc'])} | best epoch {best_epoch}")

        # Out-of-fold predictions: every recording is predicted once, by the model
        # that did not see it during training
        pred_df = pd.DataFrame(oof, columns=[f"prob_{c}" for c in classes])
        pred_df.insert(0, "label", [classes[i] for i in y])
        pred_df.insert(0, "fold", folds)
        pred_df.insert(0, "uuid", data["uuid"])
        pred_df.to_csv(out_dir / f"{args.scheme}_seed{seed}_oof.csv", index=False)

        # CHANGED: skip None values when averaging over folds
        summary = {}
        for k in SUMMARY_KEYS:
            values = [m[k] for m in fold_metrics if m[k] is not None]
            summary[k] = float(np.mean(values)) if values else None
        seed_summaries.append(summary)
        print(f"Seed {seed} (mean of {N_FOLDS} folds): "
              f"macro-F1 {fmt(summary['macro_f1'])} | AUROC {fmt(summary['macro_auroc'])} | "
              f"balanced acc {fmt(summary['balanced_accuracy'])}\n")

    print("=== Final (mean ± std over seeds) ===")
    for k in SUMMARY_KEYS:
        values = [s[k] for s in seed_summaries if s[k] is not None]
        if values:
            print(f"{k}: {np.mean(values):.3f} ± {np.std(values):.3f}")
    print("\nSaved to:", out_dir)


if __name__ == "__main__":
    main()