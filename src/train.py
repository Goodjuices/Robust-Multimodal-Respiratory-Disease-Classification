# src/train.py
"""Train and evaluate the cross-modal model with 5-fold cross-validation.

Each finished (seed, fold) run is saved right away and skipped on restart.
Every test fold is evaluated with 0-100% of clinical fields hidden, and on the
real-missing and observed subsets.

Run from the repository root:
    python -m src.train --tag cross_modal
Examples:
    python -m src.train --modality_dropout 0 --drop_all_clinical 0 --tag cm_no_dropout
    python -m src.train --supcon_weight 0 --tag cm_no_supcon
    python -m src.train --clinical_encoder ft --tag cross_modal_ft
Quick test:
    python -m src.train --seeds 0 --folds 0 --epochs 3 --tag cm_test
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from scripts.paths import PROJECT_ROOT
from src.data.clinical import ClinicalPreprocessor
from src.data.dataset import load_multimodal
from src.eval.metrics import compute_metrics
from src.losses import FocalLoss, SupConLoss
from src.models.cross_modal import CrossModalModel
from src.utils import get_device, set_seed

N_FOLDS = 5


def build_model(n_classes, args):
    clinical_encoder = None
    if args.clinical_encoder == "ft":
        from src.models.clinical_encoder import ClinicalEncoder  # Mira's FT-Transformer
        clinical_encoder = ClinicalEncoder(d_model=args.d_model)
    return CrossModalModel(
        n_classes, d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers,
        dropout=args.dropout, clinical_encoder=clinical_encoder)


def hide_fields(missing, rate, rng):
    """Hide a random share of the observed clinical fields."""
    if rate <= 0:
        return missing.copy()
    if rate >= 1:
        return np.ones_like(missing)
    return missing | (rng.random(missing.shape) < rate)


def predict(model, idx, audio, valid, clin_values, clin_missing, batch_size, device):
    """Return class probabilities for rows idx, using the given missing mask (aligned to idx)."""
    model.eval()
    probs = []
    with torch.no_grad():
        for start in range(0, len(idx), batch_size):
            rows = idx[start:start + batch_size]
            out = model(
                audio[torch.as_tensor(rows)].float().to(device),
                valid[torch.as_tensor(rows)].to(device),
                torch.from_numpy(clin_values[rows]).to(device),
                torch.from_numpy(clin_missing[start:start + batch_size]).to(device))
            probs.append(torch.softmax(out["logits"], dim=1).cpu().numpy())
    return np.concatenate(probs)


def train_one(fit_idx, val_idx, audio, valid, clin_values, clin_missing, y,
              n_classes, args, seed, device):
    set_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(n_classes, args).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)

    counts = np.bincount(y[fit_idx], minlength=n_classes)
    class_weight = torch.tensor(len(fit_idx) / (n_classes * counts), dtype=torch.float32)
    focal = FocalLoss(gamma=args.focal_gamma, weight=class_weight).to(device)
    supcon = SupConLoss(temperature=args.supcon_temperature).to(device)
    y_t = torch.as_tensor(y)

    best_f1, best_epoch, best_state, wait = -1.0, 0, None, 0
    for epoch in range(args.epochs):
        start = time.time()
        model.train()
        order = rng.permutation(fit_idx)
        for s in range(0, len(order), args.batch_size):
            rows = order[s:s + args.batch_size]
            missing = clin_missing[rows].copy()
            # Modality dropout: hide random fields, and sometimes all clinical fields
            if args.modality_dropout > 0:
                missing |= rng.random(missing.shape) < args.modality_dropout
            if args.drop_all_clinical > 0:
                missing[rng.random(len(rows)) < args.drop_all_clinical] = True

            out = model(
                audio[torch.as_tensor(rows)].float().to(device),
                valid[torch.as_tensor(rows)].to(device),
                torch.from_numpy(clin_values[rows]).to(device),
                torch.from_numpy(missing).to(device))
            yb = y_t[torch.as_tensor(rows)].to(device)
            loss = focal(out["logits"], yb)
            if args.supcon_weight > 0:
                loss = loss + args.supcon_weight * supcon(out["embedding"], yb)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        val_prob = predict(model, val_idx, audio, valid, clin_values,
                           clin_missing[val_idx], args.batch_size, device)
        val_f1 = f1_score(y[val_idx], val_prob.argmax(axis=1), average="macro", zero_division=0)
        if args.verbose:
            print(f"    epoch {epoch:3d} | val macro-F1 {val_f1:.3f} | {time.time() - start:.1f} s")

        if val_f1 > best_f1:
            best_f1, best_epoch, wait = val_f1, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= args.patience:
                break

    model.load_state_dict(best_state)
    return model, best_epoch, best_f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="main", help="main or covid")
    parser.add_argument("--scheme", default="4class",
                        choices=["4class", "5class", "3class", "binary", "covid"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
    parser.add_argument("--clinical_encoder", default="simple", choices=["simple", "ft"])
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--n_layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--modality_dropout", type=float, default=0.3,
                        help="Chance of hiding each clinical field during training")
    parser.add_argument("--drop_all_clinical", type=float, default=0.1,
                        help="Chance of hiding all clinical fields of a sample during training")
    parser.add_argument("--focal_gamma", type=float, default=2.0)
    parser.add_argument("--supcon_weight", type=float, default=0.1, help="0 disables SupCon")
    parser.add_argument("--supcon_temperature", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--eval_mask_rates", type=float, nargs="+",
                        default=[0.0, 0.1, 0.2, 0.3, 0.5, 1.0])
    parser.add_argument("--device", default="cpu", help="cpu, mps, cuda or auto")
    parser.add_argument("--verbose", action="store_true", help="Print every epoch")
    parser.add_argument("--tag", default="cross_modal", help="Results subfolder name")
    args = parser.parse_args()

    if args.task == "covid":
        args.scheme = "covid"   # the COVID task has a single label column
    device = get_device(args.device)
    print("Loading data...")
    data, tokens, valid_steps, _, y, classes = load_multimodal(args.scheme, args.task)
    n_classes = len(classes)
    folds = data["fold"].to_numpy()
    has_clinical = data["has_clinical"].to_numpy().astype(bool)
    audio = torch.from_numpy(tokens)                       # float16, converted per batch
    valid = torch.from_numpy(valid_steps).long()

    out_dir = PROJECT_ROOT / "results" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Scheme: {args.scheme} | classes: {classes} | samples: {len(y)} | device: {device}")

    for seed in args.seeds:
        for fold in args.folds:
            out_file = out_dir / f"{args.scheme}_seed{seed}_fold{fold}.json"
            if out_file.exists():
                print(f"seed {seed} fold {fold}: already done, skipping")
                continue

            start = time.time()
            train_idx = np.where(folds != fold)[0]
            test_idx = np.where(folds == fold)[0]
            fit_idx, val_idx = train_test_split(
                train_idx, test_size=0.1, stratify=y[train_idx], random_state=seed)

            # Age statistics come from the training part only
            pre = ClinicalPreprocessor().fit(data.iloc[fit_idx])
            clin_values, clin_missing = pre.transform(data)

            model, best_epoch, best_val_f1 = train_one(
                fit_idx, val_idx, audio, valid, clin_values, clin_missing, y,
                n_classes, args, seed, device)

            # Audio-only runs (all clinical fields hidden during training) are evaluated
            # with all fields hidden too; every other run uses complete inputs.
            main_rate = 1.0 if args.drop_all_clinical >= 1.0 else 0.0
            rates = sorted(set(args.eval_mask_rates) | {main_rate})

            # Robustness: hide a share of the observed clinical fields at test time
            metrics_by_rate, prob_by_rate = {}, {}
            for rate in rates:
                rng = np.random.default_rng(10_000 * seed + 100 * fold + int(round(rate * 100)))
                missing = hide_fields(clin_missing[test_idx], rate, rng)
                prob = predict(model, test_idx, audio, valid, clin_values, missing,
                               args.batch_size, device)
                metrics_by_rate[str(rate)] = compute_metrics(y[test_idx], prob, classes)
                prob_by_rate[str(rate)] = prob
            prob_main = prob_by_rate[str(main_rate)]
            main_metrics = metrics_by_rate[str(main_rate)]

            # Real-missing subset (no clinical info at all) vs. observed subset
            subsets = {}
            for name, sel in [("real_missing", ~has_clinical[test_idx]),
                              ("observed", has_clinical[test_idx])]:
                if sel.sum() > 0:
                    subsets[name] = compute_metrics(y[test_idx][sel], prob_main[sel], classes)

            record = {
                "experiment": args.tag, "scheme": args.scheme,
                "seed": seed, "fold": fold, "device": str(device),
                "classes": classes, "best_epoch": best_epoch,
                "best_val_macro_f1": float(best_val_f1),
                "main_mask_rate": main_rate,
                "metrics": main_metrics,
                "metrics_by_mask_rate": metrics_by_rate,
                "metrics_by_subset": subsets,
                "clinical_preprocessor": pre.state_dict(),
                "config": vars(args),
                "test_uuid": data["uuid"].iloc[test_idx].tolist(),
                "test_prob": prob_main.round(6).tolist(),
                "test_prob_by_mask_rate": {r: p.round(6).tolist() for r, p in prob_by_rate.items()},
            }
            with open(out_file, "w") as f:
                json.dump(record, f)
            print(f"seed {seed} fold {fold}: macro-F1 {main_metrics['macro_f1']:.3f} | "
                  f"AUROC {main_metrics['macro_auroc']:.3f} | best epoch {best_epoch} | "
                  f"{time.time() - start:.0f} s")

    summarize(out_dir, args, data, classes)


def summarize(out_dir, args, data, classes):
    """Mean over folds per seed, then mean ± std over seeds. Writes OOF predictions."""
    per_seed = []
    for seed in args.seeds:
        files = [out_dir / f"{args.scheme}_seed{seed}_fold{k}.json" for k in range(N_FOLDS)]
        if not all(f.exists() for f in files):
            continue
        records = [json.load(open(f)) for f in files]

        oof = pd.concat([
            pd.DataFrame(r["test_prob"], columns=[f"prob_{c}" for c in classes])
              .assign(uuid=r["test_uuid"], fold=r["fold"])
            for r in records])
        oof = data[["uuid", f"label_{args.scheme}"]].rename(
            columns={f"label_{args.scheme}": "label"}).merge(oof, on="uuid")
        oof = oof[["uuid", "fold", "label"] + [f"prob_{c}" for c in classes]]
        oof.to_csv(out_dir / f"{args.scheme}_seed{seed}_oof.csv", index=False)

        def mean_of(get):
            values = [get(r) for r in records]
            values = [v for v in values if v is not None]
            return float(np.mean(values)) if values else None

        summary = {k: mean_of(lambda r, k=k: r["metrics"][k])
                   for k in ["macro_f1", "macro_auroc", "balanced_accuracy"]}
        for rate in args.eval_mask_rates:
            summary[f"f1@{rate}"] = mean_of(
                lambda r, rate=rate: r["metrics_by_mask_rate"][str(rate)]["macro_f1"])
        for name in ["real_missing", "observed"]:
            summary[f"f1_{name}"] = mean_of(
                lambda r, name=name: r["metrics_by_subset"].get(name, {}).get("macro_f1"))
        for c in classes:
            summary[f"ap_{c}"] = mean_of(
                lambda r, c=c: r["metrics"]["per_class"][c]["average_precision"])
        per_seed.append(summary)

    if not per_seed:
        return
    print(f"\n=== Summary over {len(per_seed)} seed(s): mean ± std ===")
    for k in per_seed[0]:
        values = [s[k] for s in per_seed if s[k] is not None]
        if values:
            print(f"{k:22s} {np.mean(values):.3f} ± {np.std(values):.3f}")
    print("Results in:", out_dir)


if __name__ == "__main__":
    main()