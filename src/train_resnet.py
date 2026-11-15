# src/train_resnet.py
"""ResNet-50 baseline: fine-tune an ImageNet ResNet-50 on log-Mel spectrograms.

Uses the same folds, validation split, class weights and metrics as the AST head.
Each finished (seed, fold) run is saved right away and skipped on the next start,
so an interrupted run can simply be restarted.

Run from the repository root:
    python -m src.train_resnet
Quick speed test:
    python -m src.train_resnet --seeds 0 --folds 0 --epochs 1 --tag speedtest
"""
import argparse
import json
import time
from contextlib import nullcontext

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from scripts.paths import DATASET_CSV, PROJECT_ROOT, SPEC_INDEX_CSV, SPEC_NPY
from src.eval.metrics import compute_metrics
from src.models.audio_baselines import ResNetBaseline
from src.utils import get_device, set_seed

N_FOLDS = 5
SUMMARY_KEYS = ["macro_f1", "macro_auroc", "balanced_accuracy"]


class SpecDataset(Dataset):
    """Returns [1, 128, T] spectrogram tensors, optionally with SpecAugment."""

    def __init__(self, specs, rows, labels, time_pool, augment, seed):
        self.specs, self.rows, self.labels = specs, rows, labels
        self.time_pool, self.augment = time_pool, augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        x = self.specs[self.rows[i]].astype(np.float32).T  # [128 Mel, 1024 frames]
        if self.time_pool > 1:
            n_mel, n_t = x.shape
            n_t2 = n_t // self.time_pool
            x = x[:, :n_t2 * self.time_pool].reshape(n_mel, n_t2, self.time_pool).mean(axis=-1)
        if self.augment:
            x = x.copy()
            # Two frequency masks (up to 16 Mel bins) and two time masks (up to 0.4 s)
            for _ in range(2):
                w = self.rng.integers(0, 17)
                f0 = self.rng.integers(0, x.shape[0] - w + 1)
                x[f0:f0 + w, :] = 0.0
            max_t = 40 // self.time_pool
            for _ in range(2):
                w = self.rng.integers(0, max_t + 1)
                t0 = self.rng.integers(0, x.shape[1] - w + 1)
                x[:, t0:t0 + w] = 0.0
        return torch.from_numpy(x).unsqueeze(0), int(self.labels[i])


def load_data(scheme):
    data = pd.read_csv(DATASET_CSV)
    spec_index = pd.read_csv(SPEC_INDEX_CSV)
    data = data.merge(spec_index, on="uuid")
    label_col = f"label_{scheme}"
    data = data.dropna(subset=[label_col]).reset_index(drop=True)
    classes = sorted(data[label_col].unique())
    y = data[label_col].map({c: i for i, c in enumerate(classes)}).to_numpy()
    return data, y, classes


def predict(model, loader, device):
    model.eval()
    probs = []
    with torch.no_grad():
        for x, _ in loader:
            logits = model(x.to(device)).float()
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(probs)


def train_one(specs, rows, y, fit_idx, val_idx, n_classes, args, seed, device):
    def make_loader(idx, augment, shuffle):
        ds = SpecDataset(specs, rows[idx], y[idx], args.time_pool, augment, seed)
        gen = torch.Generator().manual_seed(seed)
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle,
                          generator=gen, num_workers=0)

    train_loader = make_loader(fit_idx, augment=True, shuffle=True)
    val_loader = make_loader(val_idx, augment=False, shuffle=False)

    counts = np.bincount(y[fit_idx], minlength=n_classes)
    weights = torch.tensor(len(fit_idx) / (n_classes * counts),
                           dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    model = ResNetBaseline(n_classes, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)

    use_amp = device.type == "cuda"  # mixed precision only on NVIDIA GPUs
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    best_f1, best_epoch, best_state, wait = -1.0, 0, None, 0
    for epoch in range(args.epochs):
        start = time.time()
        model.train()
        for x, yb in train_loader:
            x, yb = x.to(device), yb.to(device)
            optimizer.zero_grad()
            ctx = torch.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()
            with ctx:
                loss = loss_fn(model(x), yb)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

        val_prob = predict(model, val_loader, device)
        val_f1 = f1_score(y[val_idx], val_prob.argmax(axis=1),
                          average="macro", zero_division=0)
        print(f"    epoch {epoch:2d} | val macro-F1 {val_f1:.3f} | {time.time() - start:.0f} s")

        if val_f1 > best_f1:
            best_f1, best_epoch, wait = val_f1, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= args.patience:
                break

    model.load_state_dict(best_state)
    return model, make_loader, best_epoch, best_f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheme", default="4class",
                        choices=["4class", "5class", "3class", "binary"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--time_pool", type=int, default=2,
                        help="Average every N time frames (2 -> 512 frames of 20 ms)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tag", default="resnet50", help="Results subfolder name")
    args = parser.parse_args()

    device = get_device(args.device)
    data, y, classes = load_data(args.scheme)
    n_classes = len(classes)
    folds = data["fold"].to_numpy()
    rows = data["row"].to_numpy()

    print("Loading spectrograms...")
    specs = np.load(SPEC_NPY)  # about 650 MB in memory

    out_dir = PROJECT_ROOT / "results" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Scheme: {args.scheme} | classes: {classes} | samples: {len(y)} | device: {device}")

    for seed in args.seeds:
        for fold in args.folds:
            out_file = out_dir / f"{args.scheme}_seed{seed}_fold{fold}.json"
            if out_file.exists():
                print(f"seed {seed} fold {fold}: already done, skipping")
                continue

            print(f"seed {seed} fold {fold}:")
            set_seed(seed)
            train_idx = np.where(folds != fold)[0]
            test_idx = np.where(folds == fold)[0]
            fit_idx, val_idx = train_test_split(
                train_idx, test_size=0.1, stratify=y[train_idx], random_state=seed)

            model, make_loader, best_epoch, best_val_f1 = train_one(
                specs, rows, y, fit_idx, val_idx, n_classes, args, seed, device)
            prob = predict(model, make_loader(test_idx, augment=False, shuffle=False), device)
            metrics = compute_metrics(y[test_idx], prob, classes)

            record = {
                "experiment": args.tag, "scheme": args.scheme,
                "seed": seed, "fold": fold, "device": str(device),
                "classes": classes, "best_epoch": best_epoch,
                "best_val_macro_f1": float(best_val_f1),
                "metrics": metrics, "config": vars(args),
                # Saved so out-of-fold predictions can be rebuilt after resuming
                "test_uuid": data["uuid"].iloc[test_idx].tolist(),
                "test_prob": prob.round(6).tolist(),
            }
            with open(out_file, "w") as f:
                json.dump(record, f)
            print(f"  -> macro-F1 {metrics['macro_f1']:.3f} | "
                  f"AUROC {metrics['macro_auroc']:.3f} | best epoch {best_epoch}")

    # Summaries and out-of-fold predictions for seeds whose folds are all finished
    seed_summaries = []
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

        summary = {}
        for k in SUMMARY_KEYS:
            values = [r["metrics"][k] for r in records if r["metrics"][k] is not None]
            summary[k] = float(np.mean(values)) if values else None
        seed_summaries.append(summary)
        print(f"Seed {seed}: macro-F1 {summary['macro_f1']:.3f} | "
              f"AUROC {summary['macro_auroc']:.3f} | "
              f"balanced acc {summary['balanced_accuracy']:.3f}")

    if len(seed_summaries) > 1:
        print("\n=== Final (mean ± std over seeds) ===")
        for k in SUMMARY_KEYS:
            values = [s[k] for s in seed_summaries if s[k] is not None]
            print(f"{k}: {np.mean(values):.3f} ± {np.std(values):.3f}")
    print("\nResults in:", out_dir)


if __name__ == "__main__":
    main()