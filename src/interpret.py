# src/interpret.py
"""Interpretability analysis for the cross-modal model.

For each fold (one seed), train a model on the other folds with the same recipe
as src.train, then on the held-out fold compute:
  1. Clinical field importance
     a. audio-to-clinical attention: how much the audio steps attend to each field
     b. field deletion: hide one field at a time and measure the drop in AUROC and F1
  2. Audio time importance: Grad-CAM over audio time steps (last cross-modal block)
  3. Audio deletion test: replace the top-k% Grad-CAM steps (vs. random k%) with the
     mean training token and measure the drop in the true-class probability

Outputs in results/interpret/:
  <scheme>_seed<s>.json        summary numbers
  <scheme>_seed<s>_cams.npz    per-recording Grad-CAM curves and field attention

Run from the repository root:
    python -m src.interpret --task covid
    python -m src.interpret --task main
"""
import argparse
import json
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

from scripts.paths import PROJECT_ROOT
from src.data.clinical import CLINICAL_FIELDS, ClinicalPreprocessor
from src.data.dataset import load_multimodal
from src.eval.metrics import compute_metrics
from src.train import train_one
from src.utils import get_device

N_FOLDS = 5

# Same defaults as src/train.py
TRAIN_DEFAULTS = dict(
    clinical_encoder="simple", d_model=128, n_heads=4, n_layers=1, dropout=0.2,
    modality_dropout=0.3, drop_all_clinical=0.1, focal_gamma=2.0,
    supcon_weight=0.1, supcon_temperature=0.1, lr=3e-4, weight_decay=1e-2,
    epochs=100, patience=15, batch_size=64, verbose=False)


def probs_for(model, audio, valid, clin_values, clin_missing, device, bs=128):
    """Class probabilities for already-selected rows (all inputs aligned)."""
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(audio), bs):
            o = model(audio[s:s + bs].to(device), valid[s:s + bs].to(device),
                      torch.from_numpy(clin_values[s:s + bs]).to(device),
                      torch.from_numpy(clin_missing[s:s + bs]).to(device))
            out.append(torch.softmax(o["logits"], dim=1).cpu().numpy())
    return np.concatenate(out)


def grad_cam(model, audio, valid, clin_values, clin_missing, targets, device):
    """Grad-CAM over time steps at the output of the last cross-modal block.

    Returns per-step importance [B, T] (0-1, padding = 0), field attention [B, 4]
    averaged over real audio steps, and class probabilities [B, C].
    """
    store = {}

    def hook(module, inputs, output):
        output[0].retain_grad()      # audio tokens after the block
        store["tokens"] = output[0]

    handle = model.blocks[-1].register_forward_hook(hook)
    model.eval()
    v = valid.to(device)
    out = model(audio.to(device), v,
                torch.from_numpy(clin_values).to(device),
                torch.from_numpy(clin_missing).to(device))
    score = out["logits"].gather(1, torch.as_tensor(targets, device=device).unsqueeze(1)).sum()
    model.zero_grad()
    score.backward()
    handle.remove()

    tokens, grads = store["tokens"], store["tokens"].grad
    weights = grads.mean(dim=1, keepdim=True)                 # one weight per channel
    cam = F.relu((weights * tokens).sum(dim=-1)).detach()     # [B, T]
    padding = torch.arange(cam.shape[1], device=device).unsqueeze(0) >= v.unsqueeze(1)
    cam = cam.masked_fill(padding, 0.0)
    cam = cam / cam.amax(dim=1, keepdim=True).clamp(min=1e-8)

    attn = out["attention"][-1]["audio_to_clin"].detach()     # [B, T, 4]
    keep = (~padding).float().unsqueeze(-1)
    field_attn = (attn * keep).sum(dim=1) / keep.sum(dim=1).clamp(min=1.0)
    probs = torch.softmax(out["logits"], dim=1).detach()
    return cam.cpu().numpy(), field_attn.cpu().numpy(), probs.cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="covid", help="main or covid")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--clinical_encoder", default="simple", choices=["simple", "ft"])
    parser.add_argument("--delete_frac", type=float, default=0.2,
                        help="Share of real audio steps removed in the deletion test")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    scheme = "covid" if args.task == "covid" else "4class"
    device = get_device(args.device)
    cfg = SimpleNamespace(**{**TRAIN_DEFAULTS, "clinical_encoder": args.clinical_encoder})

    print("Loading data...")
    data, tokens, valid_steps, _, y, classes = load_multimodal(scheme, args.task)
    n_classes = len(classes)
    folds = data["fold"].to_numpy()
    audio = torch.from_numpy(tokens)
    valid = torch.from_numpy(valid_steps).long()
    print(f"Task: {args.task} | classes: {classes} | samples: {len(y)}")

    n = len(y)
    all_cam = np.zeros((n, tokens.shape[1]), dtype=np.float32)
    all_field_attn = np.zeros((n, 4), dtype=np.float32)
    all_prob_true = np.zeros(n, dtype=np.float32)
    field_drop = {f: {"auroc": [], "f1": []} for f in list(CLINICAL_FIELDS) + ["all_fields"]}
    del_top, del_rand = [], []

    for fold in range(N_FOLDS):
        train_idx = np.where(folds != fold)[0]
        test_idx = np.where(folds == fold)[0]
        fit_idx, val_idx = train_test_split(
            train_idx, test_size=0.1, stratify=y[train_idx], random_state=args.seed)

        pre = ClinicalPreprocessor().fit(data.iloc[fit_idx])
        cv, cm = pre.transform(data)
        model, best_epoch, _ = train_one(fit_idx, val_idx, audio, valid, cv, cm, y,
                                         n_classes, cfg, args.seed, device)
        print(f"fold {fold}: trained (best epoch {best_epoch})")

        # 1 + 2. Grad-CAM, field attention and probabilities on the test fold
        probs = []
        for s in range(0, len(test_idx), 64):
            rows = test_idx[s:s + 64]
            cam, fattn, p = grad_cam(model, audio[torch.as_tensor(rows)].float(),
                                     valid[torch.as_tensor(rows)], cv[rows], cm[rows],
                                     y[rows], device)
            all_cam[rows], all_field_attn[rows] = cam, fattn
            probs.append(p)
        probs = np.concatenate(probs)
        all_prob_true[test_idx] = probs[np.arange(len(test_idx)), y[test_idx]]
        full = compute_metrics(y[test_idx], probs, classes)

        # 1b. Field deletion: hide one field at a time (and all fields)
        a_test = audio[torch.as_tensor(test_idx)].float()
        v_test = valid[torch.as_tensor(test_idx)]
        for j, name in enumerate(list(CLINICAL_FIELDS) + ["all_fields"]):
            hidden = cm[test_idx].copy()
            if name == "all_fields":
                hidden[:] = True
            else:
                hidden[:, j] = True
            p = probs_for(model, a_test, v_test, cv[test_idx], hidden, device)
            m = compute_metrics(y[test_idx], p, classes)
            field_drop[name]["auroc"].append(full["macro_auroc"] - m["macro_auroc"])
            field_drop[name]["f1"].append(full["macro_f1"] - m["macro_f1"])

        # 3. Audio deletion test: top-k% Grad-CAM steps vs. random k% steps
        mean_token = audio[torch.as_tensor(fit_idx)].float().mean(dim=(0, 1))
        rng = np.random.default_rng(100 * args.seed + fold)
        a_top, a_rand = a_test.clone(), a_test.clone()
        for i, row in enumerate(test_idx):
            n_valid = int(valid_steps[row])
            k = max(1, int(round(args.delete_frac * n_valid)))
            top = np.argsort(-all_cam[row, :n_valid])[:k]
            a_top[i, torch.as_tensor(top)] = mean_token
            a_rand[i, torch.as_tensor(rng.choice(n_valid, k, replace=False))] = mean_token
        base_true = all_prob_true[test_idx]
        for a_mod, store in [(a_top, del_top), (a_rand, del_rand)]:
            p = probs_for(model, a_mod, v_test, cv[test_idx], cm[test_idx], device)
            store.extend((base_true - p[np.arange(len(test_idx)), y[test_idx]]).tolist())

    # Summary
    del_top, del_rand = np.array(del_top), np.array(del_rand)
    summary = {
        "task": args.task, "scheme": scheme, "seed": args.seed,
        "clinical_encoder": args.clinical_encoder, "classes": classes,
        "field_attention_mean": {f: float(all_field_attn[:, j].mean())
                                 for j, f in enumerate(CLINICAL_FIELDS)},
        "field_attention_by_class": {
            c: {f: float(all_field_attn[y == ci, j].mean()) for j, f in enumerate(CLINICAL_FIELDS)}
            for ci, c in enumerate(classes)},
        "field_deletion_drop": {
            f: {k: [float(np.mean(v)), float(np.std(v))] for k, v in d.items()}
            for f, d in field_drop.items()},
        "audio_deletion": {
            "delete_frac": args.delete_frac,
            "top_mean_prob_drop": float(del_top.mean()),
            "random_mean_prob_drop": float(del_rand.mean()),
            "share_top_greater_than_random": float((del_top > del_rand).mean()),
        },
    }
    out_dir = PROJECT_ROOT / "results" / "interpret"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{scheme}_seed{args.seed}.json", "w") as f:
        json.dump(summary, f, indent=2)
    np.savez_compressed(out_dir / f"{scheme}_seed{args.seed}_cams.npz",
                        uuid=data["uuid"].to_numpy(), cam=all_cam, valid_steps=valid_steps,
                        y=y, prob_true=all_prob_true, field_attention=all_field_attn,
                        classes=np.array(classes))

    print("\n=== Field attention (mean over recordings) ===")
    for f, v in summary["field_attention_mean"].items():
        print(f"{f:22s} {v:.3f}")
    print("\n=== Field deletion: drop when the field is hidden (mean ± std over folds) ===")
    for f, d in summary["field_deletion_drop"].items():
        print(f"{f:22s} AUROC drop {d['auroc'][0]:+.4f} ± {d['auroc'][1]:.4f} | "
              f"F1 drop {d['f1'][0]:+.4f} ± {d['f1'][1]:.4f}")
    ad = summary["audio_deletion"]
    print(f"\n=== Audio deletion test (remove {int(args.delete_frac * 100)}% of real steps) ===")
    print(f"Top Grad-CAM steps: true-class probability drop {ad['top_mean_prob_drop']:+.4f}")
    print(f"Random steps:       true-class probability drop {ad['random_mean_prob_drop']:+.4f}")
    print(f"Recordings where top > random: {ad['share_top_greater_than_random']:.1%}")
    print("\nSaved to:", out_dir)


if __name__ == "__main__":
    main()