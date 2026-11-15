# scripts/extract_features.py
"""Run a frozen AST on every processed clip of a task and cache its features.

Outputs (in the task's features/ folder):
  tokens/<uuid>.npy  float16, shape [101, 768]: one token per time step,
                     averaged over the 12 frequency patches
  pooled.npy         float16, shape [N, 768]: AST pooled output per clip
  index.csv          uuid, row in pooled.npy, number of valid (non-padded) time steps
  info.json          model name, device and library versions

Usage:
    python scripts/extract_features.py                # main 4-class task
    python scripts/extract_features.py --task covid   # auxiliary COVID-19 task
"""
import argparse
import json

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import transformers
from tqdm import tqdm
from transformers import ASTFeatureExtractor, ASTModel

from paths import task_paths

MODEL_NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"
SR = 16000
N_FREQ, N_TIME, HIDDEN = 12, 101, 768  # AST patch grid for 128 mel bins x 1024 frames
MAX_FRAMES = 1024


def get_device():
    """Use CUDA if available, then Apple MPS, then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def valid_time_steps(n_samples):
    """Number of AST time steps that cover real audio rather than padding.

    Spectrogram frames use a 25 ms window and 10 ms shift (400 and 160 samples).
    AST time patches are 16 frames wide with a stride of 10 frames.
    """
    n_frames = 1 + (n_samples - 400) // 160 if n_samples >= 400 else 1
    n_frames = min(n_frames, MAX_FRAMES)
    steps = 1 + (n_frames - 16) // 10 if n_frames >= 16 else 1
    return int(min(max(steps, 1), N_TIME))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="main", help="main or covid")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only process the first N clips (for testing)")
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()

    paths = task_paths(args.task)
    audio_dir, features_dir = paths["audio_dir"], paths["features"]

    index = pd.read_csv(paths["audio_index"])
    index = index[index["ok"]]
    if args.limit:
        index = index.head(args.limit)
    uuids = index["uuid"].tolist()

    device = get_device()
    print("Task:", args.task, "| Device:", device)
    extractor = ASTFeatureExtractor.from_pretrained(MODEL_NAME)
    model = ASTModel.from_pretrained(MODEL_NAME).to(device).eval()

    tokens_dir = features_dir / "tokens"
    tokens_dir.mkdir(parents=True, exist_ok=True)

    pooled_all, rows = [], []
    for start in tqdm(range(0, len(uuids), args.batch_size), desc="Extracting"):
        batch_ids = uuids[start:start + args.batch_size]
        waves = [sf.read(audio_dir / f"{u}.wav", dtype="float32")[0] for u in batch_ids]

        inputs = extractor(waves, sampling_rate=SR, return_tensors="pt")
        with torch.no_grad():
            out = model(input_values=inputs["input_values"].to(device))

        hidden = out.last_hidden_state
        assert hidden.shape[1] == 2 + N_FREQ * N_TIME, f"Unexpected shape {hidden.shape}"

        # Drop the CLS and distillation tokens, restore the [freq, time] patch grid,
        # and average over frequency to get one token per time step.
        tokens = hidden[:, 2:, :].reshape(-1, N_FREQ, N_TIME, HIDDEN).mean(dim=1)
        tokens = tokens.cpu().numpy().astype(np.float16)
        pooled = out.pooler_output.cpu().numpy().astype(np.float16)

        for i, u in enumerate(batch_ids):
            np.save(tokens_dir / f"{u}.npy", tokens[i])
            rows.append({"uuid": u, "row": len(rows),
                         "valid_steps": valid_time_steps(len(waves[i]))})
        pooled_all.append(pooled)

    np.save(features_dir / "pooled.npy", np.concatenate(pooled_all))
    feat_index = pd.DataFrame(rows)
    feat_index.to_csv(features_dir / "index.csv", index=False)

    info = {
        "task": args.task,
        "model": MODEL_NAME,
        "device": str(device),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "token_shape": [N_TIME, HIDDEN],
        "n_clips": len(rows),
        "max_seconds": 10.24,
        "tokens": "mean over 12 frequency patches, one token per time step",
    }
    with open(features_dir / "info.json", "w") as f:
        json.dump(info, f, indent=2)

    print("\nClips:", len(rows))
    print("Token shape per clip:", (N_TIME, HIDDEN))
    print("Pooled shape:", np.load(features_dir / "pooled.npy").shape)
    print("Valid time steps:")
    print(feat_index["valid_steps"].describe().round(1))
    print("\nSaved to:", features_dir)


if __name__ == "__main__":
    main()